"""Run11 validation-only interventions on CPU with the original frozen runtime."""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def region_counts(pred, truth, interior):
    return np.array([(pred & truth & interior).sum(), (pred & ~truth & interior).sum(),
                     (~pred & truth & interior).sum(), (~pred & ~truth & interior).sum()])


def scores(tp, fp, fn, tn):
    return dict(tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                recall=float(tp / max(tp+fn, 1)), precision=float(tp / max(tp+fp, 1)),
                F1=float(2*tp / max(2*tp+fp+fn, 1)))


class SpatialAudit:
    def __init__(self):
        self.regions = np.zeros((2, 4), dtype=np.int64)
        self.boundary = np.zeros((4, 4), dtype=np.int64)
        self.distance = np.zeros(17, dtype=np.int64)
        self.no_gt_edge = 0

    def update(self, prediction, records):
        kernel = np.ones((3, 3), np.uint8)
        for pred, (truth, interior, edge, distance) in zip(prediction, records):
            self.regions[0] += region_counts(pred, truth, True)
            self.regions[1] += region_counts(pred, truth, interior)
            pred_edge = cv2.morphologyEx(pred.astype(np.uint8), cv2.MORPH_GRADIENT, kernel).astype(bool)
            back = cv2.distanceTransform((~pred_edge).astype(np.uint8), cv2.DIST_C, 3)
            distances = distance[pred_edge]
            if edge.any():
                self.distance += np.bincount(np.minimum(distances, 16).astype(np.int64), minlength=17)
            else:
                self.no_gt_edge += int(pred_edge.sum())
            for radius in range(4):
                self.boundary[radius] += [(distances <= radius).sum(), pred_edge.sum(),
                                          (back[edge] <= radius).sum(), edge.sum()]

    def report(self):
        edges = {}
        for radius, (mp, p, mt, t) in enumerate(self.boundary):
            precision, recall = mp/max(p, 1), mt/max(t, 1)
            edges[radius] = dict(precision=float(precision), recall=float(recall),
                                 F1=float(2*precision*recall/max(precision+recall, 1e-30)))
        return dict(global_score=scores(*self.regions[0]), interior=scores(*self.regions[1]),
                    boundary=edges, pred_to_gt_edge_distance_0_to_16plus=self.distance.tolist(),
                    predicted_edge_pixels_without_gt_edge=self.no_gt_edge)


def context_modes(context, tar, swapped_distance):
    readout = context.readout
    captured = []

    def capture(x, probability, values, occupancy, prototype_occupancy):
        output = readout(x, probability, values, occupancy, prototype_occupancy)
        update, gate, retrieved, own, centered, _ = output
        h, w = x.shape[-2:]
        relative = retrieved - own
        p = (probability @ prototype_occupancy[:, None]).mean(1).transpose(1, 2).reshape(-1, 1, h, w)
        relative_gate = context.gate(torch.cat((own, relative, occupancy, p), 1)).sigmoid()
        relative_gate = relative_gate.repeat_interleave(context.head_dim, dim=1)
        captured.append((update, context.out(relative_gate * relative),
                         context.out(centered), context.out(relative)))
        return output

    context.readout = capture
    try:
        base, _ = context(tar)
    finally:
        del context.readout
    variants = {'baseline': base}
    residual = [context.gamma_context[i][None, :, None, None] for i in range(4)]
    local = [x - g * a[0] for x, g, a in zip(base, residual, captured)]
    variants['context_off'] = local
    for i in range(4):
        variants[f'scale_{i+1}_off'] = [local[j] if j == i else base[j] for j in range(4)]
    for j, name in enumerate(('centering_off', 'gate_open', 'centering_off_gate_open'), start=1):
        variants[name] = [x + g * a[j] for x, g, a in zip(local, residual, captured)]
    context.squared_distance = swapped_distance
    try:
        variants['metric_swap'], _ = context(tar)
    finally:
        del context.squared_distance
    return variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset')
    parser.add_argument('variant', choices=('H_SIMPLE', 'E_SIMPLE', 'M0_CTRL'))
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--workspace-models', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch', type=int, default=6)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--last', action='store_true')
    parser.add_argument('--calibration-only', action='store_true')
    args = parser.parse_args()
    sys.path[:0] = [str(args.frozen / 'models'), str(args.workspace_models)]
    from model.casa_net import CASANet
    from model.layers.hyperbolic_context import HyperbolicContext, MatchedEuclideanContext
    from train_CASA import make_loader
    from operating_point import DEFAULT_INDEX, THRESHOLDS, ThresholdCounts

    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    module = {'H_SIMPLE': 'hyperbolic', 'E_SIMPLE': 'matched', 'M0_CTRL': 'none'}[args.variant]
    swapped = (MatchedEuclideanContext.squared_distance if module == 'hyperbolic'
               else HyperbolicContext.squared_distance)
    directory = args.checkpoints / args.variant / args.dataset
    checkpoint = directory / ('last.pth' if args.last else 'best_model.pth')
    state = torch.load(checkpoint, map_location='cpu', weights_only=not args.last)
    model = CASANet(module=module).eval()
    model.load_state_dict(state['state_dict'] if args.last else state)
    loader = make_loader(Path('/share_datasets/CD') / args.dataset, 'val', args.batch, 0)
    tally, predictions, nearest_predictions = {}, [], []
    op = ThresholdCounts()
    component_hist = np.zeros((4, len(THRESHOLDS) + 1), np.int64)
    kernel = np.ones((3, 3), np.uint8)
    interior_kernel = np.ones((5, 5), np.uint8)
    started = time.monotonic()
    seen = 0

    def count_components(prob, truth):
        for pixels, sample in zip(prob, truth):
            mask = sample.astype(np.uint8)
            interior = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, interior_kernel) == 0
            _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            valid = sample & interior
            area = stats[:, cv2.CC_STAT_AREA][labels[valid]]
            buckets = np.digitize(area, (10, 100, 1000), right=False)
            bins = np.searchsorted(THRESHOLDS, pixels[valid], side='left')
            idx = buckets * component_hist.shape[1] + bins
            component_hist[:] += np.bincount(idx, minlength=component_hist.size).reshape(component_hist.shape)

    with torch.inference_mode():
        for image, target in loader:
            if args.limit:
                image, target = image[:args.limit-seen], target[:args.limit-seen]
            a, b = image[:, :3].float(), image[:, 3:].float()
            if seen == 0:
                unfused = model.predict(a[:1], b[:1])
                model.switch_to_deploy()
                torch.testing.assert_close(model.predict(a[:1], b[:1]), unfused, atol=2e-4, rtol=0)
            if args.calibration_only:
                truth = target[:, 0].numpy().astype(bool)
                prob = model.predict(a, b)[:, 0].numpy()
                op.update(prob, truth)
                count_components(prob, truth)
                seen += len(a)
                if seen % (args.batch*10) == 0 or seen == len(loader.dataset):
                    print(args.variant, args.dataset, seen, round(time.monotonic()-started, 1), flush=True)
                if args.limit and seen >= args.limit:
                    break
                continue
            tar = model.tar(model.encoder(a)[1:], model.encoder(b)[1:])
            if module == 'none' or args.last:
                variants = {'baseline': model.context(tar)[0]}
            else:
                variants = context_modes(model.context, tar, swapped)
            truth = target[:, 0].numpy().astype(bool)
            records = []
            for sample in truth:
                mask = sample.astype(np.uint8)
                edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, kernel).astype(bool)
                interior = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, interior_kernel) == 0
                distance = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_C, 3)
                records.append((sample, interior, edge, distance))
            for name, features in variants.items():
                logits = model.head(model.decoder.forward_pyramid(features)[0])
                dense = F.interpolate(logits, size=truth.shape[-2:], mode='bilinear', align_corners=False)
                pred = dense[:, 0].numpy() > 0
                tally.setdefault(name, SpatialAudit()).update(pred, records)
                if name != 'baseline':
                    continue
                prob = dense[:, 0].sigmoid().numpy()
                if seen == 0:
                    torch.testing.assert_close(dense[:1].sigmoid(), model.predict(a[:1], b[:1]), atol=2e-4, rtol=0)
                op.update(prob, truth)
                if args.last:
                    continue
                nearest = F.interpolate(logits, size=truth.shape[-2:], mode='nearest')[:, 0].numpy() > 0
                tally.setdefault('nearest', SpatialAudit()).update(nearest, records)
                predictions.extend(np.packbits(pred.reshape(len(a), -1), axis=1))
                nearest_predictions.extend(np.packbits(nearest.reshape(len(a), -1), axis=1))
                count_components(prob, truth)
            seen += len(a)
            if seen % (args.batch*10) == 0 or seen == len(loader.dataset):
                print(args.variant, args.dataset, seen, round(time.monotonic()-started, 1), flush=True)
            if args.limit and seen >= args.limit:
                break
    if predictions:
        np.savez_compressed(args.output.with_suffix('.npz'), files=loader.dataset.file_list[:seen],
                            bilinear=np.stack(predictions), nearest=np.stack(nearest_predictions),
                            mask_shape=truth.shape[-2:])
    report = dict(dataset=args.dataset, variant=args.variant, split='val', samples=seen,
                  checkpoint=str(checkpoint), seconds=time.monotonic()-started, device='cpu',
                  interventions={name: value.report() for name, value in tally.items()},
                  operating_point=op.summary(), component_area_bins=['1–9', '10–99', '100–999', '>=1000'],
                  interior_component_pixels=component_hist.sum(1).tolist(),
                  interior_component_fn_by_threshold=np.cumsum(component_hist, axis=1)[:, :len(THRESHOLDS)].tolist(),
                  default_threshold_index=DEFAULT_INDEX)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
