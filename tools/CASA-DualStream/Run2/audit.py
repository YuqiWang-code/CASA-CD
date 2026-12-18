"""Trace the transfer from attention readout to validation logits on fixed Run1 weights."""
from pathlib import Path
import sys
import json
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "models"))
from train_CASA import CASANet, make_loader, loss_function

ROOT = Path("/share_datasets/yqwang/checkpoints/CASA-CD/CASA-DualStream/Run1")
OUT = Path("results")


def inspect(dataset, arm, checkpoint):
    path = ROOT / arm / dataset / checkpoint
    weights = torch.load(path, map_location="cpu", weights_only=checkpoint == "best_model.pth")
    model = CASANet(decoder="dcr" if arm == "FULL" else "plain", collect_diag=False)
    model.load_state_dict(weights if checkpoint == "best_model.pth" else weights["model"])
    model.eval()
    ctx = model.context
    stats = {k: [float(v.detach().norm()), float(v.detach().abs().max())]
             for k, v in ctx.named_parameters()}
    summary = {"norm_and_max": stats}
    if checkpoint == "last.pth":
        summary["step"] = weights["step"]
        summary["best_epoch"] = weights["best_epoch"]
        summary["optimizer_groups"] = [{k:g[k] for k in ("group_name","weight_decay")}
                                       for g in weights["optimizer"]["param_groups"]]
        return summary
    image, target = next(iter(make_loader(Path("/share_datasets/CD") / dataset, "val", 4, 0)))
    with torch.no_grad():
        m, d = model.dual_tar(model.encoder(image[:, :3])[1:], model.encoder(image[:, 3:])[1:])
    capture = {}
    def trace(name):
        def hook(_, inputs, output):
            capture.setdefault(name, []).append([float(inputs[0].detach().abs().max()),
                                                  float(output.detach().abs().max())])
        return hook
    for name in ("proj_o_m", "proj_o_d", "gate_m", "gate_d"):
        getattr(ctx, name).register_forward_hook(trace(name))
    mo, do, _ = ctx(m, d)
    def predict(a, b):
        return model._resize(model.head(model.decoder.forward_pyramid(model.fuse(a, b))[0]), (256, 256))
    logits = predict(mo, do)
    loss_function([logits], target.float()).backward()
    summary["main_grad"] = {k:float(p.grad.norm()) if p.grad is not None else None
                             for k,p in ctx.named_parameters()}
    with torch.no_grad():
        summary["max_stream_delta"] = [float((x-o).abs().max()) for x,o in zip(m+d,mo+do)]
        summary["max_logit_delta"] = float((logits-predict(m,d)).abs().max())
        summary["input_output_peaks"] = capture
    return summary


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(3)
    for ds in ("LEVIR-CD-256", "SYSU-CD-256"):
        for arm in ("FULL", "WO_DCR"):
            result = {f:inspect(ds, arm, f) for f in ("best_model.pth", "last.pth")}
            (OUT / f"{ds}_{arm}_audit.json").write_text(json.dumps(result, indent=2))
            print(ds, arm, result["best_model.pth"]["max_stream_delta"], flush=True)
