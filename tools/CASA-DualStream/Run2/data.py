"""Full split morphology and validation-pair appearance statistics for RSML-3."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json

import cv2
import numpy as np

DATA = Path("/share_datasets/CD")
OUT = Path("results")
K = np.ones((5, 5), np.uint8)


def inspect(root, split, name):
    gray = cv2.imread(str(root / "label" / name), 0)
    y = (gray >= 128).astype(np.uint8)
    _, _, stats, _ = cv2.connectedComponentsWithStats(y, connectivity=8)
    areas = stats[1:, 4]
    n = int(y.sum())
    # Ignore the image edge itself when measuring the inner boundary.
    inner = cv2.erode(y, K)
    row = dict(name=name, px=n, cc=len(areas), inner=int(inner.sum()),
               intermediate=int(((gray > 0) & (gray < 255)).sum()),
               max_cc=int(areas.max(initial=0)),
               touches=int((y[[0, -1]].any() or y[:, [0, -1]].any())))
    for side in (4, 8, 16, 32, 64):
        tile = y.reshape(256//side, side, 256//side, side).sum(axis=(1, 3))
        row[f"tiles{side}"] = int((tile > 0).sum())
        row[f"mixed{side}"] = int(((tile > 0) & (tile < side**2)).sum())
        row[f"minor{side}"] = int(tile[tile < side**2 / 2].sum())
    if split == "val":
        a, b = [cv2.imread(str(root / k / name)) for k in ("A", "B")]
        diff = cv2.absdiff(a, b).mean(2)
        bg = cv2.dilate(y, K) == 0
        for key, mask in (("bg", bg), ("fg", inner > 0)):
            v = diff[mask]
            row[key] = int(v.size)
            row[key + "_mae"] = float(v.mean()) if v.size else 0.
            row[key + "_high"] = int((v >= 40).sum())
            row[key + "_low"] = int((v <= 15).sum())
        row["drift"] = (float(np.abs(a[bg].mean(0)-b[bg].mean(0)).mean())
                        if bg.any() else 0.)
    return row, areas


def examples(root, rows):
    # Separate central examples and deliberately selected difficult examples.
    positive = [r for r in rows if r["px"] > 0]
    chosen = []
    for tag, key, subset, q in [
        ("typical", "px", positive, .5),
        ("fragmented", "cc", positive, .98),
        ("large", "px", positive, .97),
        ("thin", "thin", [r for r in positive if r["px"] >= 1024], .98),
        ("bg shift", "bg_mae", [r for r in rows if r["bg"] >= 60000], .98),
        ("weak FG", "fg_mae", [r for r in positive if r["fg"] >= 1024], .03),
    ]:
        if not subset:
            continue
        def score(r):
            return 1-r["inner"]/r["px"] if key == "thin" else r[key]
        row = sorted(subset, key=score)[round((len(subset)-1)*q)]
        name = row["name"]
        a, b = [cv2.imread(str(root / k / name)) for k in ("A", "B")]
        y = (cv2.imread(str(root / "label" / name), 0) >= 128).astype(np.uint8)*255
        bar = np.full((27, 1024, 3), 247, np.uint8)
        desc = f"{tag}  /  {name}   |   changed {row['px']/655.36:.1f}%   |   CC {row['cc']}   |   BG MAE {row['bg_mae']:.1f}"
        cv2.putText(bar, desc, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, .52, (40, 38, 32), 1, cv2.LINE_AA)
        chosen.extend([bar, np.hstack([a, b, cv2.cvtColor(y, cv2.COLOR_GRAY2BGR), cv2.absdiff(a, b)])])
    cv2.imwrite(str(OUT / (root.name + ".jpg")), np.vstack(chosen), [cv2.IMWRITE_JPEG_QUALITY, 95])


def report(root, split):
    names = (root / "list" / (split + ".txt")).read_text().split()
    with ThreadPoolExecutor(6) as pool:
        rows, areas = zip(*pool.map(lambda name: inspect(root, split, name), names))
    with (OUT / f"{root.name}_{split}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    areas = np.concatenate(areas)
    x = {k: np.array([row[k] for row in rows]) for k in rows[0] if k != "name"}
    n, cc = x["px"], x["cc"]
    p = n > 0
    def quant(a):
        return np.percentile(a, [10, 50, 90]).tolist()
    r = dict(N=len(n), changed=n.mean()/65536, empty=(~p).mean(), sparse=((n>0)&(n<=655)).mean(),
             large=(n>16384).mean(), positive_area=quant(n[p]/65536), cc_pos=quant(cc[p]),
             many=(cc[p]>=5).mean(), cc_count=len(areas), area=quant(areas),
             boundary=1-x["inner"].sum()/n.sum(), touch=x["touches"][p].mean(),
             largest_fraction=x["max_cc"].sum()/n.sum(), intermediate=x["intermediate"].mean()/65536)
    for limit in (16, 64, 256, 1024, 4096):
        r[f"cc_lt{limit}"] = (areas < limit).mean()
        r[f"mass_lt{limit}"] = areas[areas < limit].sum()/n.sum()
    for s in (4, 8, 16, 32, 64):
        r[f"minor{s}"] = x[f"minor{s}"].sum()/n.sum()
        r[f"empty{s}"] = 1-x[f"tiles{s}"].mean()/(256//s)**2
        r[f"mixed{s}"] = x[f"mixed{s}"].sum()/x[f"tiles{s}"].sum()
    if split == "val":
        for k in ("bg", "fg"):
            r[k + "_mae"] = np.average(x[k+"_mae"], weights=x[k])
            for level in ("high", "low"):
                r[k+"_"+level] = x[k+"_"+level].sum()/x[k].sum()
        both = (x["fg"] >= 256) & (x["bg"] >= 256)
        r["bg_ge_fg"] = (x["bg_mae"][both] >= x["fg_mae"][both]).mean()
        r["both"] = int(both.sum())
        r["drift"] = quant(x["drift"][x["bg"] >= 256])
        examples(root, rows)
    return r


if __name__ == "__main__":
    cv2.setNumThreads(1)
    OUT.mkdir(exist_ok=True)
    results = {}
    for ds in ("LEVIR", "SYSU", "WHU", "CDD"):
        for split in ("train", "val"):
            key = ds + "_" + split
            results[key] = report(DATA / (ds+"-CD-256"), split)
            (OUT / "summary.json").write_text(json.dumps(results, indent=2))
            print(key, results[key]["N"], flush=True)
