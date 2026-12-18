"""Package one read-only analysis with the exact model tree it will import."""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("probe", choices=["data", "features", "audit", "retrieval", "widths", "readback"])
parser.add_argument("--folder", help="Separate directory for a new analysis snapshot")
args = parser.parse_args()
out = root / "outputs/CASA-DualStream/Run2/analysis" / (args.folder or args.probe)
out.mkdir(parents=True, exist_ok=True)
script = "tables.py" if args.probe in ("widths", "readback") else f"{args.probe}.py"
files = sorted((root / "models").rglob("*.py")) + [here / script]
if args.probe in ("retrieval", "widths", "readback"):
    files.append(here / "features.py")
with tarfile.open(out / "analysis.tar.gz", "w:gz") as bundle:
    manifest = {}
    for path in files:
        rel = path.relative_to(root).as_posix()
        data = path.read_bytes()
        manifest[rel] = hashlib.sha256(data).hexdigest()
        bundle.addfile(bundle.gettarinfo(str(path), "runtime/" + rel), io.BytesIO(data))
    for name in ("source_manifest.json", "runtime_manifest.json"):
        path = out / name
        path.write_text(json.dumps(dict(probe=args.probe, files=manifest), indent=2))
        bundle.add(path, arcname=name)
print(out / "analysis.tar.gz")
