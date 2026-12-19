"""PROJECT (not Assignment-2). Splits LOLv1 our485 into train (440) and validation (45) pairs; eval15 stays the untouched test set.

Validation = three blocks of 15 consecutive image numbers, so neighbouring shots (often the same scene) stay on one side.
Files are copied, never changed. Writes <out>/{train,val}/{low,high} and <out>/split.json."""
import argparse, json, shutil, pathlib
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True, help="LOLdataset folder with our485 and eval15")
ap.add_argument("--out", required=True)
a = ap.parse_args()
src, out = pathlib.Path(a.data), pathlib.Path(a.out)
C.check_data(src)
names = sorted((p.name for p in (src / "our485/low").glob("*.png")), key=lambda n: int(n[:-4]))
val = [n for s in (73, 235, 397) for n in names[s:s + 15]]          # fixed positions, chosen before any training
split = dict(train=[n for n in names if n not in val], val=val, test=sorted(p.name for p in (src / "eval15/low").glob("*.png")))
assert len(split["train"]) == 440 and len(set(val)) == 45 and not set(val) & set(split["train"])
for part in ("train", "val"):
    for side in ("low", "high"):
        d = out / part / side
        d.mkdir(parents=True, exist_ok=True)
        for n in split[part]:
            if not (d / n).exists():
                shutil.copy2(src / "our485" / side / n, d / n)
        assert sorted(p.name for p in d.glob("*.png")) == sorted(split[part]), d
C.save_json(out / "split.json", split)
print("train", len(split["train"]), "| val", len(val), "| test", len(split["test"]), "| val blocks:", val[0], "-", val[14], ",", val[15], "-", val[29], ",", val[30], "-", val[44])
