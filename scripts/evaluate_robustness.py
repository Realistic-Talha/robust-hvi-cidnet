"""PROJECT: scores models on the 15 LOLv1 TEST pairs, clean and under fixed input changes (the same changes for every model).

Model forward, clamping and 8-bit saving follow the authors' eval() (LOL: gated, saturation x1.3); metrics are the authors'
calculate_psnr / calculate_ssim and LPIPS-Alex, plain and GT-mean. Noise for an image is drawn from a generator seeded by its
number, so every model sees identical inputs. Writes per_image.csv and summary.csv."""
import argparse, csv, time, pathlib
import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--repo", required=True)
ap.add_argument("--data", required=True, help="LOLdataset folder (eval15 is used)")
ap.add_argument("--model", action="append", required=True, help="name=path (.pth state dict or .safetensors), repeatable")
ap.add_argument("--out", required=True)
ap.add_argument("--only", default="", help="comma-separated condition names (default: all)")
a = ap.parse_args()
C.use_repo(a.repo)
import torch
DEV = C.cpu_shim()
import numpy as np, cv2, lpips
from PIL import Image
from torchvision import transforms as TV
from net.CIDNet import CIDNet
import measure as M

# name: (input brightness scale, Gaussian noise sigma on 0-255). 'unseen' levels are outside the training augmentation range.
COND = {"clean": (1, 0), "bright_x0.50": (.5, 0), "bright_x0.75": (.75, 0), "bright_x1.25": (1.25, 0), "bright_x1.50": (1.5, 0),
        "noise_s2": (1, 2), "noise_s5": (1, 5), "unseen_bright_x0.40": (.4, 0), "unseen_noise_s8": (1, 8)}
if a.only:
    COND = {k: COND[k] for k in a.only.split(",")}
data, out = pathlib.Path(a.data) / "eval15", pathlib.Path(a.out)
out.mkdir(parents=True, exist_ok=True)
names = sorted((p.name for p in (data / "low").glob("*.png")), key=lambda n: int(n[:-4]))
assert len(names) == 15
gray = lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).mean()
lp = lpips.LPIPS(net="alex", verbose=False).to(DEV)


def degrade(x, name, scale, sig):
    x = x.astype(np.float32) * scale
    if sig:
        x = x + np.random.default_rng(int(name[:-4])).normal(0, sig, x.shape)
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


rows = []
for spec in a.model:
    mname, path = spec.split("=", 1)
    net = CIDNet().to(DEV)
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(path)
    else:
        sd = torch.load(path, map_location="cpu", **({} if torch.__version__.startswith("1.") else {"weights_only": True}))
    net.load_state_dict(sd)
    net.eval()
    net.trans.gated = True   # as the authors' eval() with LOL=True
    for cname, (scale, sig) in COND.items():
        for n in names:
            x = degrade(np.array(Image.open(data / "low" / n).convert("RGB")), n, scale, sig)
            g = np.array(Image.open(data / "high" / n).convert("RGB"))
            if DEV == "cuda":
                torch.cuda.synchronize()
            t = time.time()
            with torch.no_grad():
                y = torch.clamp(net(TV.ToTensor()(x).unsqueeze(0).to(DEV)), 0, 1)
            if DEV == "cuda":
                torch.cuda.synchronize()
            sec = time.time() - t
            y = np.array(TV.ToPILImage()(y.squeeze(0).cpu()))          # 8-bit, as the authors save their outputs
            z = np.clip(y * (gray(g) / gray(y)), 0, 255)              # GT-mean, as in the authors' metrics()
            r = dict(model=mname, condition=cname, image=n, seconds=sec, brightness_ratio=gray(y) / gray(g))
            for key, im in (("", y), ("gtmean_", z)):
                r[key + "psnr"] = float(M.calculate_psnr(im, g))
                r[key + "ssim"] = float(M.calculate_ssim(im, g))
                r[key + "lpips"] = lp(lpips.im2tensor(g).to(DEV), lpips.im2tensor(im).to(DEV)).item()
            rows.append(r)
        s = [r for r in rows if r["model"] == mname and r["condition"] == cname]
        m = lambda k: float(np.mean([r[k] for r in s]))
        print(f"{mname:10s} {cname:20s} PSNR {m('psnr'):.4f} SSIM {m('ssim'):.4f} LPIPS {m('lpips'):.4f} | "
              f"GT-mean PSNR {m('gtmean_psnr'):.4f} | brightness error {np.mean([abs(r['brightness_ratio'] - 1) for r in s]):.3f}", flush=True)
with open(out / "per_image.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
keys = ("psnr", "ssim", "lpips", "gtmean_psnr", "gtmean_ssim", "gtmean_lpips")
summ = []
for mname in dict.fromkeys(r["model"] for r in rows):
    for cname in COND:
        s = [r for r in rows if r["model"] == mname and r["condition"] == cname]
        d = dict(model=mname, condition=cname, **{k: float(np.mean([r[k] for r in s])) for k in keys})
        d["brightness_error"] = float(np.mean([abs(r["brightness_ratio"] - 1) for r in s]))
        d["sec_per_image_excl_first"] = float(np.mean([r["seconds"] for r in s][1:]))
        summ.append(d)
with open(out / "summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, summ[0].keys()); w.writeheader(); w.writerows(summ)
C.save_json(out / "eval_env.json", dict(env=C.environment(), models=a.model, conditions=COND))
