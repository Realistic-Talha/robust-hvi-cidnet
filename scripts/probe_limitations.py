"""PHASE 2 evidence probe (never part of the Assignment-2 results). CPU, authors' unmodified model and metric functions.

Measures, on the 15 LOLv1 test pairs with the released weights: brightness error of the outputs, the effect of the fixed 1.3
test-time saturation factor, and sensitivity to input brightness and noise. Used ONLY to show limitations, not to tune anything."""
import sys, pathlib, csv, json, time
R = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "phase1/scripts"))
import common as C
C.use_repo(R / "third_party/HVI-CIDNet")
import torch, numpy as np, cv2
C.cpu_shim()
from PIL import Image
from torchvision import transforms as T
from safetensors.torch import load_file
from net.CIDNet import CIDNet
import measure as M

data, out = R / "datasets/LOLdataset/eval15", R / "phase2/results"
out.mkdir(parents=True, exist_ok=True)
C.check_data(data.parent)
gray = lambda x: cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).mean()
# name: (saturation factor, input brightness scale, noise sigma on 0-255)
SC = {"base": (1.3, 1, 0), "saturation_1.0": (1.0, 1, 0), "input_x0.50": (1.3, .5, 0), "input_x0.75": (1.3, .75, 0),
      "input_x1.25": (1.3, 1.25, 0), "input_x1.50": (1.3, 1.5, 0), "noise_sigma2": (1.3, 1, 2), "noise_sigma5": (1.3, 1, 5)}
rows, secs = [], []
for w, f in (("w_perc", "wperc"), ("wo_perc", "woperc")):
    p = R / f"original_downloads/weights/{f}.safetensors"
    assert C.sha256(p) == C.WEIGHT_SHA[w]
    net = CIDNet()
    net.load_state_dict(load_file(str(p)))
    net.eval()
    net.trans.gated = True
    for s, (sat, scale, sig) in SC.items():
        net.trans.alpha_s = sat
        for q in sorted((data / "low").glob("*.png"), key=lambda x: int(x.stem)):
            x = np.array(Image.open(q).convert("RGB")).astype(np.float32) * scale
            if sig:
                x = x + np.random.default_rng(int(q.stem)).normal(0, sig, x.shape)
            x = np.clip(np.round(x), 0, 255).astype(np.uint8)  # 8-bit, like a real photo
            t = time.time()
            with torch.no_grad():
                y = net(T.ToTensor()(x).unsqueeze(0))
            secs.append(time.time() - t)
            y = np.array(T.ToPILImage()(torch.clamp(y, 0, 1).squeeze(0)))
            g = np.array(Image.open(data / "high" / q.name).convert("RGB"))
            a, b = gray(y), gray(g)
            z = np.clip(y * (b / a), 0, 255)
            rows.append(dict(weights=w, scenario=s, image=q.name, psnr=float(M.calculate_psnr(y, g)), ssim=float(M.calculate_ssim(y, g)),
                             psnr_gtmean=float(M.calculate_psnr(z, g)), mean_out=a, mean_gt=b, brightness_ratio=a / b))
        r = [k for k in rows if k["weights"] == w and k["scenario"] == s]
        m = lambda k: np.mean([i[k] for i in r])
        ae = np.mean([abs(i["brightness_ratio"] - 1) for i in r])
        print(f"{w:8s} {s:15s} PSNR {m('psnr'):.4f} SSIM {m('ssim'):.4f} GTmean-PSNR {m('psnr_gtmean'):.4f} "
              f"mean|ratio-1| {ae:.4f} ratio range {min(i['brightness_ratio'] for i in r):.3f}-{max(i['brightness_ratio'] for i in r):.3f}", flush=True)
with open(out / "limitation_probe.csv", "w", newline="") as fh:
    W = csv.DictWriter(fh, rows[0].keys())
    W.writeheader()
    W.writerows(rows)
for w in ("w_perc", "wo_perc"):
    b = [r for r in rows if r["weights"] == w and r["scenario"] == "base"]
    e = np.abs(np.log([r["brightness_ratio"] for r in b]))
    gain = np.array([r["psnr_gtmean"] - r["psnr"] for r in b])
    n10 = sum(abs(r["brightness_ratio"] - 1) > .10 for r in b)
    n20 = sum(abs(r["brightness_ratio"] - 1) > .20 for r in b)
    print(w, "images off by >10%:", n10, ">20%:", n20, "| too dark:", sum(r["brightness_ratio"] < 1 for r in b),
          "| corr(|log ratio|, PSNR) %.3f" % np.corrcoef(e, [r["psnr"] for r in b])[0, 1], "| mean gain %.3f dB" % gain.mean())
C.save_json(out / "probe_env.json", dict(env=C.environment(), cpu_seconds_per_image_mean=float(np.mean(secs)), scenarios=SC))
print("CPU s/image %.3f" % np.mean(secs))
