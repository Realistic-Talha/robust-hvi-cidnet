"""PROJECT (not Assignment-2): trains M0-M3 with the AUTHORS' model, losses, optimizer and scheduler.

The training step below is the authors' train() step (train.py, commit eb43d7d) with two optional additions, both OFF for M0:
  --aug 1          random degradation of the dark input: brightness x U(0.5, 1.5) and Gaussian noise sigma ~ U(0, 5)/255,
                   each with probability 0.5, then 8-bit rounding. The target image is unchanged.
  --exp_weight L   exposure loss L * mean| P16(max(RGB) of output) - P16(max(RGB) of target) |, P16 = 16x16 average pooling.
Validation uses only the 45 validation pairs; the 15 test pairs are never touched here.
Saves ckpt/last.pth (full resume), ckpt/best_val.pth (highest clean validation PSNR), ckpt/final.pth."""
import argparse, sys, time, csv, os, random, pathlib, json
import common as C

ap = argparse.ArgumentParser()
for x in ("repo", "split", "out"):
    ap.add_argument("--" + x, required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--epochs", type=int, required=True)
ap.add_argument("--crop", type=int, default=256)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--p_weight", type=float, default=1e-2)
ap.add_argument("--aug", type=int, default=0)
ap.add_argument("--exp_weight", type=float, default=0.0)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--val_every", type=int, default=10)
ap.add_argument("--save_every", type=int, default=5)
ap.add_argument("--max_hours", type=float, default=1e9)
ap.add_argument("--stop_epoch", type=int, default=0)
ap.add_argument("--max_iters", type=int, default=0, help="SMOKE TEST ONLY")
a = ap.parse_args()
repo, split, out = (pathlib.Path(p).resolve() for p in (a.repo, a.split, a.out))
C.use_repo(repo)
for part, n in (("train", 440), ("val", 45)):
    assert len(list((split / part / "low").glob("*.png"))) == n, part
(out / "ckpt").mkdir(parents=True, exist_ok=True)
(out / "val").mkdir(exist_ok=True)   # the authors' eval() creates only the last folder level
import torch
import torch.nn.functional as F
DEV = C.cpu_shim()
import numpy as np
from PIL import Image
sys.argv = ["train.py", "--dataset", "lol_v1", "--batchSize", str(a.batch), "--cropSize", str(a.crop), "--nEpochs", str(a.epochs),
            "--P_weight", str(a.p_weight), "--threads", str(a.workers), "--data_valgt_lol_v1", str(split / "val/high") + "/",
            "--val_folder", str(out / "val") + "/"]
import train as T                     # authors' module; its __main__ block does not run
from data.data import transform1      # authors' crop + flips

cfg = dict(seed=a.seed, epochs=a.epochs, crop=a.crop, batch=a.batch, p_weight=a.p_weight, aug=a.aug, exp_weight=a.exp_weight,
           smoke_max_iters=a.max_iters, split=json.loads((split / "split.json").read_text())["val"])


class PairSet(torch.utils.data.Dataset):
    """The authors' LOL pairing and transforms (same crop/flip for both images), for a given folder, plus optional degradation."""

    def __init__(self, root, size, aug, seed):
        self.root, self.tf, self.aug, self.seed, self.rng = root, transform1(size), aug, seed, None
        self.names = sorted(p.name for p in (root / "low").glob("*.png"))
        assert self.names == sorted(p.name for p in (root / "high").glob("*.png"))

    def __len__(self):
        return len(self.names)

    def degrade(self, x):
        if self.rng is None:   # one generator per worker, seeded from the main process's torch RNG, which is saved on resume
            info = torch.utils.data.get_worker_info()
            self.rng = np.random.default_rng(info.seed if info else self.seed)
        if self.rng.random() < 0.5:
            x = x * float(self.rng.uniform(0.5, 1.5))
        if self.rng.random() < 0.5:
            s = float(self.rng.uniform(0, 5)) / 255
            x = x + torch.from_numpy(self.rng.normal(0, s, tuple(x.shape))).float()
        return torch.round(x.clamp(0, 1) * 255) / 255   # back to 8-bit levels, like a stored photo

    def __getitem__(self, i):
        n = self.names[i]
        im1 = Image.open(self.root / "low" / n).convert("RGB")
        im2 = Image.open(self.root / "high" / n).convert("RGB")
        seed = np.random.randint(random.randint(1, 1000000))   # as the authors: one seed for both transforms
        random.seed(seed); torch.manual_seed(seed); im1 = self.tf(im1)
        random.seed(seed); torch.manual_seed(seed); im2 = self.tf(im2)
        if self.aug:
            im1 = self.degrade(im1)
        return im1, im2, n, n


def exposure_loss(out_rgb, gt_rgb):
    return (F.avg_pool2d(out_rgb.max(1, keepdim=True)[0], 16) - F.avg_pool2d(gt_rgb.max(1, keepdim=True)[0], 16)).abs().mean()


def train_epoch(model, loader, opt_, L1, D, E, P, optimizer):
    """Authors' train() step. Differences: optional exposure term; their saving of one sample image is left out (no effect on training)."""
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        im1, im2 = batch[0].cuda(), batch[1].cuda()
        output_rgb = model(im1)
        gt_rgb = im2
        output_hvi = model.HVIT(output_rgb)
        gt_hvi = model.HVIT(gt_rgb)
        loss_hvi = L1(output_hvi, gt_hvi) + D(output_hvi, gt_hvi) + E(output_hvi, gt_hvi) + opt_.P_weight * P(output_hvi, gt_hvi)[0]
        loss_rgb = L1(output_rgb, gt_rgb) + D(output_rgb, gt_rgb) + E(output_rgb, gt_rgb) + opt_.P_weight * P(output_rgb, gt_rgb)[0]
        loss = loss_rgb + opt_.HVI_weight * loss_hvi
        if a.exp_weight:
            loss = loss + a.exp_weight * exposure_loss(output_rgb, gt_rgb)        # PROJECT ADDITION
        if opt_.grad_clip:   # as in the authors' code: runs before the gradients are reset, so it has no effect
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01, norm_type=2)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
        n += 1
    return total, n


if __name__ == "__main__":
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    torch.backends.cudnn.benchmark = True
    ds = PairSet(split / "train", a.crop, a.aug, a.seed)
    if a.max_iters:
        ds = torch.utils.data.Subset(ds, range(a.batch * a.max_iters))
    loader = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=0 if a.max_iters else a.workers)
    val_loader = torch.utils.data.DataLoader(T.get_eval_set(str(split / "val/low")), batch_size=1)
    T.model = T.build_model()
    T.optimizer, T.scheduler = T.make_scheduler()
    T.L1_loss, T.P_loss, T.E_loss, T.D_loss = T.init_loss()
    last, start, spent, best = out / "ckpt/last.pth", 0, 0.0, -1.0
    PLAIN = (int, float, bool, list, str, type(None))
    plain = lambda s: {k: v for k, v in s.items() if isinstance(v, PLAIN)}

    def save(epoch):
        tmp = last.with_suffix(".tmp")
        torch.save(dict(epoch=epoch, cfg=cfg, spent=spent, best=best, model=T.model.state_dict(), optim=T.optimizer.state_dict(),
                        sched=plain(T.scheduler.state_dict()), sched_inner=plain(T.scheduler.after_scheduler.state_dict()),
                        rng=dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state(),
                                 cuda=torch.cuda.get_rng_state_all() if DEV == "cuda" else [])), str(tmp))
        os.replace(tmp, last)

    if last.exists():
        ck = torch.load(str(last), map_location="cpu", **({} if torch.__version__.startswith("1.") else {"weights_only": False}))
        assert ck["cfg"] == cfg, f"checkpoint config {ck['cfg']} differs from {cfg}; use a new --out"
        T.model.load_state_dict(ck["model"]); T.optimizer.load_state_dict(ck["optim"])
        T.scheduler.__dict__.update(ck["sched"]); T.scheduler.after_scheduler.__dict__.update(ck["sched_inner"])
        random.setstate(ck["rng"]["py"]); np.random.set_state(ck["rng"]["np"]); torch.set_rng_state(ck["rng"]["torch"])
        if DEV == "cuda" and ck["rng"]["cuda"]:
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        start, spent, best = ck["epoch"], ck["spent"], ck["best"]
        print("resumed after epoch", start)
    for n in ("train_log.csv", "val_log.csv"):   # rows after the last checkpoint (or all, if none) belong to epochs that will be re-run
        if (out / n).exists():
            L = (out / n).read_text().splitlines()
            (out / n).write_text("\n".join(L[:1] + [r for r in L[1:] if int(r.split(",")[0]) <= start]) + "\n")
    env = C.environment()
    env.update(config=cfg, resumed_after_epoch=start, device=DEV, params=sum(p.numel() for p in T.model.parameters()))
    C.save_json(out / f"session_{time.strftime('%Y%m%d_%H%M%S')}.json", env)

    def append(name, row):
        new = not (out / name).exists()
        with open(out / name, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(row.keys())
            w.writerow(row.values())

    t0, end, epoch = time.time(), min(a.epochs, a.stop_epoch or a.epochs), start
    for epoch in range(start + 1, end + 1):
        t, lr = time.time(), T.optimizer.param_groups[0]["lr"]
        if DEV == "cuda":
            torch.cuda.reset_peak_memory_stats()
        tot, n = train_epoch(T.model, loader, T.opt, T.L1_loss, T.D_loss, T.E_loss, T.P_loss, T.optimizer)
        T.scheduler.step()
        sec = time.time() - t
        spent += sec
        if not np.isfinite(tot):
            raise SystemExit(f"loss became {tot} at epoch {epoch}; last good checkpoint kept")
        peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if DEV == "cuda" else ""
        append("train_log.csv", dict(epoch=epoch, loss=tot / n, lr=lr, seconds=round(sec, 2), peak_mem_gb=peak))
        stop = epoch == end or (time.time() - t0) / 3600 >= a.max_hours
        if epoch % a.val_every == 0 or epoch == a.epochs:
            pth = out / "ckpt/val.pth"
            torch.save(T.model.state_dict(), str(pth))
            T.eval(T.model, val_loader, str(pth), str(out / "val/LOLv1") + "/", norm_size=True, LOL=True)
            with torch.no_grad():
                p, s, l = T.metrics(str(out / "val/LOLv1/*.png"), T.opt.data_valgt_lol_v1, use_GT_mean=False)
            append("val_log.csv", dict(epoch=epoch, psnr=float(p), ssim=float(s), lpips=float(l)))
            if p > best:
                best = float(p)
                torch.save(T.model.state_dict(), str(out / "ckpt/best_val.pth"))
                C.save_json(out / "best_val.json", dict(epoch=epoch, val_psnr=float(p), val_ssim=float(s), val_lpips=float(l)))
            print(f"epoch {epoch}: VALIDATION PSNR {p:.4f} SSIM {s:.4f} LPIPS {l:.4f}", flush=True)
        if epoch % a.save_every == 0 or stop:
            save(epoch)
        if stop:
            break
    if epoch >= a.epochs:
        torch.save(T.model.state_dict(), str(out / "ckpt/final.pth"))
    C.save_json(out / "status.json", dict(config=cfg, epochs_done=epoch, complete=epoch >= a.epochs, train_seconds=round(spent, 1)))
    print("epochs done:", epoch, "of", a.epochs, "| training time so far: %.1f s" % spent)
