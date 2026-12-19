"""Checks that train_project.train_epoch with aug=0, exp_weight=0 (M0) performs the same update as the authors' train(). CPU, one batch."""
import sys, copy, pathlib, torch
R = pathlib.Path(__file__).resolve().parents[2]
S = pathlib.Path(sys.argv[1])
sys.argv = ["x", "--repo", str(R / "third_party/HVI-CIDNet"), "--split", str(S / "split"), "--out", str(S / "eqtest"),
            "--seed", "1", "--epochs", "300", "--batch", "2", "--crop", "128"]
sys.path.insert(0, str(R / "phase2/scripts")); sys.path.insert(0, str(R / "phase1/scripts"))
import train_project as P
T = P.T
torch.manual_seed(0)
ds = P.PairSet(S / "split/train", 128, 0, 1)
batch = [torch.stack([ds[i][0] for i in (0, 1)]), torch.stack([ds[i][1] for i in (0, 1)]), ["a", "b"], ["a", "b"]]
L1, Pl, E, D = T.init_loss()
res = {}
for who in ("authors", "ours"):
    torch.manual_seed(5)
    T.model = T.build_model()
    if who == "authors":
        init = copy.deepcopy(T.model.state_dict())
    else:
        T.model.load_state_dict(init)
    T.optimizer, T.scheduler = T.make_scheduler()
    for g in T.optimizer.param_groups: g["lr"] = 1e-4   # epoch 1 of the warm-up has lr 0, which would hide differences
    T.L1_loss, T.P_loss, T.E_loss, T.D_loss = L1, Pl, E, D
    if who == "authors":
        T.training_data_loader = [batch]
        T.opt.val_folder = str(S / "eqtest") + "/"; (S / "eqtest").mkdir(exist_ok=True)
        tot, n = T.train(1)
    else:
        tot, n = P.train_epoch(T.model, [batch], T.opt, L1, D, E, Pl, T.optimizer)
    res[who] = (tot, {k: v.clone() for k, v in T.model.state_dict().items()})
la, lo = res["authors"][0], res["ours"][0]
dw = max((res["authors"][1][k].float() - res["ours"][1][k].float()).abs().max().item() for k in init)
moved = max((res["ours"][1][k].float() - init[k].float()).abs().max().item() for k in init)
print(f"weights moved by up to {moved:.3e}"); assert moved > 0
print(f"loss authors {la:.8f} | ours {lo:.8f} | max weight difference after one step {dw:.3e}")
assert abs(la - lo) < 1e-6 and dw < 1e-6, "M0 step differs from the authors' train()"
print("M0 training step == authors' train(): PASS")
