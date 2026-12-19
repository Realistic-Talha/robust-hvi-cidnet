"""Our helper code (not the authors'). Their repo is imported unmodified."""
import os, sys, json, time, platform, subprocess, hashlib, pathlib
import importlib.metadata as md

COMMIT = "eb43d7d91e9a336c66856824ff9e4603ae41f408"
WEIGHT_SHA = {  # SHA-256 published by Hugging Face for each model.safetensors
    "w_perc": "1163da200c800681dcf5723c92cb9010a0d8e02da32510a10d115d2188104b69",
    "wo_perc": "928bc914bcec03abd6f2b9e057007961845a75e156b0536ba7c41bb4ac817c4c",
}


def use_repo(repo):
    repo = str(pathlib.Path(repo).resolve())
    head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    assert head == COMMIT, f"repo is at {head}, expected {COMMIT}"
    dirty = subprocess.check_output(
        ["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"], text=True)
    assert not dirty.strip(), "authors' repo has been modified:\n" + dirty
    sys.path.insert(0, repo)


def cpu_shim():
    """The authors hard-code .cuda(). Without a GPU make it a no-op; the maths is unchanged."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.nn.Module.cuda = lambda self, *a, **k: self
    return "cpu"


def sha256(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def environment():
    import torch
    v = {}
    for p in ("torch torchvision numpy opencv-contrib-python opencv-python-headless opencv-python "
              "Pillow scipy lpips einops huggingface_hub safetensors").split():
        try:
            v[p] = md.version(p)
        except md.PackageNotFoundError:
            pass
    g = torch.cuda.is_available()
    return dict(
        time=time.strftime("%Y-%m-%d %H:%M:%S %z"), os=platform.platform(),
        python=platform.python_version(), packages=v, repo_commit=COMMIT,
        gpu=torch.cuda.get_device_name(0) if g else None,
        vram_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2) if g else None,
        cuda=torch.version.cuda, cpu=platform.processor())


def check_data(root):
    root = pathlib.Path(root)
    for split, n in (("our485", 485), ("eval15", 15)):
        a, b = ({p.name for p in (root / split / k).glob("*.png")} for k in ("low", "high"))
        assert a == b and len(a) == n, f"{split}: {len(a)} low / {len(b)} high, expected {n} pairs"


def save_json(path, obj):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)
