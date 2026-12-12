"""Classifiers for the FIPatch benchmark. All expose the same black-box interface:

    predict_log_proba(batch_uint8 (N, 224, 224, 3)) -> (N, 43) float64 log-probabilities
    predict_proba(batch) = exp(predict_log_proba(batch))

(log-softmax of the logits in float64, so log p_y stays informative when the softmax
saturates). These outputs are the only access the attack has.

  * ResNetGTSRB      ResNet50 trained on GTSRB at 32x32 (baseline)
  * CLIPZeroShot     frozen CLIP ViT-B/32, zero-shot text prompts over the 43 classes
  * CLIPLinearProbe  frozen CLIP image features (ViT-B/32 or ViT-B/16) + nn.Linear(512, 43)
                     trained on the GTSRB train split. Unlike zero-shot CLIP, the probe is trained
                     on the same labels as ResNet50; the comparison still does not isolate
                     architecture, since pretraining data, input resolution and training regime
                     also differ.

All images are handled at a canonical 224x224 resolution (`to_canonical`); each model
resizes from there to its own input size.

    python -m src.models --train          # ResNet50   -> results/checkpoints/resnet50_gtsrb.pt
    python -m src.models --train-probe    # CLIP probe -> results/checkpoints/clip_linear_probe.pt
    python -m src.models --train-probe-b16  # ViT-B/16 probe -> results/checkpoints/clip_vitb16_linear_probe.pt
"""
from __future__ import annotations

from . import repro  # noqa: F401  (must precede CUDA initialisation)

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
CKPT_DIR = RESULTS_DIR / "checkpoints"
RESNET_CKPT = CKPT_DIR / "resnet50_gtsrb.pt"
PROBE_CKPT = CKPT_DIR / "clip_linear_probe.pt"
PROBE_B16_CKPT = CKPT_DIR / "clip_vitb16_linear_probe.pt"
CACHE_DIR = DATA_ROOT / "cache"

CANON_SIZE = 224
MODEL_SIZE = 32
NUM_CLASSES = 43
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
CLIP_B16_MODEL_ID = "openai/clip-vit-base-patch16"
CLIP_ARCH = {CLIP_MODEL_ID: "ViT-B/32", CLIP_B16_MODEL_ID: "ViT-B/16"}
CLIP_CACHE_TAG = {CLIP_MODEL_ID: "clip_vitb32", CLIP_B16_MODEL_ID: "clip_vitb16"}
PROMPT_TEMPLATE = "a photo of a {} traffic sign"
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

# GTSRB class names (official class ids 0-42), worded for use in a natural-language prompt.
GTSRB_CLASSES = [
    "speed limit 20 km/h", "speed limit 30 km/h", "speed limit 50 km/h", "speed limit 60 km/h",
    "speed limit 70 km/h", "speed limit 80 km/h", "end of speed limit 80 km/h",
    "speed limit 100 km/h", "speed limit 120 km/h", "no passing",
    "no passing for vehicles over 3.5 tons", "right-of-way at the next intersection",
    "priority road", "yield", "stop", "no vehicles", "vehicles over 3.5 tons prohibited",
    "no entry", "general caution", "dangerous curve to the left",
    "dangerous curve to the right", "double curve", "bumpy road", "slippery road",
    "road narrows on the right", "road work", "traffic signals", "pedestrians",
    "children crossing", "bicycles crossing", "beware of ice and snow",
    "wild animals crossing", "end of all speed and passing limits", "turn right ahead",
    "turn left ahead", "ahead only", "go straight or right", "go straight or left",
    "keep right", "keep left", "roundabout mandatory", "end of no passing",
    "end of no passing for vehicles over 3.5 tons",
]
assert len(GTSRB_CLASSES) == NUM_CLASSES


# ---------------------------------------------------------------------------
# Preprocessing shared by training and attack
# ---------------------------------------------------------------------------
def to_canonical(pil: Image.Image) -> np.ndarray:
    """GTSRB crop -> 224x224x3 uint8 (bicubic). All attacks render at this resolution."""
    return np.array(pil.convert("RGB").resize((CANON_SIZE, CANON_SIZE), Image.BICUBIC), dtype=np.uint8)


def u8_to_tensor(batch: np.ndarray, device: torch.device | str) -> torch.Tensor:
    t = torch.from_numpy(np.ascontiguousarray(batch)).to(device)
    return t.permute(0, 3, 1, 2).float().div_(255.0)


def to_model_res(t: torch.Tensor) -> torch.Tensor:
    """224 -> 32 by area averaging (anti-aliased downsampling)."""
    return F.interpolate(t, size=(MODEL_SIZE, MODEL_SIZE), mode="area")


def gtsrb(split: str) -> torchvision.datasets.GTSRB:
    return torchvision.datasets.GTSRB(root=str(DATA_ROOT), split=split, download=False)


def load_split_32(split: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Whole split through the canonical pipeline at 32x32, cached as float16 in [0, 1]."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{split}_32.pt"
    if path.exists():
        d = torch.load(path)
        return d["x"].float(), d["y"]
    ds = gtsrb(split)
    xs, ys = [], []
    for i in range(len(ds)):
        pil, y = ds[i]
        xs.append(to_model_res(u8_to_tensor(to_canonical(pil)[None], "cpu"))[0])
        ys.append(y)
    x, y = torch.stack(xs), torch.tensor(ys)
    torch.save({"x": x.half(), "y": y}, path)
    return x, y


# ---------------------------------------------------------------------------
# Baseline: ResNet50 adapted to 32x32 input
# ---------------------------------------------------------------------------
class GlobalAvgPool(nn.Module):
    """mean over H, W (a deterministic replacement for AdaptiveAvgPool2d(1))."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.mean(dim=(2, 3), keepdim=True)


def build_resnet50_32(imagenet_init: bool = True) -> nn.Module:
    weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if imagenet_init else None
    m = torchvision.models.resnet50(weights=weights)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)  # 7x7/2 -> 3x3/1
    m.maxpool = nn.Identity()                                                   # no initial pool
    m.avgpool = GlobalAvgPool()
    m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    return m


def _augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Per-sample rotation +-10 deg, scale 0.9-1.1, shift +-10%, brightness/contrast +-30%.
    No flips: mirrored signs change meaning (keep left vs keep right)."""
    n, dev = x.shape[0], x.device
    u = lambda: torch.rand(n, generator=gen, device=dev) * 2 - 1  # noqa: E731
    ang, sc = u() * math.radians(10), 1 + u() * 0.1
    tx, ty = u() * 0.2, u() * 0.2
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    b, c = (1 + u() * 0.3).view(n, 1, 1, 1), (1 + u() * 0.3).view(n, 1, 1, 1)
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - mean) * c + mean).mul(b).clamp(0, 1)


@torch.no_grad()
def _accuracy(model, x, y, mean, std, device, bs=1024) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(x), bs):
        xb = ((x[i:i + bs].to(device) - mean) / std).contiguous(memory_format=torch.channels_last)
        correct += (model(xb).argmax(1).cpu() == y[i:i + bs]).sum().item()
    return correct / len(x)


def train_resnet50(epochs: int = 15, batch_size: int = 256, lr: float = 0.05, seed: int = 0,
                   val_frac: float = 0.1) -> dict:
    repro.set_seed(seed)
    device = repro.get_device()
    t0 = time.time()
    x_all, y_all = load_split_32("train")
    x_test, y_test = load_split_32("test")
    print(f"loaded train {tuple(x_all.shape)} test {tuple(x_test.shape)} in {time.time() - t0:.0f}s")

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x_all), generator=g)
    n_val = int(round(val_frac * len(x_all)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    x_tr, y_tr = x_all[tr_idx].to(device), y_all[tr_idx].to(device)
    x_val, y_val = x_all[val_idx], y_all[val_idx]
    mean = x_tr.mean(dim=(0, 2, 3), keepdim=True)
    std = x_tr.std(dim=(0, 2, 3), keepdim=True)

    model = build_resnet50_32().to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
    steps = epochs * math.ceil(len(x_tr) / batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.2)
    gen = torch.Generator(device=device).manual_seed(seed)
    log = []
    for ep in range(epochs):
        model.train()
        order = torch.randperm(len(x_tr), generator=g).to(device)
        tot, n = 0.0, 0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            xb = ((_augment(x_tr[idx], gen) - mean) / std).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(model(xb), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
            n += len(idx)
        val_acc = _accuracy(model, x_val, y_val, mean, std, device)
        log.append({"epoch": ep + 1, "train_loss": tot / n, "val_acc": val_acc})
        print(f"epoch {ep + 1:2d}/{epochs}  loss {tot / n:.4f}  val_acc {val_acc:.4f}  ({time.time() - t0:.0f}s)")

    test_acc = _accuracy(model, x_test, y_test, mean, std, device)
    meta = {
        "arch": "resnet50, conv1 3x3/1, no maxpool, ImageNet-1k V2 init", "input": "224->32 area",
        "epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed, "val_frac": val_frac,
        "n_train": len(x_tr), "n_val": n_val, "final_val_acc": log[-1]["val_acc"],
        "test_acc_full_12630": test_acc, "train_seconds": round(time.time() - t0, 1),
        "torch": str(torch.__version__), "log": log,
    }
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mean": mean.cpu(), "std": std.cpu(), "meta": meta}, RESNET_CKPT)
    (CKPT_DIR / "resnet50_gtsrb.json").write_text(json.dumps(meta, indent=2))
    print(f"test accuracy (full GTSRB test, {len(x_test)} images): {test_acc:.4f}  -> {RESNET_CKPT}")
    return meta


# ---------------------------------------------------------------------------
# Black-box classifier wrappers
# ---------------------------------------------------------------------------
class ResNetGTSRB:
    name = "ResNet50-GTSRB"
    tag = "resnet50"

    def __init__(self, device: torch.device, ckpt: Path = RESNET_CKPT):
        d = torch.load(ckpt, map_location=device)
        self.model = build_resnet50_32(imagenet_init=False).to(device).eval()
        self.model.load_state_dict(d["state_dict"])
        self.mean, self.std = d["mean"].to(device), d["std"].to(device)
        self.meta = {k: v for k, v in d["meta"].items() if k != "log"}
        self.device = device

    @torch.no_grad()
    def predict_log_proba(self, batch: np.ndarray) -> np.ndarray:
        x = (to_model_res(u8_to_tensor(batch, self.device)) - self.mean) / self.std
        return torch.log_softmax(self.model(x).double(), dim=1).cpu().numpy()

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log_proba(batch))


def _features(out) -> torch.Tensor:
    """transformers versions differ in whether get_*_features returns a tensor or an output object."""
    if isinstance(out, torch.Tensor):
        return out
    for key in ("pooler_output", "text_embeds", "image_embeds"):
        v = getattr(out, key, None)
        if v is not None:
            return v
    raise TypeError(f"unexpected CLIP feature output {type(out)}")


class CLIPBackbone:
    """Frozen CLIP ViT-B/32, shared by the zero-shot and linear-probe heads (loaded once)."""
    _cache: dict = {}

    @classmethod
    def get(cls, device: torch.device, model_id: str = CLIP_MODEL_ID) -> "CLIPBackbone":
        key = (str(device), model_id)
        if key not in cls._cache:
            cls._cache[key] = cls(device, model_id)
        return cls._cache[key]

    def __init__(self, device: torch.device, model_id: str):
        from transformers import CLIPModel, CLIPTokenizer

        self.model = CLIPModel.from_pretrained(model_id).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id)
        self.mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
        self.device = device
        commit = getattr(self.model.config, "_commit_hash", None)
        if commit is None:
            from huggingface_hub import try_to_load_from_cache
            cfg_path = try_to_load_from_cache(model_id, "config.json")
            commit = Path(cfg_path).parent.name if isinstance(cfg_path, str) else None
        self.meta = {"model_id": model_id, "commit": commit}

    @torch.no_grad()
    def image_features(self, batch: np.ndarray) -> torch.Tensor:
        """(N, 224, 224, 3) uint8 -> (N, 512) L2-normalised image embeddings (float32)."""
        x = u8_to_tensor(batch, self.device)
        if x.shape[-1] != CANON_SIZE or x.shape[-2] != CANON_SIZE:
            x = F.interpolate(x, size=(CANON_SIZE, CANON_SIZE), mode="bicubic", align_corners=False).clamp(0, 1)
        # CLIP's own preprocessing (resize shorter side to 224, centre-crop 224) is the identity here.
        f = _features(self.model.get_image_features(pixel_values=(x - self.mean) / self.std))
        return F.normalize(f.float(), dim=-1)

    @torch.no_grad()
    def text_features(self, prompts: list[str]) -> torch.Tensor:
        inp = self.tokenizer(prompts, padding=True, return_tensors="pt").to(self.device)
        return F.normalize(_features(self.model.get_text_features(**inp)).float(), dim=-1)


class CLIPZeroShot:
    name = "CLIP-ZS"
    tag = "clip_zs"

    def __init__(self, device: torch.device, model_id: str = CLIP_MODEL_ID, template: str = PROMPT_TEMPLATE):
        self.backbone = CLIPBackbone.get(device, model_id)
        self.prompts = [template.format(c) for c in GTSRB_CLASSES]
        self.text = self.backbone.text_features(self.prompts)
        self.scale = float(self.backbone.model.logit_scale.exp())
        self.meta = {**self.backbone.meta, "head": "zero-shot", "template": template, "logit_scale": self.scale}

    def logits_from_features(self, feats: torch.Tensor) -> torch.Tensor:
        return self.scale * (feats @ self.text.T).double()

    def predict_log_proba(self, batch: np.ndarray) -> np.ndarray:
        return torch.log_softmax(self.logits_from_features(self.backbone.image_features(batch)), dim=1).cpu().numpy()

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log_proba(batch))


class CLIPLinearProbe:
    name = "CLIP-LP"
    tag = "clip_lp"

    model_id = CLIP_MODEL_ID
    default_ckpt = PROBE_CKPT

    def __init__(self, device: torch.device, ckpt: Path | None = None):
        self.backbone = CLIPBackbone.get(device, self.model_id)
        d = torch.load(ckpt or self.default_ckpt, map_location=device)
        self.head = nn.Linear(d["state_dict"]["weight"].shape[1], NUM_CLASSES).to(device).eval()
        self.head.load_state_dict(d["state_dict"])
        self.mu, self.sigma = d["mu"].to(device), d["sigma"].to(device)
        self.meta = {**self.backbone.meta, "head": "linear probe", **{k: v for k, v in d["meta"].items() if k != "log"}}

    @torch.no_grad()
    def logits_from_features(self, feats: torch.Tensor) -> torch.Tensor:
        return self.head((feats - self.mu) / self.sigma).double()

    def predict_log_proba(self, batch: np.ndarray) -> np.ndarray:
        return torch.log_softmax(self.logits_from_features(self.backbone.image_features(batch)), dim=1).cpu().numpy()

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log_proba(batch))


def clip_features(split: str, device: torch.device, bs: int = 256,
                  model_id: str = CLIP_MODEL_ID) -> tuple[torch.Tensor, torch.Tensor]:
    """Frozen CLIP image embeddings of a whole split through the canonical pipeline (cached)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{CLIP_CACHE_TAG[model_id]}_{split}.pt"
    if path.exists():
        d = torch.load(path)
        return d["f"], d["y"]
    bb = CLIPBackbone.get(device, model_id)
    ds = gtsrb(split)
    fs, ys, buf = [], [], []
    t0 = time.time()
    for i in range(len(ds)):
        pil, y = ds[i]
        buf.append(to_canonical(pil))
        ys.append(y)
        if len(buf) == bs or i == len(ds) - 1:
            fs.append(bb.image_features(np.stack(buf)).cpu())
            buf = []
    f, y = torch.cat(fs), torch.tensor(ys)
    torch.save({"f": f, "y": y}, path)
    print(f"  CLIP features {split}: {tuple(f.shape)} in {time.time() - t0:.0f}s -> {path.name}")
    return f, y


def train_linear_probe(epochs: int = 100, batch_size: int = 512, lr: float = 1e-3, wd: float = 1e-4,
                       seed: int = 0, val_frac: float = 0.1, model_id: str = CLIP_MODEL_ID,
                       ckpt: Path = PROBE_CKPT) -> dict:
    """nn.Linear(512, 43) on frozen, L2-normalised, train-standardised CLIP features.
    Trained on the GTSRB train split only; the test split is touched once, after training."""
    repro.set_seed(seed)
    device = repro.get_device()
    t0 = time.time()
    f_all, y_all = clip_features("train", device, model_id=model_id)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(f_all), generator=g)
    n_val = int(round(val_frac * len(f_all)))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]
    f_tr, y_tr = f_all[tr_idx].to(device), y_all[tr_idx].to(device)
    f_val, y_val = f_all[val_idx].to(device), y_all[val_idx].to(device)
    mu, sigma = f_tr.mean(0, keepdim=True), f_tr.std(0, keepdim=True)
    head = nn.Linear(f_all.shape[1], NUM_CLASSES).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * math.ceil(len(f_tr) / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    norm = lambda f: (f - mu) / sigma  # noqa: E731
    log = []
    for ep in range(epochs):
        head.train()
        order = torch.randperm(len(f_tr), generator=g).to(device)
        tot = 0.0
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            loss = F.cross_entropy(head(norm(f_tr[idx])), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)
        head.eval()
        with torch.no_grad():
            val_acc = (head(norm(f_val)).argmax(1) == y_val).float().mean().item()
        log.append({"epoch": ep + 1, "train_loss": tot / len(f_tr), "val_acc": val_acc})
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"epoch {ep + 1:3d}/{epochs}  loss {tot / len(f_tr):.4f}  val_acc {val_acc:.4f}")

    # Test split: used once, after training is finished.
    f_te, y_te = clip_features("test", device, model_id=model_id)
    with torch.no_grad():
        test_acc = (head(norm(f_te.to(device))).argmax(1).cpu() == y_te).float().mean().item()
        zs = CLIPZeroShot(device, model_id)
        zs_acc = (zs.logits_from_features(f_te.to(device)).argmax(1).cpu() == y_te).float().mean().item()
    dim = f_all.shape[1]
    meta = {"features": f"CLIP {CLIP_ARCH[model_id]} image embeddings ({dim}-d, L2-normalised, standardised with train mean/std)",
            "head": f"nn.Linear({dim}, 43)", "optimizer": f"AdamW lr={lr} wd={wd}, cosine schedule",
            "epochs": epochs, "batch_size": batch_size, "seed": seed, "val_frac": val_frac,
            "n_train": len(f_tr), "n_val": n_val, "final_val_acc": log[-1]["val_acc"],
            "test_acc_full_12630": test_acc, "zero_shot_test_acc_full_12630": zs_acc,
            "train_seconds": round(time.time() - t0, 1), "torch": str(torch.__version__), "log": log}
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if model_id != CLIP_MODEL_ID:
        meta = {"model_id": model_id, **meta}
    torch.save({"state_dict": head.state_dict(), "mu": mu.cpu(), "sigma": sigma.cpu(), "meta": meta}, ckpt)
    ckpt.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(f"linear probe test accuracy (full GTSRB test, {len(y_te)}): {test_acc:.4f}; "
          f"zero-shot on the same features: {zs_acc:.4f}  -> {ckpt}")
    return meta


class CLIPLinearProbeB16(CLIPLinearProbe):
    """Same recipe as CLIPLinearProbe on a ViT-B/16 backbone (Exp 3 patch-granularity ablation)."""
    name = "CLIP-B16-LP"
    tag = "clip_b16_lp"
    model_id = CLIP_B16_MODEL_ID
    default_ckpt = PROBE_B16_CKPT


ALL_MODELS = (ResNetGTSRB, CLIPLinearProbe, CLIPZeroShot)


def load_models(device: torch.device) -> list:
    return [cls(device) for cls in ALL_MODELS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="train the ResNet50 baseline")
    ap.add_argument("--train-probe", action="store_true", help="train the CLIP linear probe")
    ap.add_argument("--train-probe-b16", action="store_true", help="train the CLIP ViT-B/16 linear probe")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.train:
        train_resnet50(epochs=a.epochs or 15, seed=a.seed)
    if a.train_probe:
        train_linear_probe(epochs=a.epochs or 100, seed=a.seed)
    if a.train_probe_b16:
        train_linear_probe(epochs=a.epochs or 100, seed=a.seed, model_id=CLIP_B16_MODEL_ID, ckpt=PROBE_B16_CKPT)
