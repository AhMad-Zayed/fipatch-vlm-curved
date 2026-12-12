"""Classifiers: ResNet50 trained on GTSRB at 32x32 (baseline) and CLIP ViT-B/32 zero-shot (VLM).

Both expose `predict_log_proba(batch_uint8) -> (N, 43) log-probabilities` (float64
log-softmax of the logits, so log p_y stays informative when the softmax saturates) and
`predict_proba` (its exp). These outputs are the only access the black-box attack has. All images are handled at a canonical 224x224 resolution
(`to_canonical`); each model resizes from there to its own input size.

Train the baseline once with:   python -m src.models --train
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
RESNET_CKPT = RESULTS_DIR / "resnet50_gtsrb.pt"
CACHE_DIR = DATA_ROOT / "cache"

CANON_SIZE = 224
MODEL_SIZE = 32
NUM_CLASSES = 43
CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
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
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "mean": mean.cpu(), "std": std.cpu(), "meta": meta}, RESNET_CKPT)
    (RESULTS_DIR / "resnet50_gtsrb.json").write_text(json.dumps(meta, indent=2))
    print(f"test accuracy (full GTSRB test, {len(x_test)} images): {test_acc:.4f}  -> {RESNET_CKPT}")
    return meta


# ---------------------------------------------------------------------------
# Black-box classifier wrappers
# ---------------------------------------------------------------------------
class ResNetGTSRB:
    name = "ResNet50-GTSRB"

    def __init__(self, device: torch.device, ckpt: Path = RESNET_CKPT):
        d = torch.load(ckpt, map_location=device)
        self.model = build_resnet50_32(imagenet_init=False).to(device).eval()
        self.model.load_state_dict(d["state_dict"])
        self.mean, self.std = d["mean"].to(device), d["std"].to(device)
        self.meta = d["meta"]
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


class CLIPZeroShot:
    name = "CLIP-ViT-B/32"

    def __init__(self, device: torch.device, model_id: str = CLIP_MODEL_ID, template: str = PROMPT_TEMPLATE):
        from transformers import CLIPModel, CLIPTokenizer

        self.model = CLIPModel.from_pretrained(model_id).to(device).eval()
        tok = CLIPTokenizer.from_pretrained(model_id)
        self.prompts = [template.format(c) for c in GTSRB_CLASSES]
        with torch.no_grad():
            inp = tok(self.prompts, padding=True, return_tensors="pt").to(device)
            tf = _features(self.model.get_text_features(**inp))
        self.text = F.normalize(tf.float(), dim=-1)
        self.scale = float(self.model.logit_scale.exp())
        self.mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
        self.device = device
        commit = getattr(self.model.config, "_commit_hash", None)
        if commit is None:
            from huggingface_hub import try_to_load_from_cache
            cfg_path = try_to_load_from_cache(model_id, "config.json")
            commit = Path(cfg_path).parent.name if isinstance(cfg_path, str) else None
        self.meta = {"model_id": model_id, "template": template, "logit_scale": self.scale,
                     "commit": commit}

    @torch.no_grad()
    def predict_log_proba(self, batch: np.ndarray) -> np.ndarray:
        x = u8_to_tensor(batch, self.device)
        if x.shape[-1] != CANON_SIZE or x.shape[-2] != CANON_SIZE:
            x = F.interpolate(x, size=(CANON_SIZE, CANON_SIZE), mode="bicubic", align_corners=False).clamp(0, 1)
        # CLIP's own preprocessing (resize shorter side to 224, centre-crop 224) is the identity here.
        feats = F.normalize(_features(self.model.get_image_features(pixel_values=(x - self.mean) / self.std)).float(), dim=-1)
        return torch.log_softmax(self.scale * (feats @ self.text.T).double(), dim=1).cpu().numpy()

    def predict_proba(self, batch: np.ndarray) -> np.ndarray:
        return np.exp(self.predict_log_proba(batch))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.train:
        train_resnet50(epochs=a.epochs, seed=a.seed)
