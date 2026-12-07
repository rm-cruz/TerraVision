"""Find and load every trained TerraVision model, whichever script made it.

The UI only reads files; it never changes the experiment code or its outputs.

Two kinds of checkpoint exist in this repo:

1. ``results/<run>/best_model.pt`` -- a bare ``state_dict`` saved by
   ``simple_cnn.py`` (SimpleCNN) or ``experiments/transfer_learning.py``
   (ResNet / EfficientNet wrapped in ``Wrapped``). These carry no metadata, so
   the architecture is read from the weight names, and preprocessing uses the
   constants from ``simple_cnn.py`` (copied below -- keep them in sync).
2. ``runs/<run>/best.pt`` -- a self-contained checkpoint saved by ``train.py``
   (the ``satclass`` pipeline), loaded with ``satclass.models.load_checkpoint``.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from satclass.scene import classify_scene  # noqa: E402

# ---- copied from simple_cnn.py (do not import it: it moves between branches) ----
CLASS_NAMES = ["Forest", "Built-up", "Other"]
GROUPS = {
    "Forest": ["Forest"],
    "Built-up": ["Residential", "Industrial", "Highway"],
    "Other": ["AnnualCrop", "HerbaceousVegetation", "Pasture",
              "PermanentCrop", "River", "SeaLake"],
}
FINE_TO_COARSE = {fine: coarse for coarse, fines in GROUPS.items() for fine in fines}
MEAN = [0.3444, 0.3803, 0.4078]
STD = [0.2037, 0.1366, 0.1148]

CLASS_COLORS = {"Forest": "#1b7837", "Built-up": "#d73027", "Urban": "#d73027", "Other": "#bdbdbd"}


def color_for(name: str, i: int) -> str:
    fallback = ["#1f77b4", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf"]
    return CLASS_COLORS.get(name, fallback[i % len(fallback)])


# --------------------------------------------------------------------------- #
# Architectures that match the state_dicts saved by the experiment scripts
# --------------------------------------------------------------------------- #
def _conv_block(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """Same layout as ``simple_cnn.SimpleCNN`` (so its state_dict loads as-is)."""

    def __init__(self, in_channels=3, num_classes=3, width=32, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(in_channels, width), _conv_block(width, width * 2),
            _conv_block(width * 2, width * 4), _conv_block(width * 4, width * 8),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                        nn.Linear(width * 8, num_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


class Wrapped(nn.Module):
    """Same as ``transfer_learning.Wrapped``: optional upsampling, then a torchvision backbone."""

    def __init__(self, backbone, img_size):
        super().__init__()
        self.backbone = backbone
        self.img_size = img_size

    def forward(self, x):
        if self.img_size and x.shape[-1] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        return self.backbone(x)


def _backbone(arch: str, num_classes: int) -> nn.Module:
    if arch in ("resnet18", "resnet50"):
        m = getattr(models, arch)(weights=None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
    else:
        raise ValueError(f"Unknown arch {arch!r}")
    return m


def guess_arch(state: dict) -> tuple[str, int]:
    """Return (architecture, number of classes) from the weight names alone."""
    if "backbone.fc.weight" in state:
        w = state["backbone.fc.weight"]
        arch = "resnet50" if w.shape[1] == 2048 else "resnet18"
        return arch, w.shape[0]
    if "backbone.classifier.1.weight" in state:
        return "efficientnet_b0", state["backbone.classifier.1.weight"].shape[0]
    if "classifier.2.weight" in state and "features.0.0.weight" in state:
        return "simplecnn", state["classifier.2.weight"].shape[0]
    raise ValueError("Unrecognised checkpoint: not a SimpleCNN or Wrapped backbone state_dict")


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
@dataclass
class ModelEntry:
    name: str                 # folder name, e.g. "resnet50_pretrained"
    run_dir: Path
    checkpoint: Path | None   # None = results only (weights not on this computer)
    kind: str                 # "results" (state_dict) or "satclass" (best.pt)
    metrics: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)

    @property
    def label(self) -> str:
        m = self.metrics
        model = m.get("model", "?")
        mode = m.get("mode")
        bits = [self.name]
        if model and model != "?":
            bits.append(f"({model}{', ' + mode if mode else ''})")
        return " ".join(bits)

    @property
    def test_accuracy(self):
        return self.metrics.get("test_accuracy")

    @property
    def test_macro_f1(self):
        return self.metrics.get("test_macro_f1")


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def discover(root: Path = ROOT) -> list[ModelEntry]:
    """Every experiment folder under results/ and runs/ (with or without weights)."""
    entries: list[ModelEntry] = []
    for d in sorted((root / "results").glob("*/")):
        if not (d / "test_metrics.json").exists() and not (d / "best_model.pt").exists():
            continue
        ckpt = d / "best_model.pt"
        entries.append(ModelEntry(d.name, d, ckpt if ckpt.exists() else None, "results",
                                  _read_json(d / "test_metrics.json"), _read_json(d / "config.json")))
    for d in sorted((root / "runs").glob("*/")):
        ckpt = d / "best.pt"
        if not ckpt.exists() and not (d / "test_metrics.json").exists():
            continue
        entries.append(ModelEntry(d.name, d, ckpt if ckpt.exists() else None, "satclass",
                                  _read_json(d / "test_metrics.json")))
    return entries


# --------------------------------------------------------------------------- #
# Loading + inference
# --------------------------------------------------------------------------- #
@dataclass
class LoadedModel:
    model: nn.Module
    class_names: list[str]
    mean: list[float]
    std: list[float]
    img_size: int          # size tiles are resized to before the network
    arch: str
    device: torch.device

    @property
    def ckpt_info(self) -> dict:
        """The dict ``satclass.scene.classify_scene`` expects."""
        return {"in_channels": 3, "mean": self.mean, "std": self.std, "img_size": self.img_size}


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_entry(entry: ModelEntry, device: torch.device | None = None) -> LoadedModel:
    if entry.checkpoint is None:
        raise FileNotFoundError(f"No weights for {entry.name} on this computer")
    device = device or get_device()
    if entry.kind == "satclass":
        from satclass.models import load_checkpoint
        model, ckpt = load_checkpoint(entry.checkpoint, device)
        if ckpt["in_channels"] != 3:
            raise ValueError("The UI works on RGB images; this model expects "
                             f"{ckpt['in_channels']} bands.")
        return LoadedModel(model, list(ckpt["class_names"]), list(ckpt["mean"]), list(ckpt["std"]),
                           ckpt["img_size"], ckpt["config"]["model"]["name"], device)

    state = torch.load(entry.checkpoint, map_location="cpu", weights_only=True)
    arch, n_classes = guess_arch(state)
    if arch == "simplecnn":
        model = SimpleCNN(num_classes=n_classes)
    else:
        model = Wrapped(_backbone(arch, n_classes), entry.config.get("img_size", 64))
    model.load_state_dict(state)
    names = CLASS_NAMES if n_classes == 3 else [f"class {i}" for i in range(n_classes)]
    # Tiles always enter at 64 px; Wrapped upsamples internally like in training.
    return LoadedModel(model.to(device).eval(), names, MEAN, STD, 64, arch, device)


def image_to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL image -> float tensor (3, H, W) in [0, 1]."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


@torch.no_grad()
def predict_tile(lm: LoadedModel, img: Image.Image) -> np.ndarray:
    """Class probabilities for one tile (resized to the model's input size)."""
    tile = img.convert("RGB").resize((lm.img_size, lm.img_size), Image.BILINEAR)
    x = image_to_tensor(tile)
    x = (x - torch.tensor(lm.mean).view(3, 1, 1)) / torch.tensor(lm.std).view(3, 1, 1)
    return lm.model(x.unsqueeze(0).to(lm.device)).float().softmax(1)[0].cpu().numpy()


def predict_scene(lm: LoadedModel, img: Image.Image, tile: int = 64):
    """Tile a large image and classify each tile (reuses satclass.scene.classify_scene)."""
    return classify_scene(lm.model, image_to_tensor(img), lm.ckpt_info, lm.device, tile=tile)


# --------------------------------------------------------------------------- #
# EuroSAT sample tiles (if the dataset has been downloaded into data/)
# --------------------------------------------------------------------------- #
def eurosat_dir(root: Path = ROOT) -> Path | None:
    for cand in [root / "data" / "EuroSAT" / "2750", root / "data" / "eurosat" / "2750",
                 root / "data" / "2750", root / "data" / "EuroSAT"]:
        if cand.is_dir() and (cand / "Forest").is_dir():
            return cand
    return None


def list_samples(root: Path = ROOT, test_only: bool = True) -> dict[str, list[Path]]:
    """Original EuroSAT class -> image paths.

    With ``test_only`` (default), keep only tiles in the shared held-out test split
    (``results/simple_cnn/split.json``), so the demo never shows a tile the models trained on.
    The split's indices follow torchvision ImageFolder order: classes sorted, then file names sorted.
    """
    d = eurosat_dir(root)
    if d is None:
        return {}
    by_class = {c.name: sorted(c.glob("*.jpg")) for c in sorted(d.iterdir()) if c.is_dir()}
    split_path = root / "results" / "simple_cnn" / "split.json"
    if test_only and split_path.exists():
        flat = [p for ps in by_class.values() for p in ps]
        test = json.loads(split_path.read_text()).get("test", [])
        if test and max(test) < len(flat) and len(flat) == 27000:
            keep = {flat[i] for i in test}
            by_class = {c: [p for p in ps if p in keep] for c, ps in by_class.items()}
    return by_class
