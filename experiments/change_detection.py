"""E9: before/after land-cover change detection with a trained TerraVision classifier.

Each scene is cut into 64x64-pixel tiles (640 m x 640 m at 10 m/pixel, the same
scale as EuroSAT). Every tile is classified as Forest / Built-up / Other for both
dates, then the two class maps are compared.

Optional reference layers validate the result:
  --worldcover  ESA WorldCover (10 m): tile-level agreement with an independent map
  --hansen      Hansen Global Forest Change (treecover2000, lossyear): checks whether
                tiles flagged Forest -> Other overlap real recorded forest loss

Scenes must be float reflectance (0-1), 3 bands R,G,B, same grid for both dates
(e.g. Sentinel-2 B4,B3,B2 / 10000 exported from Google Earth Engine).

Example (from the repo root):
  python experiments/change_detection.py \
      --checkpoint results/e5_resnet18_128 \
      --before data/scenes/Amazon_2020_RGB.tif --after data/scenes/Amazon_2025_RGB.tif \
      --worldcover data/scenes/Amazon_WorldCover_2021.tif \
      --hansen data/scenes/Amazon_Hansen_2025.tif --loss-years 21 25 \
      --name Amazon --out reports/e9
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simple_cnn import CLASS_NAMES, MEAN, STD          # noqa: E402
from transfer_learning import MS_MEAN, MS_STD, build_model  # noqa: E402

TILE = 64
COLORS = ["#1b7837", "#d73027", "#d9d9d9"]          # Forest, Built-up, Other
NODATA_COLOR = "#ffffff"
# ESA WorldCover codes -> our 3 classes (0 = no data)
WC_TO_OURS = {10: 0, 50: 1, 20: 2, 30: 2, 40: 2, 60: 2, 70: 2, 80: 2, 90: 2, 95: 2, 100: 2}


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def read_geotiff(path):
    with tifffile.TiffFile(path) as t:
        p = t.pages[0]
        arr = p.asarray()
        scale = p.tags["ModelPixelScaleTag"].value[:2]
        tie = p.tags["ModelTiepointTag"].value[3:5]
    return arr, float(scale[0]), (float(tie[0]), float(tie[1]))


def to_model_input(refl, bands):
    """refl: (H,W,3) float reflectance 0-1 -> normalized (3,H,W) float32 like training."""
    x = np.nan_to_num(refl, nan=0.0).astype(np.float32)
    if bands == "jpeg":
        # EuroSAT RGB JPEGs = reflectance*10000 linearly scaled 0..2750 -> 0..255
        x = np.clip(x * 10000.0 / 2750.0, 0, 1)
        mean, std = MEAN, STD
    else:  # multispectral pipeline: reflectance (DN/10000), train-set stats
        mean, std = MS_MEAN[:3], MS_STD[:3]
    x = (x - np.array(mean, np.float32)) / np.array(std, np.float32)
    return np.moveaxis(x, -1, 0)


def stretch(rgb):
    """Percentile stretch for display only."""
    x = np.nan_to_num(rgb.astype(np.float32))
    lo, hi = np.percentile(x[x > 0], [2, 98]) if (x > 0).any() else (0, 1)
    return np.clip((x - lo) / (hi - lo + 1e-6), 0, 1)


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------
def load_model(run_dir, device):
    with open(os.path.join(run_dir, "config.json")) as f:
        cfg = json.load(f)
    bands = cfg.get("bands", "jpeg")
    if bands == "rgbn":
        sys.exit("This scene pipeline is RGB-only; use an RGB checkpoint.")
    model = build_model(cfg["arch"], False, False, cfg.get("img_size", 64), 3)
    state = torch.load(os.path.join(run_dir, "best_model.pt"), map_location=device)
    model.load_state_dict(state)
    return model.to(device).eval(), bands, cfg


@torch.no_grad()
def classify_scene(model, refl, bands, device, max_nodata=0.05, batch=128):
    H, W = refl.shape[:2]
    rows, cols = H // TILE, W // TILE
    x = to_model_input(refl, bands)
    invalid = ~np.isfinite(refl).all(-1)
    labels = np.full((rows, cols), -1, int)
    probs = np.zeros((rows, cols, len(CLASS_NAMES)), np.float32)
    coords, tiles = [], []
    for r in range(rows):
        for c in range(cols):
            sl = (slice(r * TILE, (r + 1) * TILE), slice(c * TILE, (c + 1) * TILE))
            if invalid[sl].mean() > max_nodata:
                continue
            coords.append((r, c))
            tiles.append(x[:, sl[0], sl[1]])
    for i in range(0, len(tiles), batch):
        xb = torch.from_numpy(np.stack(tiles[i:i + batch])).to(device)
        p = torch.softmax(model(xb), 1).cpu().numpy()
        for (r, c), pi in zip(coords[i:i + batch], p):
            probs[r, c] = pi
            labels[r, c] = int(pi.argmax())
    return labels, probs


# ---------------------------------------------------------------------------
# Reference layers
# ---------------------------------------------------------------------------
def worldcover_tiles(wc, rows, cols):
    """Majority WorldCover class per tile (our 3 classes) + per-tile class fractions."""
    lut = np.full(256, -1, int)
    for k, v in WC_TO_OURS.items():
        lut[k] = v
    ours = lut[wc]
    maj = np.full((rows, cols), -1, int)
    frac = np.zeros((rows, cols, 3), np.float32)
    for r in range(rows):
        for c in range(cols):
            t = ours[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE]
            t = t[t >= 0]
            if t.size < 0.95 * TILE * TILE:
                continue
            f = np.bincount(t, minlength=3) / t.size
            frac[r, c] = f
            maj[r, c] = int(f.argmax())
    return maj, frac


def hansen_tiles(hansen, h_res, h_origin, s_origin, s_res, rows, cols, loss_years):
    """Per-tile fraction of tree cover in 2000 (>=30% canopy) and of pixels lost in loss_years."""
    tc, ly = hansen[..., 0], hansen[..., 1]
    y0, y1 = loss_years
    tree_frac = np.zeros((rows, cols), np.float32)
    loss_frac = np.zeros((rows, cols), np.float32)
    # map each 10 m scene-pixel centre to its Hansen cell
    xs = s_origin[0] + s_res * (np.arange(cols * TILE) + 0.5)
    ys = s_origin[1] - s_res * (np.arange(rows * TILE) + 0.5)
    hc = np.clip(((xs - h_origin[0]) / h_res).astype(int), 0, tc.shape[1] - 1)
    hr = np.clip(((h_origin[1] - ys) / h_res).astype(int), 0, tc.shape[0] - 1)
    tree = (tc[np.ix_(hr, hc)] >= 30)
    lost = (ly[np.ix_(hr, hc)] >= y0) & (ly[np.ix_(hr, hc)] <= y1)
    for r in range(rows):
        for c in range(cols):
            sl = (slice(r * TILE, (r + 1) * TILE), slice(c * TILE, (c + 1) * TILE))
            tree_frac[r, c] = tree[sl].mean()
            loss_frac[r, c] = lost[sl].mean()
    return tree_frac, loss_frac


def agreement(pred, ref):
    m = (pred >= 0) & (ref >= 0)
    cm = np.zeros((3, 3), int)
    for a, b in zip(ref[m], pred[m]):
        cm[a, b] += 1
    out = {"tiles": int(m.sum()), "overall_agreement": float(np.trace(cm) / max(cm.sum(), 1)),
           "confusion_ref_rows_pred_cols": cm.tolist(), "per_class": {}}
    for k, n in enumerate(CLASS_NAMES):
        tp = cm[k, k]
        prec = tp / cm[:, k].sum() if cm[:, k].sum() else float("nan")
        rec = tp / cm[k, :].sum() if cm[k, :].sum() else float("nan")
        out["per_class"][n] = {"precision": float(prec), "recall": float(rec),
                               "ref_tiles": int(cm[k, :].sum()), "pred_tiles": int(cm[:, k].sum())}
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def class_rgb(lbl):
    pal = np.array([matplotlib.colors.to_rgb(c) for c in COLORS + [NODATA_COLOR]])
    return pal[np.where(lbl < 0, 3, lbl)]


def save_figure(path, name, before, after, lb, la, years):
    change = np.full(lb.shape + (3,), 1.0)
    valid = (lb >= 0) & (la >= 0)
    change[valid] = (0.85, 0.85, 0.85)
    change[valid & (lb == 0) & (la != 0)] = matplotlib.colors.to_rgb("#b2182b")   # forest loss
    change[valid & (lb != 0) & (la == 0)] = matplotlib.colors.to_rgb("#4d9221")   # forest gain
    change[valid & (lb != 1) & (la == 1)] = matplotlib.colors.to_rgb("#2166ac")   # new built-up
    change[valid & (lb == 1) & (la != 1)] = matplotlib.colors.to_rgb("#f4a582")   # built-up lost
    fig, ax = plt.subplots(1, 5, figsize=(22, 5))
    for a, img, t in zip(ax, [stretch(before), stretch(after), class_rgb(lb), class_rgb(la), change],
                         [f"{name} {years[0]} (RGB)", f"{name} {years[1]} (RGB)",
                          f"Predicted {years[0]}", f"Predicted {years[1]}", "Change"]):
        a.imshow(img, interpolation="nearest")
        a.set_title(t)
        a.axis("off")
    ax[3].legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, CLASS_NAMES)],
                 loc="lower left", fontsize=8)
    ax[4].legend(handles=[Patch(color="#b2182b", label="Forest -> other"),
                          Patch(color="#4d9221", label="-> Forest"),
                          Patch(color="#2166ac", label="-> Built-up"),
                          Patch(color="#f4a582", label="Built-up -> other"),
                          Patch(color="#d9d9d9", label="No change")], loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="results/<run> folder (config.json + best_model.pt)")
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--years", nargs=2, default=["2020", "2025"])
    p.add_argument("--worldcover")
    p.add_argument("--hansen")
    p.add_argument("--loss-years", nargs=2, type=int, default=[21, 25],
                   help="Hansen lossyear range counted as loss (21 25 = 2021-2025)")
    p.add_argument("--name", required=True)
    p.add_argument("--out", default="reports/e9")
    a = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    model, bands, cfg = load_model(a.checkpoint, device)
    run = os.path.basename(os.path.normpath(a.checkpoint))
    out = os.path.join(a.out, f"{a.name}_{run}")
    os.makedirs(out, exist_ok=True)

    before, res, origin = read_geotiff(a.before)
    after, res2, origin2 = read_geotiff(a.after)
    assert before.shape == after.shape and origin == origin2, "scenes must share one grid"
    lb, pb = classify_scene(model, before, bands, device)
    la, pa = classify_scene(model, after, bands, device)
    rows, cols = lb.shape
    tile_km2 = (TILE * res / 1000.0) ** 2

    valid = (lb >= 0) & (la >= 0)
    trans = np.zeros((3, 3), int)
    for i, j in zip(lb[valid], la[valid]):
        trans[i, j] += 1
    res_json = {
        "region": a.name, "checkpoint": run, "input": bands, "img_size": cfg.get("img_size"),
        "years": a.years, "grid_tiles": [rows, cols], "tile_km2": tile_km2,
        "valid_tiles": int(valid.sum()),
        "class_tiles": {a.years[0]: {n: int((lb == k).sum()) for k, n in enumerate(CLASS_NAMES)},
                        a.years[1]: {n: int((la == k).sum()) for k, n in enumerate(CLASS_NAMES)}},
        "transition_tiles_from_rows_to_cols": trans.tolist(),
        "changed_tiles": int(trans.sum() - np.trace(trans)),
        "area_km2": {
            "forest_to_other": float(trans[0, 1:].sum() * tile_km2),
            "to_forest": float(trans[1:, 0].sum() * tile_km2),
            "to_built_up": float((trans[0, 1] + trans[2, 1]) * tile_km2),
            "built_up_to_other": float(trans[1, 2] * tile_km2),
        },
        "mean_confidence": {a.years[0]: float(pb.max(-1)[lb >= 0].mean()),
                            a.years[1]: float(pa.max(-1)[la >= 0].mean())},
    }

    if a.worldcover:
        wc, _, _ = read_geotiff(a.worldcover)
        wmaj, wfrac = worldcover_tiles(wc, rows, cols)
        res_json["worldcover_2021"] = {
            "ref_tiles": {n: int((wmaj == k).sum()) for k, n in enumerate(CLASS_NAMES)},
            f"vs_{a.years[0]}": agreement(lb, wmaj),
            f"vs_{a.years[1]}": agreement(la, wmaj),
        }
        np.save(os.path.join(out, "worldcover_tiles.npy"), wmaj)

    if a.hansen:
        hs, hres, horigin = read_geotiff(a.hansen)
        tree, loss = hansen_tiles(hs, hres, horigin, origin, res, rows, cols, a.loss_years)
        f2o = valid & (lb == 0) & (la != 0)
        stay = valid & (lb == 0) & (la == 0)
        hot = valid & (loss >= 0.10)              # >=10% of the tile lost per Hansen
        res_json["hansen"] = {
            "loss_years": [2000 + a.loss_years[0], 2000 + a.loss_years[1]],
            "scene_loss_km2": float(loss[valid].sum() * tile_km2),
            "mean_loss_frac_in_forest_to_other_tiles": float(loss[f2o].mean()) if f2o.any() else None,
            "mean_loss_frac_in_stable_forest_tiles": float(loss[stay].mean()) if stay.any() else None,
            "mean_loss_frac_all_tiles": float(loss[valid].mean()),
            "tiles_with_10pct_loss": int(hot.sum()),
            "of_those_flagged_forest_to_other": int((hot & f2o).sum()),
            "forest_to_other_tiles": int(f2o.sum()),
            "of_those_with_any_hansen_loss": int((f2o & (loss > 0)).sum()),
        }
        np.save(os.path.join(out, "hansen_loss_frac.npy"), loss)

    np.save(os.path.join(out, f"labels_{a.years[0]}.npy"), lb)
    np.save(os.path.join(out, f"labels_{a.years[1]}.npy"), la)
    np.save(os.path.join(out, f"probs_{a.years[0]}.npy"), pb)
    np.save(os.path.join(out, f"probs_{a.years[1]}.npy"), pa)
    with open(os.path.join(out, "change_summary.json"), "w") as f:
        json.dump(res_json, f, indent=2)
    save_figure(os.path.join(out, "change_maps.png"), a.name, before, after, lb, la, a.years)
    print(json.dumps(res_json, indent=2))
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
