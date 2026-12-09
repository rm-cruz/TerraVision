"""Re-run E9 change detection inside the dashboard, with the exact functions from
``experiments/change_detection.py`` (imported, not copied), so the numbers match
``reports/e9/``. Nothing is written to disk.

Needs the git-ignored scene GeoTIFFs in ``data/scenes/`` and a checkpoint in
``results/<run>/best_model.pt``.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"


def _cd():
    """Import experiments/change_detection.py lazily (it pulls in torch models and tifffile)."""
    if str(EXP) not in sys.path:
        sys.path.insert(0, str(EXP))
    import change_detection  # noqa: PLC0415
    return change_detection


def scenes_available(spec: dict) -> bool:
    return (ROOT / spec["before"]).exists() and (ROOT / spec["after"]).exists()


def run(run_dir: Path, region: str, spec: dict, years=("2020", "2025")) -> dict:
    """Same computation as change_detection.main(), returned instead of saved."""
    cd = _cd()
    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    model, bands, cfg = cd.load_model(str(run_dir), device)

    before, res, origin = cd.read_geotiff(str(ROOT / spec["before"]))
    after, _, origin2 = cd.read_geotiff(str(ROOT / spec["after"]))
    if before.shape != after.shape or origin != origin2:
        raise ValueError("The two scenes must share one grid (same size and origin).")
    lb, pb = cd.classify_scene(model, before, bands, device)
    la, pa = cd.classify_scene(model, after, bands, device)
    rows, cols = lb.shape
    tile_km2 = (cd.TILE * res / 1000.0) ** 2

    valid = (lb >= 0) & (la >= 0)
    trans = np.zeros((3, 3), int)
    for i, j in zip(lb[valid], la[valid]):
        trans[i, j] += 1
    out = {
        "region": region, "checkpoint": run_dir.name, "input": bands, "img_size": cfg.get("img_size"),
        "years": list(years), "grid_tiles": [rows, cols], "tile_km2": tile_km2,
        "valid_tiles": int(valid.sum()),
        "class_tiles": {years[0]: {n: int((lb == k).sum()) for k, n in enumerate(cd.CLASS_NAMES)},
                        years[1]: {n: int((la == k).sum()) for k, n in enumerate(cd.CLASS_NAMES)}},
        "transition_tiles_from_rows_to_cols": trans.tolist(),
        "changed_tiles": int(trans.sum() - np.trace(trans)),
        "area_km2": {
            "forest_to_other": float(trans[0, 1:].sum() * tile_km2),
            "to_forest": float(trans[1:, 0].sum() * tile_km2),
            "to_built_up": float((trans[0, 1] + trans[2, 1]) * tile_km2),
            "built_up_to_other": float(trans[1, 2] * tile_km2),
        },
        "mean_confidence": {years[0]: float(pb.max(-1)[lb >= 0].mean()),
                            years[1]: float(pa.max(-1)[la >= 0].mean())},
    }

    wc_path = spec.get("worldcover")
    if wc_path and (ROOT / wc_path).exists():
        wc, _, _ = cd.read_geotiff(str(ROOT / wc_path))
        wmaj, _ = cd.worldcover_tiles(wc, rows, cols)
        out["worldcover_2021"] = {
            "ref_tiles": {n: int((wmaj == k).sum()) for k, n in enumerate(cd.CLASS_NAMES)},
            f"vs_{years[0]}": cd.agreement(lb, wmaj),
            f"vs_{years[1]}": cd.agreement(la, wmaj),
        }

    h_path = spec.get("hansen")
    if h_path and (ROOT / h_path).exists():
        hs, hres, horigin = cd.read_geotiff(str(ROOT / h_path))
        ly = spec.get("loss_years", (21, 25))
        _, loss = cd.hansen_tiles(hs, hres, horigin, origin, res, rows, cols, ly)
        f2o = valid & (lb == 0) & (la != 0)
        stay = valid & (lb == 0) & (la == 0)
        hot = valid & (loss >= 0.10)
        out["hansen"] = {
            "loss_years": [2000 + ly[0], 2000 + ly[1]],
            "scene_loss_km2": float(loss[valid].sum() * tile_km2),
            "mean_loss_frac_in_forest_to_other_tiles": float(loss[f2o].mean()) if f2o.any() else None,
            "mean_loss_frac_in_stable_forest_tiles": float(loss[stay].mean()) if stay.any() else None,
            "mean_loss_frac_all_tiles": float(loss[valid].mean()),
            "tiles_with_10pct_loss": int(hot.sum()),
            "of_those_flagged_forest_to_other": int((hot & f2o).sum()),
            "forest_to_other_tiles": int(f2o.sum()),
            "of_those_with_any_hansen_loss": int((f2o & (loss > 0)).sum()),
        }

    return {"summary": out, "labels": (lb, la),
            "rgb": ((cd.stretch(before) * 255).astype(np.uint8), (cd.stretch(after) * 255).astype(np.uint8))}
