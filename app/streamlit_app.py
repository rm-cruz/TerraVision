"""TerraVision demo dashboard.

Run from the repo root:
    pip install -r app/requirements.txt
    streamlit run app/streamlit_app.py

Tabs:
  1. Classify a tile   -- upload a satellite patch (or pick a EuroSAT sample) and see the prediction
  2. Detect change     -- E9 results on real Sentinel-2 scenes (reports/e9), a live E9 re-run when the
                          scenes are on this computer, or a simulated demo / your own images
  3. Experiments       -- E1-E9, read from results/ and reports/e9
"""
from __future__ import annotations

import io
import random

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import e9_live
import terra_models as tm

st.set_page_config(page_title="TerraVision", layout="wide")

TILE = 64          # EuroSAT tile size in pixels
PIXEL_M = 10       # Sentinel-2 RGB resolution
TILE_KM2 = (TILE * PIXEL_M / 1000) ** 2


# --------------------------------------------------------------------------- #
# Cached helpers
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=30)
def get_entries():
    return tm.discover()


@st.cache_resource
def get_model(run_dir: str):
    entry = next(e for e in tm.discover() if str(e.run_dir) == run_dir)
    return tm.load_entry(entry)


@st.cache_data(ttl=30)
def get_e9():
    return tm.discover_e9()


@st.cache_data
def get_samples():
    return tm.list_samples()


def class_map_to_rgb(cmap: np.ndarray, names: list[str]) -> np.ndarray:
    palette = np.array([[int(tm.color_for(n, i)[k:k + 2], 16) for k in (1, 3, 5)]
                        for i, n in enumerate(names)], dtype=np.uint8)
    return palette[cmap]


def upscale(arr: np.ndarray, size: tuple[int, int]) -> Image.Image:
    return Image.fromarray(arr).resize(size, Image.NEAREST)


def overlay(base: Image.Image, colors: np.ndarray, alpha: float) -> Image.Image:
    top = upscale(colors, base.size).convert("RGB")
    return Image.blend(base.convert("RGB"), top, alpha)


def legend(names: list[str]):
    chips = " ".join(
        f"<span style='display:inline-block;width:12px;height:12px;background:{tm.color_for(n, i)};"
        f"border-radius:2px;margin:0 4px 0 12px;vertical-align:middle'></span>{n}"
        for i, n in enumerate(names))
    st.markdown(chips, unsafe_allow_html=True)


def prob_chart(probs: np.ndarray, names: list[str]):
    df = pd.DataFrame({"class": names, "probability": probs})
    st.vega_lite_chart(df, {
        "mark": {"type": "bar", "cornerRadiusEnd": 3},
        "encoding": {
            "y": {"field": "class", "type": "nominal", "sort": names, "title": None,
                  "axis": {"labelOverlap": False}},
            "x": {"field": "probability", "type": "quantitative", "scale": {"domain": [0, 1]},
                  "axis": {"format": "%"}, "title": None},
            "color": {"field": "class", "type": "nominal", "legend": None,
                      "scale": {"domain": names, "range": [tm.color_for(n, i) for i, n in enumerate(names)]}},
            "tooltip": [{"field": "class"}, {"field": "probability", "format": ".1%"}],
        },
        "height": 34 * len(names),
    }, width="stretch")


# --------------------------------------------------------------------------- #
# Sidebar: model picker
# --------------------------------------------------------------------------- #
entries = get_entries()
loadable = [e for e in entries if e.checkpoint is not None and e.rgb_ok]

st.sidebar.title("TerraVision")
st.sidebar.caption("Land-cover classification and change detection on Sentinel-2 imagery · "
                   "COMP 569 Group 10")

lm = None
if loadable:
    preferred = [e for e in loadable if e.name == tm.DEFAULT_RUN]
    best = preferred[0] if preferred else max(loadable, key=lambda e: e.test_macro_f1 or 0)
    labels = [e.label for e in loadable]
    choice = st.sidebar.selectbox("Model", labels, index=loadable.index(best),
                                  help=f"Every RGB model with weights in results/<run>/best_model.pt. "
                                       f"Defaults to {tm.DEFAULT_RUN} (the final model), or the best "
                                       "test macro-F1 if its weights aren't here.")
    if not preferred:
        st.sidebar.caption(f"The final model's weights (`results/{tm.DEFAULT_RUN}/best_model.pt`) "
                           "aren't on this computer, so the best available model is used instead.")
    entry = loadable[labels.index(choice)]
    try:
        with st.spinner(f"Loading {entry.name}…"):
            lm = get_model(str(entry.run_dir))
    except Exception as exc:  # noqa: BLE001
        st.sidebar.error(f"Could not load {entry.name}: {exc}")
    if lm:
        m = entry.metrics
        scores = []
        if m.get("test_accuracy") is not None:
            scores.append(f"test accuracy **{m['test_accuracy']:.2%}**")
        if m.get("test_macro_f1") is not None:
            scores.append(f"macro-F1 **{m['test_macro_f1']:.2%}**")
        if scores:
            st.sidebar.markdown(" · ".join(scores))
        st.sidebar.caption(f"Architecture: {lm.arch} · input {lm.net_size} px · device: {lm.device}")
else:
    st.sidebar.warning(
        f"No trained weights found. Copy `best_model.pt` into `results/{tm.DEFAULT_RUN}/` "
        "(checkpoints are git-ignored, so ask whoever trained the model). "
        "The E9 results and the Experiments tab still work without them.")

if st.sidebar.button("Rescan for models"):
    get_entries.clear()
    st.rerun()

samples = get_samples()


def need_model() -> bool:
    if lm is None:
        st.info("Load a trained model first (see the sidebar).")
        return False
    return True


# A keyed selector instead of st.tabs: st.tabs forgets the open tab whenever a widget reruns the
# script, which sent you back to the first tab. The key keeps the choice in session state.
VIEWS = ["Classify a tile", "Detect change", "Experiments"]
view = st.radio("View", VIEWS, horizontal=True, key="view", label_visibility="collapsed")
st.divider()

# --------------------------------------------------------------------------- #
# Tab 1: classify a tile
# --------------------------------------------------------------------------- #
if view == "Classify a tile":
    st.subheader("What land cover is in this tile?")
    st.caption("The model sees a 64×64 px Sentinel-2 RGB patch (640 m × 640 m) and predicts "
               "Forest, Built-up (Residential, Industrial, Highway) or Other.")
    src = st.radio("Image source", ["EuroSAT sample", "Upload"], horizontal=True,
                   index=0 if samples else 1, label_visibility="collapsed")

    images: list[tuple[str, Image.Image, str | None]] = []   # (name, image, true coarse label)
    if src == "Upload":
        files = st.file_uploader("Satellite tiles (JPG/PNG)", type=["jpg", "jpeg", "png"],
                                 accept_multiple_files=True)
        for f in files or []:
            images.append((f.name, Image.open(f).convert("RGB"), None))
    elif not samples:
        st.warning("EuroSAT isn't in `data/` on this computer. Run `python simple_cnn.py --download` "
                   "once (or put it at `data/EuroSAT/2750`), or upload your own tiles.")
    else:
        c1, c2, c3 = st.columns([2, 1, 1])
        fine = c1.selectbox("EuroSAT class", ["Random"] + list(samples))
        n = c2.number_input("How many", 1, 12, 6)
        if c3.button("New samples", width="stretch") or "pick" not in st.session_state \
                or st.session_state.get("pick_key") != (fine, n):
            pool = [p for c, ps in samples.items() for p in ps] if fine == "Random" else samples[fine]
            st.session_state.pick = random.sample(pool, min(n, len(pool)))
            st.session_state.pick_key = (fine, n)
        for p in st.session_state.pick:
            images.append((p.name, Image.open(p).convert("RGB"), tm.FINE_TO_COARSE.get(p.parent.name)))

    if images and need_model():
        n_right = n_known = 0
        cols = st.columns(3)
        for i, (name, img, truth) in enumerate(images):
            probs = tm.predict_tile(lm, img)
            k = int(probs.argmax())
            pred = lm.class_names[k]
            with cols[i % 3].container(border=True):
                st.image(img.resize((192, 192), Image.NEAREST), width="stretch")
                verdict = ""
                if truth:
                    n_known += 1
                    ok = truth == pred
                    n_right += ok
                    verdict = f" · true: {truth} ({'correct' if ok else 'wrong'})"
                st.markdown(f"**{pred}** ({probs[k]:.1%}){verdict}")
                prob_chart(probs, lm.class_names)
                st.caption(name)
        if n_known:
            st.success(f"{n_right} of {n_known} correct on these samples.")

# --------------------------------------------------------------------------- #
# Tab 2: change detection
# --------------------------------------------------------------------------- #
def simulate_scene(samples: dict, grid: int, seed: int):
    """Build a fake 'before' scene from EuroSAT tiles, then clear forest / grow a town for 'after'.

    Clearly a simulation: real before/after scenes come from Sentinel-2 exports (Experiment 9).
    """
    rng = random.Random(seed)
    pools = {c: [p for f in fines if f in samples for p in samples[f]] for c, fines in tm.GROUPS.items()}
    yy, xx = np.mgrid[0:grid, 0:grid]
    before = np.full((grid, grid), "Other", dtype=object)
    before[xx + yy < grid] = "Forest"                       # forest in the top-left half
    before[(yy > grid * 0.6) & (xx > grid * 0.6)] = "Built-up"  # town in the bottom-right
    after = before.copy()
    # Deforestation front: the forest edge retreats by ~2 tiles, cleared to farmland
    after[(xx + yy >= grid - 3) & (xx + yy < grid) & (before == "Forest")] = "Other"
    # Urban sprawl: the town grows up and to the left
    after[(yy > grid * 0.45) & (xx > grid * 0.45) & (before != "Forest")] = "Built-up"

    def render(layout):
        canvas = Image.new("RGB", (grid * TILE, grid * TILE))
        for r in range(grid):
            for c in range(grid):
                canvas.paste(Image.open(rng.choice(pools[layout[r, c]])).convert("RGB"), (c * TILE, r * TILE))
        return canvas

    return render(before), render(after), before, after


def e9_headline(summary: dict):
    """The numbers quoted in the presentation, straight from change_summary.json."""
    names = tm.CLASS_NAMES
    years = summary.get("years", ["2020", "2025"])
    trans = np.array(summary["transition_tiles_from_rows_to_cols"])
    valid = summary["valid_tiles"]
    km2 = summary["tile_km2"]
    f2o = int(trans[0, 1:].sum())
    to_bu = int(trans[0, 1] + trans[2, 1])
    h = summary.get("hansen")
    wc = summary.get("worldcover_2021")

    c = st.columns(4)
    c[0].metric(f"Tiles analysed ({km2:.2f} km² each)", f"{valid:,}")
    c[1].metric(f"Forest to Other ({f2o} tiles)", f"{summary['area_km2']['forest_to_other']:.1f} km²")
    c[2].metric(f"New built-up ({to_bu} tiles)", f"{summary['area_km2']['to_built_up']:.1f} km²")
    c[3].metric(f"Any class change ({summary['changed_tiles']} tiles)",
                f"{summary['changed_tiles'] / valid:.1%}")

    if h:
        st.markdown(
            f"**Checked against Hansen Global Forest Change ({h['loss_years'][0]} to {h['loss_years'][1]}):** "
            f"Hansen records {h['scene_loss_km2']:.1f} km² of forest loss in this scene; the model flagged "
            f"{summary['area_km2']['forest_to_other']:.1f} km² as Forest to Other. "
            f"{h['of_those_with_any_hansen_loss']} of the {h['forest_to_other_tiles']} flagged tiles contain "
            f"Hansen-recorded loss."
            + (f" Flagged tiles lost {h['mean_loss_frac_in_forest_to_other_tiles']:.0%} of their area on average, "
               f"vs. {h['mean_loss_frac_in_stable_forest_tiles']:.1%} for tiles that stayed Forest."
               if h.get("mean_loss_frac_in_forest_to_other_tiles") is not None
               and h.get("mean_loss_frac_in_stable_forest_tiles") is not None else ""))
    if wc:
        a0, a1 = wc.get(f"vs_{years[0]}", {}), wc.get(f"vs_{years[1]}", {})
        if a0 and a1:
            st.markdown(f"**Agreement with ESA WorldCover 2021** (majority class per tile): "
                        f"{a0['overall_agreement']:.1%} for {years[0]}, {a1['overall_agreement']:.1%} "
                        f"for {years[1]}.")

    c1, c2 = st.columns(2)
    ct = summary["class_tiles"]
    share = pd.DataFrame({
        f"{years[0]} tiles": [ct[years[0]][n] for n in names],
        f"{years[1]} tiles": [ct[years[1]][n] for n in names],
    }, index=names)
    share[f"{years[0]} km²"] = (share[f"{years[0]} tiles"] * km2).round(1)
    share[f"{years[1]} km²"] = (share[f"{years[1]} tiles"] * km2).round(1)
    c1.markdown("**Land cover by year**")
    c1.dataframe(share, width="stretch")
    c2.markdown(f"**Transitions (tiles; rows = {years[0]}, columns = {years[1]})**")
    c2.dataframe(pd.DataFrame(trans, index=names, columns=names), width="stretch")
    mc = summary.get("mean_confidence", {})
    if mc:
        st.caption(f"Model: {summary.get('checkpoint')} ({summary.get('img_size')} px input). Mean confidence: "
                   + ", ".join(f"{y} {v:.1%}" for y, v in mc.items()) + ".")


def e9_maps(lb: np.ndarray, la: np.ndarray, rgb_b: np.ndarray, rgb_a: np.ndarray, years):
    names = tm.CLASS_NAMES
    alpha = st.slider("Overlay opacity", 0.0, 1.0, 0.45, 0.05, key="e9_alpha")
    legend(names)
    rows, cols_ = lb.shape
    crop = (0, 0, cols_ * TILE, rows * TILE)
    bimg, aimg = Image.fromarray(rgb_b).crop(crop), Image.fromarray(rgb_a).crop(crop)

    def colors(lbl):
        rgb = class_map_to_rgb(np.where(lbl < 0, 0, lbl), names)
        rgb[lbl < 0] = 255
        return rgb

    change = np.full((rows, cols_, 3), 240, dtype=np.uint8)
    valid = (lb >= 0) & (la >= 0)
    change[valid & (lb != la)] = (253, 174, 97)
    change[valid & (lb == 0) & (la != 0)] = (123, 50, 148)
    change[valid & (lb != 1) & (la == 1)] = (215, 48, 39)
    c1, c2, c3 = st.columns(3)
    c1.image(overlay(bimg, colors(lb), alpha), caption=years[0], width="stretch")
    c2.image(overlay(aimg, colors(la), alpha), caption=years[1], width="stretch")
    c3.image(overlay(aimg, change, 0.6), caption="Change", width="stretch")
    st.markdown("<span style='color:#7b3294'>&#9632;</span> forest loss &nbsp; "
                "<span style='color:#d73027'>&#9632;</span> new built-up &nbsp; "
                "<span style='color:#fdae61'>&#9632;</span> other change", unsafe_allow_html=True)


if view == "Detect change":
    st.subheader("How did this area change?")
    st.caption("Each scene is cut into 64×64 px tiles (640 m × 640 m at Sentinel-2's 10 m resolution), "
               "every tile is classified for both dates, and the two class maps are compared.")
    e9_reports = get_e9()
    mode_opts = (["E9 results (real Sentinel-2 scenes)"] if e9_reports else []) + \
        ["Re-run E9 live", "Simulated demo (EuroSAT tiles)", "Upload before / after"]
    mode = st.radio("Scenes", mode_opts, horizontal=True, label_visibility="collapsed")

    if mode.startswith("E9 results"):
        rep_labels = [r.label for r in e9_reports]
        pick_r = st.selectbox("Region and model", rep_labels,
                              help="Each folder in reports/e9, written by experiments/change_detection.py "
                                   "(run_e9.sh).")
        r = e9_reports[rep_labels.index(pick_r)]
        e9_headline(r.summary)
        fig = r.folder / "change_maps.png"
        if fig.exists():
            st.image(str(fig), caption=f"reports/e9/{r.folder.name}/change_maps.png", width="stretch")
        st.caption("Read from the saved E9 outputs, so these are exactly the numbers in the report. "
                   "To recompute them here, use Re-run E9 live.")

    elif mode.startswith("Re-run"):
        e9_runs = [e for e in entries if e.checkpoint is not None and e.rgb_ok and e.kind == "results"
                   and (e.run_dir / "config.json").exists()]
        regions = [k for k, spec in tm.E9_SCENES.items() if e9_live.scenes_available(spec)]
        if not e9_runs:
            st.info(f"Needs a checkpoint, e.g. `results/{tm.DEFAULT_RUN}/best_model.pt` "
                    "(git-ignored; ask whoever trained it).")
        elif not regions:
            st.info("Needs the E9 scene GeoTIFFs in `data/scenes/` (git-ignored; the same files `run_e9.sh` "
                    "uses, e.g. `Amazon_2020_RGB.tif` and `Amazon_2025_RGB.tif`).")
        else:
            c1, c2 = st.columns(2)
            region = c1.selectbox("Region", regions)
            names_r = [e.name for e in e9_runs]
            default_i = names_r.index(tm.DEFAULT_RUN) if tm.DEFAULT_RUN in names_r else 0
            run_name = c2.selectbox("Model", names_r, index=default_i)
            if st.button("Run change detection", type="primary"):
                run_dir = next(e.run_dir for e in e9_runs if e.name == run_name)
                try:
                    with st.spinner("Classifying both scenes…"):
                        st.session_state.e9_live = e9_live.run(run_dir, region, tm.E9_SCENES[region])
                except Exception as exc:  # noqa: BLE001
                    st.error(f"E9 run failed: {exc}")
            res = st.session_state.get("e9_live")
            if res and res["summary"]["region"] == region and res["summary"]["checkpoint"] == run_name:
                e9_maps(*res["labels"], *res["rgb"], res["summary"]["years"])
                e9_headline(res["summary"])
                saved = next((r for r in e9_reports if r.region == region and r.run == run_name), None)
                if saved:
                    same = (saved.summary["transition_tiles_from_rows_to_cols"]
                            == res["summary"]["transition_tiles_from_rows_to_cols"])
                    st.caption("Matches the saved reports/e9 result." if same else
                               "Differs from the saved reports/e9 result: check the checkpoint and scenes.")

    before_img = after_img = truth_b = truth_a = None
    if mode.startswith(("E9", "Re-run")):
        pass
    elif mode.startswith("Upload"):
        c1, c2 = st.columns(2)
        fb = c1.file_uploader("Before", type=["png", "jpg", "jpeg", "tif", "tiff"], key="before")
        fa = c2.file_uploader("After", type=["png", "jpg", "jpeg", "tif", "tiff"], key="after")
        st.caption("Use two RGB exports of the same bounding box at 10 m/pixel, same season, low cloud "
                   "(e.g. from Copernicus Browser or Google Earth Engine).")
        if fb and fa:
            before_img, after_img = Image.open(fb).convert("RGB"), Image.open(fa).convert("RGB")
    elif not samples:
        st.warning("The simulated demo needs EuroSAT in `data/`. Upload two scenes instead.")
    else:
        c1, c2 = st.columns(2)
        grid = c1.slider("Scene size (tiles per side)", 6, 16, 10)
        seed = c2.number_input("Random seed", 0, 9999, 7)
        before_img, after_img, truth_b, truth_a = simulate_scene(samples, grid, int(seed))
        st.caption("Simulated: stitched from EuroSAT held-out test tiles with a made-up forest-loss and "
                   "town-growth pattern, so the true answer is known. Real scenes come from Experiment 9.")

    if before_img is not None and need_model():
        if before_img.size != after_img.size:
            w, h = min(before_img.width, after_img.width), min(before_img.height, after_img.height)
            st.warning(f"Scene sizes differ; cropping both to {w}×{h}. Make sure they're co-registered.")
            before_img, after_img = before_img.crop((0, 0, w, h)), after_img.crop((0, 0, w, h))
        try:
            with st.spinner("Classifying tiles…"):
                map_b, prob_b = tm.predict_scene(lm, before_img, TILE)
                map_a, prob_a = tm.predict_scene(lm, after_img, TILE)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        names = lm.class_names
        k = len(names)
        rows, cols_ = map_b.shape
        crop = (0, 0, cols_ * TILE, rows * TILE)
        bimg, aimg = before_img.crop(crop), after_img.crop(crop)

        alpha = st.slider("Overlay opacity", 0.0, 1.0, 0.45, 0.05)
        legend(names)
        c1, c2, c3 = st.columns(3)
        c1.image(overlay(bimg, class_map_to_rgb(map_b, names), alpha), caption="Before", width="stretch")
        c2.image(overlay(aimg, class_map_to_rgb(map_a, names), alpha), caption="After", width="stretch")

        change = np.full((rows, cols_, 3), 240, dtype=np.uint8)
        change[map_b != map_a] = (253, 174, 97)                       # any change: orange
        if "Forest" in names:
            f = names.index("Forest")
            change[(map_b == f) & (map_a != f)] = (123, 50, 148)      # forest loss: purple
        if "Built-up" in names:
            u = names.index("Built-up")
            change[(map_b != u) & (map_a == u)] = (215, 48, 39)       # new built-up: red
        c3.image(overlay(aimg, change, 0.6), caption="Change", width="stretch")
        st.markdown(
            "<span style='color:#7b3294'>■</span> forest loss &nbsp; "
            "<span style='color:#d73027'>■</span> new built-up &nbsp; "
            "<span style='color:#fdae61'>■</span> other change", unsafe_allow_html=True)

        n_tiles = map_b.size
        st.markdown("#### Summary")
        mcols = st.columns(k + 1)
        mcols[0].metric("Tiles changed", f"{(map_b != map_a).mean():.1%}", f"{int((map_b != map_a).sum())} of {n_tiles}",
                        delta_color="off")
        table = []
        for i, n in enumerate(names):
            b, a = int((map_b == i).sum()), int((map_a == i).sum())
            mcols[i + 1].metric(f"{n} area", f"{a * TILE_KM2:.2f} km²", f"{(a - b) * TILE_KM2:+.2f} km²",
                                delta_color="normal" if n == "Forest" else "inverse" if n == "Built-up" else "off")
            table.append({"class": n, "before (km²)": round(b * TILE_KM2, 2), "after (km²)": round(a * TILE_KM2, 2),
                          "before %": round(100 * b / n_tiles, 1), "after %": round(100 * a / n_tiles, 1),
                          "change (pts)": round(100 * (a - b) / n_tiles, 1)})

        c1, c2 = st.columns(2)
        c1.markdown("**Land-cover share**")
        c1.dataframe(pd.DataFrame(table).set_index("class"), width="stretch")
        from satclass.scene import transition_matrix
        trans = transition_matrix(map_b, map_a, k)
        c2.markdown("**Transitions (tiles, rows = before, columns = after)**")
        c2.dataframe(pd.DataFrame(trans, index=names, columns=names), width="stretch")

        st.caption(f"Mean confidence: before {prob_b.max(-1).mean():.1%}, after {prob_a.max(-1).mean():.1%}.")

        if truth_b is not None:
            idx = {n: i for i, n in enumerate(names)}
            tb = np.vectorize(idx.get)(truth_b)
            ta = np.vectorize(idx.get)(truth_a)
            acc = ((map_b == tb).mean() + (map_a == ta).mean()) / 2
            true_change = tb != ta
            found = (map_b != map_a)
            tp = int((true_change & found).sum())
            st.info(f"**Against the simulated ground truth:** tile accuracy {acc:.1%}; "
                    f"found {tp} of {int(true_change.sum())} truly changed tiles, "
                    f"with {int((found & ~true_change).sum())} false alarms.")

        buf = io.StringIO()
        pd.DataFrame(table).to_csv(buf, index=False)
        st.download_button("Download summary CSV", buf.getvalue(), "change_summary.csv", "text/csv")

# --------------------------------------------------------------------------- #
# Tab 3: experiments
# --------------------------------------------------------------------------- #
def describe(e) -> str:
    """Short human description of a run from its metrics/config."""
    m, c = e.metrics, e.config
    model = m.get("model", "")
    bits = ["SimpleCNN" if model.startswith("SimpleCNN") else model]
    mode = m.get("mode")
    if mode:
        bits.append(mode)
    elif model.startswith("SimpleCNN"):
        bits.append("from scratch")
    size = m.get("img_size") or c.get("img_size")
    if size:
        bits.append(f"{size} px")
    bands = c.get("bands")
    if bands == "rgb":
        bits.append("multispectral RGB")
    elif bands == "rgbn":
        bits.append("multispectral RGB+NIR")
    limit = c.get("limit_per_class") or m.get("config", {}).get("limit_per_class")
    if limit:
        bits.append(f"{limit} train images/class")
    cw = m.get("class_weights", m.get("config", {}).get("class_weights"))
    if cw:
        bits.append("class-weighted loss")
    if c.get("no_augment") or m.get("config", {}).get("no_augment") or e.name.endswith("noaug"):
        bits.append("no augmentation")
    return ", ".join(b for b in bits if b)


def runs_table(runs) -> pd.DataFrame:
    rows = []
    for e in runs:
        m = e.metrics
        pc = m.get("per_class", {})
        row = {"run": e.name, "setup": describe(e),
               "test acc": m.get("test_accuracy"), "test macro-F1": m.get("test_macro_f1"),
               "best val F1": m.get("best_val_macro_f1", m.get("best_val_f1"))}
        for cname in tm.CLASS_NAMES:
            if cname in pc:
                row[f"F1 {cname}"] = pc[cname].get("f1-score")
        params = m.get("trainable_params", m.get("params"))
        row["trainable params"] = f"{params:,}" if isinstance(params, int) else ""
        row["weights here"] = "yes" if e.checkpoint else "no"
        rows.append(row)
    return pd.DataFrame(rows)


def show_runs_table(df: pd.DataFrame, highlight: bool = True):
    pct_cols = [c for c in df.columns if c.startswith(("test", "best", "F1"))]
    sty = df.style.format({c: "{:.2%}" for c in pct_cols}, na_rep="")
    if highlight and len(df) > 1:
        sty = sty.highlight_max(subset=["test macro-F1"], color="#d9f0d3")
    st.dataframe(sty, width="stretch", hide_index=True)


def dot_chart(df: pd.DataFrame):
    long = df.melt(id_vars="run", value_vars=["test acc", "test macro-F1"], var_name="metric").dropna()
    lo = max(0.0, float(long["value"].min()) - 0.01)
    st.vega_lite_chart(long, {
        "mark": {"type": "point", "filled": True, "size": 110, "opacity": 1},
        "encoding": {
            "y": {"field": "run", "type": "nominal", "sort": list(df["run"]), "title": None},
            "x": {"field": "value", "type": "quantitative", "scale": {"domain": [lo, 1], "nice": False},
                  "axis": {"format": ".1%", "tickCount": 6}, "title": None},
            "color": {"field": "metric", "type": "nominal",
                      "scale": {"range": ["#4c78a8", "#f58518"]}, "legend": {"orient": "top", "title": None}},
            "shape": {"field": "metric", "type": "nominal", "legend": None},
            "tooltip": [{"field": "run"}, {"field": "metric"}, {"field": "value", "format": ".2%"}],
        },
        "height": {"step": 34},
    }, width="stretch")
    st.caption("The axis starts just below the lowest score so small gaps are visible.")


def show_figures(runs, key: str):
    with_figs = [e for e in runs if (e.run_dir / "curves.png").exists()
                 or (e.run_dir / "confusion_matrix.png").exists()]
    if not with_figs:
        return
    pick = st.selectbox("Show figures for", [e.name for e in with_figs], key=key)
    e = next(x for x in with_figs if x.name == pick)
    c1, c2 = st.columns(2)
    for col, fname, cap in [(c1, "curves.png", "Training curves"),
                            (c2, "confusion_matrix.png", "Test confusion matrix")]:
        p = e.run_dir / fname
        if p.exists():
            col.image(str(p), caption=f"{e.name}: {cap}", width="stretch")


if view == "Experiments":
    st.subheader("Experiment results")
    st.caption("Read from `results/<run>/test_metrics.json` and `reports/e9/`. Every classifier is tested on "
               "the same held-out split (4,050 tiles). New runs appear after Rescan for models.")
    by_name = {e.name: e for e in entries if e.metrics.get("test_accuracy") is not None}
    e9_reports = get_e9()

    final = by_name.get(tm.DEFAULT_RUN)
    if final:
        st.markdown(f"**Final model: {tm.DEFAULT_RUN}** ({describe(final)}): test accuracy "
                    f"**{final.test_accuracy:.2%}**, macro-F1 **{final.test_macro_f1:.2%}**.")

    exp_ids = [x[0] for x in tm.EXPERIMENTS] + ["E9", "All runs"]
    exp_labels = {x[0]: f"{x[0]}: {x[1]}" for x in tm.EXPERIMENTS}
    exp_labels["E9"] = "E9: Real-world change detection (Amazon, Inland Empire)"
    exp_labels["All runs"] = "All runs"
    choice = st.radio("Experiment", exp_ids, horizontal=True, format_func=lambda k: k)
    st.markdown(f"#### {exp_labels[choice]}")

    if choice == "All runs":
        if not by_name:
            st.info("No `test_metrics.json` files found yet.")
        else:
            df = runs_table(by_name.values()).sort_values("test macro-F1", ascending=False)
            show_runs_table(df)
            dot_chart(df)
            show_figures(list(by_name.values()), key="fig_all")

    elif choice == "E9":
        if not e9_reports:
            st.info("No E9 outputs found in `reports/e9/`.")
        else:
            rows = []
            for r in e9_reports:
                s_ = r.summary
                trans = np.array(s_["transition_tiles_from_rows_to_cols"])
                h = s_.get("hansen") or {}
                wc = s_.get("worldcover_2021") or {}
                yrs = s_.get("years", ["2020", "2025"])
                rows.append({
                    "region": r.region, "model": r.run, "tiles": s_["valid_tiles"],
                    "Forest to Other (tiles)": int(trans[0, 1:].sum()),
                    "Forest to Other (km²)": round(s_["area_km2"]["forest_to_other"], 1),
                    "new built-up (km²)": round(s_["area_km2"]["to_built_up"], 1),
                    "Hansen loss (km²)": round(h["scene_loss_km2"], 1) if h else None,
                    "flagged tiles with Hansen loss": (f"{h['of_those_with_any_hansen_loss']} of "
                                                       f"{h['forest_to_other_tiles']}") if h else "",
                    f"WorldCover agreement {yrs[1]}": wc.get(f"vs_{yrs[1]}", {}).get("overall_agreement"),
                })
            df9 = pd.DataFrame(rows)
            st.dataframe(df9.style.format({c: "{:.1%}" for c in df9.columns if c.startswith("WorldCover")},
                                          na_rep="").format({c: "{:.1f}" for c in df9.columns if "km²" in c},
                                                            na_rep=""),
                         width="stretch", hide_index=True)
            st.caption("Hansen Global Forest Change is only available for the Amazon scene. "
                       "Open the Detect change tab for the full maps and tables.")

    else:
        _, question, run_names = next(x for x in tm.EXPERIMENTS if x[0] == choice)
        runs = [by_name[n] for n in run_names if n in by_name]
        missing = [n for n in run_names if n not in by_name]
        if not runs:
            st.info(f"No results yet for {choice} (expected: {', '.join(run_names)}).")
        else:
            df = runs_table(runs)
            show_runs_table(df)
            dot_chart(df)
            if missing:
                st.caption("Missing from results/: " + ", ".join(missing))
            show_figures(runs, key=f"fig_{choice}")
