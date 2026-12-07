"""TerraVision demo dashboard.

Run from the repo root:
    pip install -r app/requirements.txt
    streamlit run app/streamlit_app.py

Tabs:
  1. Classify a tile   -- upload a satellite patch (or pick a EuroSAT sample) and see the prediction
  2. Detect change     -- before/after scenes -> class maps, change map, km^2 statistics
  3. Experiments       -- every run in results/ compared side by side (picks up new runs automatically)
"""
from __future__ import annotations

import io
import random

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

import terra_models as tm

st.set_page_config(page_title="TerraVision", page_icon="🛰️", layout="wide")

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
loadable = [e for e in entries if e.checkpoint is not None]

st.sidebar.title("🛰️ TerraVision")
st.sidebar.caption("Land-cover classification and change detection on Sentinel-2 imagery · "
                   "COMP 569 Group 10")

lm = None
if loadable:
    best = max(loadable, key=lambda e: e.test_macro_f1 or 0)
    labels = [e.label for e in loadable]
    choice = st.sidebar.selectbox("Model", labels, index=loadable.index(best),
                                  help="Every results/<run>/best_model.pt and runs/<run>/best.pt found. "
                                       "Defaults to the best test macro-F1.")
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
        st.sidebar.caption(f"Architecture: {lm.arch} · device: {lm.device}")
else:
    st.sidebar.warning(
        "No trained weights found. Copy a `best_model.pt` into its `results/<run>/` folder "
        "(they're git-ignored, so get them from whoever trained the model). "
        "The Experiments tab still works without them.")

if st.sidebar.button("Rescan for models"):
    get_entries.clear()
    st.rerun()

samples = get_samples()


def need_model() -> bool:
    if lm is None:
        st.info("Load a trained model first (see the sidebar).")
        return False
    return True


tab_classify, tab_change, tab_exp = st.tabs(["🔍 Classify a tile", "🌳 Detect change", "📊 Experiments"])

# --------------------------------------------------------------------------- #
# Tab 1: classify a tile
# --------------------------------------------------------------------------- #
with tab_classify:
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
        if c3.button("🎲 New samples", width="stretch") or "pick" not in st.session_state \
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
                    verdict = f" · true: {truth} {'✅' if ok else '❌'}"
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


with tab_change:
    st.subheader("How did this area change?")
    st.caption("Each scene is cut into 64×64 px tiles, every tile is classified, and the two class maps "
               "are compared. At Sentinel-2's 10 m resolution one tile is "
               f"{TILE_KM2:.2f} km².")
    mode = st.radio("Scenes", ["Simulated demo (EuroSAT tiles)", "Upload before / after"],
                    horizontal=True, label_visibility="collapsed",
                    index=0 if samples else 1)

    before_img = after_img = truth_b = truth_a = None
    if mode.startswith("Upload"):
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
        st.caption("⚠️ Simulated: stitched from EuroSAT held-out test tiles with a made-up forest-loss and "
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
with tab_exp:
    st.subheader("Experiment results")
    st.caption("Read from `results/<run>/test_metrics.json` (and `runs/`). New runs appear here after "
               "**Rescan for models**. All runs share the same 70/15/15 split (test set: 4,050 tiles).")
    with_metrics = [e for e in entries if e.metrics.get("test_accuracy") is not None]
    if not with_metrics:
        st.info("No `test_metrics.json` files found yet.")
    else:
        rows = []
        for e in with_metrics:
            m = e.metrics
            pc = m.get("per_class", {})
            row = {
                "run": e.name,
                "model": m.get("model", ""),
                "mode": m.get("mode", ""),
                "class weights": m.get("class_weights", m.get("config", {}).get("class_weights")),
                "test acc": m.get("test_accuracy"),
                "test macro-F1": m.get("test_macro_f1"),
                "best val F1": m.get("best_val_macro_f1", m.get("best_val_f1")),
            }
            for c in tm.CLASS_NAMES:
                if c in pc:
                    row[f"F1 {c}"] = pc[c].get("f1-score")
            row["weights here"] = "✅" if e.checkpoint else "—"
            rows.append(row)
        df = pd.DataFrame(rows).sort_values("test macro-F1", ascending=False)
        pct_cols = [c for c in df.columns if c.startswith(("test", "best", "F1"))]
        st.dataframe(df.style.format({c: "{:.2%}" for c in pct_cols}, na_rep="")
                     .highlight_max(subset=["test macro-F1"], color="#d9f0d3"),
                     width="stretch", hide_index=True)

        long = df.melt(id_vars="run", value_vars=["test acc", "test macro-F1"], var_name="metric")
        lo = max(0.0, float(long["value"].min()) - 0.02)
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
        st.caption("The axis starts near the lowest score so small gaps are visible.")

        pick = st.selectbox("Show figures for", list(df["run"]))
        e = next(x for x in with_metrics if x.name == pick)
        c1, c2 = st.columns(2)
        for col, fname, cap in [(c1, "curves.png", "Training curves"),
                                (c2, "confusion_matrix.png", "Test confusion matrix")]:
            p = e.run_dir / fname
            if p.exists():
                col.image(str(p), caption=cap, width="stretch")
