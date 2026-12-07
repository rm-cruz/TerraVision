# TerraVision demo dashboard

A Streamlit app for the final presentation. It only **reads** the experiment outputs and
reuses `satclass/scene.py` for tiling; it doesn't change any training code.

```bash
pip install -r requirements.txt -r app/requirements.txt
streamlit run app/streamlit_app.py          # from the repo root; opens http://localhost:8501
```

## What it needs

| For | Put this here | Notes |
|---|---|---|
| Classify / Detect change | `results/<run>/best_model.pt` | Saved by `simple_cnn.py` and `experiments/transfer_learning.py`. Git-ignored, so copy it from whoever trained it. `runs/<run>/best.pt` from `train.py` also works. |
| EuroSAT samples + simulated change demo | `data/EuroSAT/2750/` (or torchvision's `data/eurosat/2750/`) | Only the shared **test split** tiles (`results/simple_cnn/split.json`) are shown, so the demo never uses a training image. |
| Experiments tab | `results/<run>/test_metrics.json` (+ `curves.png`, `confusion_matrix.png`) | New runs show up after **Rescan for models**. |

The model is picked from the weight names (SimpleCNN, ResNet-18/50, EfficientNet-B0), so new
`results/` folders need no code changes. Class names and normalisation are copied from
`simple_cnn.py`; if those change there, update `app/terra_models.py` too.

## Tabs

1. **Classify a tile**: pick EuroSAT test tiles or upload your own; shows the prediction,
   class probabilities, and whether it matches the true (grouped) label.
2. **Detect change**: before/after scenes are cut into 64×64 tiles and classified. Shows
   class-map overlays, a change map (forest loss / new built-up / other), area in km² at
   10 m/pixel, and the from→to transition table. With no real scenes yet, the **simulated
   demo** stitches EuroSAT test tiles into a fake region with a known forest-loss and
   town-growth pattern, and scores the detection against that ground truth.
3. **Experiments**: all runs side by side (accuracy, macro-F1, per-class F1) with their
   training curves and confusion matrices.
