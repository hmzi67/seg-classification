# ganglion

Two-stage pipeline built from the two Kaggle notebooks:

1. **Segmentation**: Mask2Former (COCO Swin-S) whose pixel-level module is replaced by a hybrid encoder. The encoder combines a 6-stage Swin (stages 5-6 are new) with ResNet-50, merged by gated ScaleFusion. A stage-6 auxiliary head gives the new stages a training signal. Instances: `ganglion_cell`.
2. **Classification**: loads the best segmentation checkpoint and adds a head that pools three features: FPN mask features, Swin stage 5 and Swin stage 6. It predicts **diseased vs non-diseased**. The whole network is fine-tuned with per-group learning rates, and the Mask2Former loss is kept as a small auxiliary term.

Disease label per image comes from its YOLO class set. Diseased: `{3}`, `{1}` or `{0,3}`. Non-diseased: `{2}` or `{4}`. Any other combination is skipped.

## Layout

```
src/ganglion/
  config.py          hyper-parameters (SEG_CONFIG, CLS_CONFIG), class mappings
  data.py            stratified split, YOLO-polygon -> COCO, datasets, loaders
  models.py          hybrid Mask2Former + classifier (same param names as the notebook checkpoints)
  segmentation.py    stage 1: train, val metrics (IoU/Dice/P/R/F1), held-out test
  classification.py  stage 2: train, val acc/F1, test report + AUC + plots
  cli.py             `ganglion` command
tests/test_pipeline.py
```

## Setup

```bash
uv sync
```

On Kaggle or any CUDA box: `pip install uv && uv sync`. Alternatively, `uv pip install --system -e .` installs into the existing Kaggle env.

## Run

Input: one folder of images (`.jpg/.jpeg/.png`) and one folder of YOLO-polygon `.txt` labels with matching file names.

Whole pipeline:

```bash
uv run ganglion all --images /path/images --labels /path/labels --out runs
```

Or stage by stage:

```bash
uv run ganglion split --images /path/images --labels /path/labels --out runs/splits
uv run ganglion train-seg --splits runs/splits --out runs/seg
uv run ganglion train-cls --splits runs/splits --seg-ckpt runs/seg/best_m2f_swin_extended_f1.pth --out runs/cls
```

`--epochs`, `--batch-size` and `--num-workers` override the defaults. Defaults are 100 epochs and batch size 2, as in the notebooks. Every other hyper-parameter is in `config.py`.

Outputs:
- `runs/seg/` holds `best_m2f_swin_extended_f1.pth`, `final_m2f_swin_extended.pth`, `training_history.json` and `test_metrics.json`.
- `runs/cls/` holds `best_hybrid_classifier.pth`, `training_history.json`, `test_metrics.json`, the confusion matrix and the training curves.

Checkpoints from the Kaggle notebooks load directly: point `--seg-ckpt` at the old `best_m2f_swin_extended_f1.pth`.

## Train on Modal

`modal_train.py` builds the container from `uv.lock` and runs on an L40S GPU by default (change it with `--gpu`). Data and outputs live on the Modal Volume `ganglion`. Select the workspace with `MODAL_PROFILE=horaain`.

Upload the data once:

```bash
MODAL_PROFILE=horaain modal volume put ganglion /path/images /raw/images
```

```bash
MODAL_PROFILE=horaain modal volume put ganglion /path/labels /raw/labels
```

Run the whole pipeline. `--detach` keeps it running after your terminal closes:

```bash
MODAL_PROFILE=horaain modal run --detach modal_train.py
```

Fetch the results:

```bash
MODAL_PROFILE=horaain modal volume get ganglion /runs ./runs
```

To run a single stage, pass it with `--cmd`, e.g. `--cmd "train-cls --splits /vol/runs/splits --seg-ckpt /vol/runs/seg/best_m2f_swin_extended_f1.pth --out /vol/runs/cls"`.

## Notes

- Images must be square multiples of 512 px. With 512 tiles, stages 5-6 run at 8x8 and 4x4 with 4x4 windows, and other sizes crash.
- Intel Macs are capped at torch 2.2.2, the last release with macOS x86_64 wheels, so `transformers` is held below 5 on every platform. Use the Mac for smoke tests only; training needs a GPU.
- Tests: `uv run pytest`. The first run downloads the HF config.

Reference results from the notebooks (Kaggle T4, 924 images):

| Stage | Metric | Value |
|---|---|---|
| Segmentation test | IoU | 0.867 |
| Segmentation test | Dice | 0.927 |
| Segmentation test | F1 | 0.895 |
| Classification test | Accuracy | 0.96 |
| Classification test | AUC | 0.974 |
