# ExDark Low-Light Benchmark Integration (Milestone 02A)

**Research Project:** *Meta-Learning for Adaptive Object Detection in Low-Quality Environments*

This document covers the non-destructive integration of the **Exclusively Dark (ExDark)** real-world low-light object detection benchmark into `degradelab.detection.exdark`.

---

## 1. Dataset Source & Citation

- **Official Repository:** https://github.com/cs-chan/Exclusively-Dark-Image-Dataset
- **Reported Dataset Scope:** `7,363` low-light images across `12` object classes and `10` illumination conditions (`Low`, `Ambient`, `Object`, `Single`, `Weak`, `Strong`, `Screen`, `Window`, `Shadow`, `Twilight`).

```bibtex
@article{Exdark,
  title     = {Getting to Know Low-light Images with The Exclusively Dark Dataset},
  author    = {Loh, Yuen Peng and Chan, Chee Seng},
  journal   = {Computer Vision and Image Understanding},
  volume    = {178},
  pages     = {30--42},
  year      = {2019},
  publisher = {Elsevier}
}
```

---

## 2. Dataset Acquisition Instructions

1. Obtain the official ExDark images and `Groundtruth` repository from `cs-chan/Exclusively-Dark-Image-Dataset` (following the dataset authors' download instructions in the repository README).
2. Stage the extracted dataset locally outside version control (for example under `data/ExDark/`):

```text
data/ExDark/
├── Images/                      # Or ExDark/<ClassName>/
│   ├── Bicycle/
│   ├── Boat/
│   ├── Bottle/
│   ├── Bus/
│   ├── Car/
│   ├── Cat/
│   ├── Chair/
│   ├── Cup/
│   ├── Dog/
│   ├── Motorbike/
│   ├── People/
│   └── Table/
└── Groundtruth/                 # Or ExDark_Annno/
    ├── imageclasslist.txt
    ├── Bicycle/
    │   └── 2015_00001.jpg.txt
    └── ...
```

Official image and annotation files are **never modified** in place.

---

## 3. Annotation & Index Format

### Ground-Truth Bounding Boxes (`Groundtruth/<ClassName>/<image_name>.txt`)

ExDark annotations follow Piotr's Computer Vision Matlab Toolbox (`% bbGt version=3`) format:

```text
% bbGt version=3
Car 514 284 283 123 0 0 0 0 0 0 0
```

- Columns `1..5`: `class_name left top width height` (pixel coordinates `[l, t, w, h]`).
- Columns `6..12`: `occlusion ignore angle x0 y0 x1 y1` (preserved in `ExDarkRawBox`).
- Our parser (`degradelab.detection.exdark.parser`) converts `[l, t, w, h]` into `[x1, y1, x2, y2]` clipped to image dimensions `[0, W] x [0, H]`, flags out-of-bounds or non-positive boxes in the audit report, and preserves all original `bbGt` attributes.

### Index Metadata (`imageclasslist.txt`)

Five space-separated columns:

1. `Name` (image filename or relative path)
2. `Class` (`1..12`)
3. `Light` (`1=Low, 2=Ambient, 3=Object, 4=Single, 5=Weak, 6=Strong, 7=Screen, 8=Window, 9=Shadow, 10=Twilight`)
4. `In/Out` (`1=Indoor, 2=Outdoor`)
5. `Train/Val/Test` (`1=Train, 2=Val, 3=Test`)

---

## 4. ExDark-to-COCO Category Mapping

ExDark defines `12` object classes, while Torchvision's COCO-pretrained Faster R-CNN uses `91`-slot COCO category IDs (`80` foreground classes). Mappings are explicit in `degradelab/detection/exdark/mapping.py` and never coerced silently:

| ExDark ID | ExDark Name | COCO ID | COCO Name | Match Type | Notes |
| :---: | :--- | :---: | :--- | :--- | :--- |
| 1 | `Bicycle` | 2 | `bicycle` | `exact` | Direct equivalence |
| 2 | `Boat` | 9 | `boat` | `exact` | Direct equivalence |
| 3 | `Bottle` | 44 | `bottle` | `exact` | Direct equivalence |
| 4 | `Bus` | 6 | `bus` | `exact` | Direct equivalence |
| 5 | `Car` | 3 | `car` | `exact` | Direct equivalence |
| 6 | `Cat` | 17 | `cat` | `exact` | Direct equivalence |
| 7 | `Chair` | 62 | `chair` | `exact` | Direct equivalence |
| 8 | `Cup` | 47 | `cup` | `semantic_broadening` | ExDark `Cup` may include mugs/glasses; COCO separates `wine glass` (`46`) and `bowl` (`51`) |
| 9 | `Dog` | 18 | `dog` | `exact` | Direct equivalence |
| 10 | `Motorbike` | 4 | `motorcycle` | `lexical_synonym` | PASCAL VOC/ExDark vs. COCO naming synonym |
| 11 | `People` | 1 | `person` | `lexical_synonym` | Plural ExDark label mapped to singular COCO `person` |
| 12 | `Table` | 67 | `dining table` | `semantic_broadening` | ExDark `Table` includes desks/coffee tables/worktables; COCO `dining table` is narrower |

Use `exclude_ambiguous=True` (or `--exclude-ambiguous`) to drop `Cup` and `Table` for strict subset studies, and use `filter_coco_predictions_to_mapped()` when evaluating 91-class COCO-pretrained models zero-shot so predictions on the 68 unmapped COCO classes do not distort evaluation.

---

## 5. Split Methodology

`degradelab.detection.exdark.splits.assign_exdark_splits()` supports two reproducible split regimes:

1. **`official` (default in `configs/exdark_benchmark.yaml`):** Uses column 5 (`Train/Val/Test`) from `imageclasslist.txt` (`3,000` train / `1,800` validation / `2,563` test in the published ExDark protocol).
2. **`stratified`:** Groups images by `(primary_class_name, lighting_name)`, sorts deterministically by `relative_path`, permutes each stratum with an isolated `PCG64` RNG seeded via `derive_seed(split_seed, "exdark_split", class_name, lighting_name)` (default `split_seed=42`), and partitions into `70% / 15% / 15%` (`train / val / test`).

`verify_zero_split_leakage()` verifies pairwise disjointness across `image_id`, `relative_path`, and resolved filesystem paths before exporting non-destructive COCO JSON splits (`train.json`, `val.json`, `test.json`, `split_manifest.json`) alongside `exdark_audit_report.{json,md}`, `exdark_anomaly_report.{json,md}`, and `category_mapping_report.{json,md}`. Raw `data/` is excluded from Git tracking in `.gitignore`.

### 5.1 Duplicate-Aware Custom Research Split & Empty-Image Handling

3. **`custom_research_duplicate_aware` (`degradelab.detection.exdark.duplicates.assign_duplicate_aware_splits`):** A separate **custom research split (NOT an official ExDark split)** that leaves the official split files intact while clustering connected components of exact SHA-256 duplicates (`18` pairs on full ExDark) and verified perceptual near-duplicates (`dHash <= 8`, `pHash <= 8`, `r >= 0.74`) via Union-Find so no duplicate group can straddle `train`/`val`/`test`. Both image paths and duplicate group IDs are checked via `verify_zero_split_leakage()` and `verify_zero_group_leakage()`, and outputs are written separately to `duplicate_aware_split_manifest.json` and `duplicate_aware_splits/`.
4. **Zero-box image policy (`Motorbike/2015_05894.jpg`):** `Motorbike/2015_05894.jpg` is an **official `train` image** whose `% bbGt version=3` annotation file has zero bounding boxes. It is never moved or deleted from official `train` (`train.json` preserves all `3,000` official images). Both `ExDarkDetectionDataset` and `CocoDetectionDataset` default to `filter_empty_targets=False` (retaining empty-target images with `[0, 4]` boxes for evaluation and unfiltered dataset inspection), whereas training loops (e.g., `degradelab.detection.engine`) pass `filter_empty_targets=True` so 0-box samples are dropped from supervised training batches (`2,999` effective boxes-present samples on official `train`) without mutating split manifests.

---

## 6. Execution Commands

From the repository root:

### Audit, Mapping Report, and COCO Split Export (Real ExDark Root)

```powershell
.\.venv\Scripts\python.exe experiments\exdark_audit.py --config configs\exdark_benchmark.yaml
```

Or specify a custom path directly:

```powershell
.\.venv\Scripts\python.exe experiments\exdark_audit.py --exdark-root data\ExDark --output-dir experiments\runs\exdark_audit --split-strategy stratified --seed 42 --label-space coco --overwrite
```

### Dataset Visualizations

```powershell
.\.venv\Scripts\python.exe experiments\exdark_visualize.py --config configs\exdark_benchmark.yaml
```

Generates under `<output_dir>/figures/`:
- `exdark_samples_with_boxes.png`
- `exdark_lighting_gallery.png`
- `exdark_class_distribution.png`
- `exdark_bbox_distributions.png`

### Synthetic ExDark Smoke Run (Without External Download)

```powershell
.\.venv\Scripts\python.exe experiments\exdark_audit.py --synthetic-smoke --output-dir experiments\runs\exdark_smoke --overwrite
.\.venv\Scripts\python.exe experiments\exdark_visualize.py --synthetic-smoke --output-dir experiments\runs\exdark_smoke --overwrite
```

### Evaluating or Training with Faster R-CNN on Exported ExDark COCO Splits

Once `exdark_audit.py` exports `coco_splits/{train,val,test}.json`, you can evaluate or fine-tune using Milestone 01's `experiments/detection_baseline.py` by pointing a `DetectionExperimentConfig` at `data/ExDark/Images` and the exported split JSONs (or using `ExDarkDetectionDataset` directly in Python).

---

## 7. Known Limitations

1. **External dataset staging required:** Official ExDark images and `Groundtruth` files are not redistributed in this repository; real dataset counts are only generated when run against a locally staged ExDark copy.
2. **Taxonomy mismatch on `Table` and `Cup`:** Zero-shot COCO-pretrained detectors trained on `dining table` (`67`) and `cup` (`47`) can exhibit systematic label-definition mismatch on non-dining tables or wine glasses in ExDark.
3. **Single-folder primary class vs. multi-object frames:** ExDark organizes files into 12 primary class folders, but individual `bbGt` `.txt` files frequently contain multiple object categories per image; `per_class_image_distribution` tracks folder-level primary classes while `per_class_object_distribution` counts all annotated object boxes.
4. **No meta-learning or full training executed here:** Milestone 02A delivers the benchmark integration, mapping, splitting, audit, and visualization foundation; baseline training/evaluation sweeps on ExDark are deferred to subsequent milestones.
5. **Unverified MS COCO pretraining corpus overlap:** `experiments/exdark_duplicate_audit.py` audits exact and perceptual overlap against any locally staged MS COCO images (`--coco-dir`), and explicitly reports `incomplete_coco_corpus_unavailable` when full COCO `train2017`/`val2017`/`test2017` corpora are not present locally rather than claiming zero overlap.
