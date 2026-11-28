# Phase 2 Experimental Protocol: Conventional Object Detection Baselines on ExDark

**Research Program:** *Meta-Learning for Adaptive Object Detection in Low-Quality Environments*  
**Prerequisite Freeze:** Phase 1 ExDark Benchmark Freeze `v1.0.0` ([benchmark_freeze_manifest.md](../experiments/runs/exdark_audit/benchmark_freeze_manifest.md))

---

## 1. Purpose & Hypotheses

Before introducing any synthetic degradation benchmark (Phase 3) or meta-learning adaptation mechanism (Phase 4), Phase 2 establishes the true empirical behavior of a conventional two-stage detector (**Faster R-CNN ResNet50-FPN v2**) on real low-light imagery (**ExDark**).

Phase 2 answers five concrete empirical questions:
1. **Zero-shot failure severity:** How much accuracy does an off-the-shelf COCO-pretrained Faster R-CNN lose on real low-light scenes before domain fine-tuning?
2. **Taxonomy sensitivity:** How strongly do ambiguous ExDark↔COCO category definitions (`Cup` and `Table`) skew zero-shot COCO metrics compared with the strict 10-class mapped subset?
3. **Fine-tuning ceiling & sample efficiency:** What performance is achieved when training directly on native 12-class ExDark data, and which object categories or lighting regimes remain hard even after fine-tuning?
4. **Protocol leakage & clipping impact:** Do cross-split duplicates (`5` exact + `6` near-duplicate pairs) or edge clipping (`50 / 23,710` boxes) materially change measured test mAP?
5. **Compute & latency budget:** What are forward/backward step times and GPU memory footprints for Faster R-CNN on ExDark, constraining feasible inner-loop updates in Phase 4?

---

## 2. Frozen Dataset Protocols & Caveats

All Phase 2 runs consume the frozen Phase 1 COCO JSON exports (`min_box_area = 1.0`, raw `bbGt` files untouched):

| Split Regime | Label | Train | Val | Test | Leakage Status |
|---|---|---:|---:|---:|---|
| **Official (Primary)** | `official` (`coco_splits/`) | `3,000` (`2,999` with `>=1` box) | `1,800` | `2,563` | 0 path/ID overlap; contains 5 exact + 6 near-dup cross-split pairs |
| **Duplicate-Aware (Secondary)** | `custom_research_duplicate_aware_split_not_official` (`duplicate_aware_splits/`) | `5,153` | `1,105` | `1,105` | 0 path overlap AND 0 duplicate-group overlap across `7,323` groups |

Disclosed methodological caveats carried into all Phase 2 tables:
- **Empty training image (`Motorbike/2015_05894.jpg`):** Preserved in `coco_splits/train.json` (`3,000` images) and automatically filtered from training batches by `filter_empty_targets=True` inside `degradelab.detection.engine` (`2,999` effective train samples); `filter_empty_targets=False` is kept for all validation/test passes.
- **Unverified COCO pretraining overlap:** Because full MS COCO (`train2017`/`val2017`/`test2017`) is not staged locally (`coco_pretraining_overlap_report.json`), zero-shot COCO-pretrained metrics carry an explicit unverified-overlap disclosure.

---

## 3. Compute Constraints & Execution Topology

- **Verified local environment:** Windows 11, `12` logical CPU cores, `torch 2.15.0+cpu` (`cuda_available=False`, `0` GPUs).
- **Execution plan:**
  - **Local CPU:** Configuration validation, synthetic smoke tests, and small-subset inference checks (`--eval-only`).
  - **CUDA GPU (Colab / Kaggle / Lab Workstation):** Full Phase 2A inference sweeps (`1,800` / `2,563` images) and multi-seed Phase 2B 12-epoch fine-tuning (`AMP` enabled via `use_amp: true`). Every run must log resolved config, seed, PyTorch/CUDA version, and wall-clock time.

---

## 4. Phase 2 Experiment Matrix

### Track 2A — Zero-Shot COCO-Pretrained Evaluation (No Fine-Tuning)

Uses Torchvision `FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1` with the full `91`-slot COCO detection head retained, evaluated using `ExDarkDetectionDataset(..., label_space="coco")` and `filter_coco_predictions_to_mapped()` so predictions outside the mapped COCO categories do not count as false positives.

| Run ID | Split File | Mapping Scope | Purpose |
|---|---|---|---|
| `P2A-1` | `coco_splits/val.json` (`1,800`), `test.json` (`2,563`) | All `12` classes (`exclude_ambiguous=False`) | Primary zero-shot baseline on official ExDark |
| `P2A-2` | `coco_splits/val.json`, `test.json` | Strict `10` classes (`exclude_ambiguous=True`, drops `Cup`/`Table`) | Isolate semantic taxonomy broadening bias |
| `P2A-3` | `duplicate_aware_splits/val.json` (`1,105`), `test.json` (`1,105`) | Strict `10` & all `12` classes | Compare official vs. duplicate-free evaluation |
| `P2A-4` | `coco_splits/test.json` | Clipped vs. unclipped raw boxes (`50` OOB entries) | Sensitivity check confirming clipping effect on AP |

> **Engineering note:** `experiments/detection_baseline.py --eval-only` replaces the 91-class head whenever `val_dataset.num_classes != 91` (`13 != 91`). Zero-shot Phase 2A evaluation therefore requires a small dedicated ExDark COCO-head evaluation script (building on `ExDarkDetectionDataset` + `filter_coco_predictions_to_mapped` + stratified metric breakdown by `exdark_meta.lighting_name` and `exdark_meta.environment_name`).

### Track 2B — Supervised Faster R-CNN Fine-Tuning (Native 12 ExDark Classes)

Uses `experiments/detection_baseline.py` directly with COCO-pretrained weights, replacing the classifier head cleanly for `num_classes = 13` (background `0` + `12` ExDark categories).

| Run ID | Config | Split | Seeds | Epochs | Key Settings |
|---|---|---|---|---:|---|
| `P2B-Official` | [configs/exdark_baseline_official.yaml](../configs/exdark_baseline_official.yaml) | `coco_splits/{train,val}.json` (`3,000 / 1,800`) | `42`, `43`, `44` | `12` | SGD `lr=0.005`, `StepLR(step=4, gamma=0.1)`, warmup `250`, AMP |
| `P2B-DupAware` | [configs/exdark_baseline_duplicate_aware.yaml](../configs/exdark_baseline_duplicate_aware.yaml) | `duplicate_aware_splits/{train,val}.json` (`5,153 / 1,105`) | `42`, `43`, `44` | `12` | Matched schedule, warmup `400`, AMP |

Checkpoint selection is strictly governed by validation `AP` (`save_best_metric: AP`), and `test.json` is evaluated **once** per seed using `best.pt` after training completes.

---

## 5. Required Metrics & Disaggregated Breakdowns

Every Phase 2 run reports standard COCO metrics plus condition-aware slices enabled by ExDark's verified metadata:

1. **Overall COCO Metrics:** `AP@[.50:.95]`, `AP50`, `AP75`, `AP_small`, `AP_medium`, `AP_large`, `AR@1`, `AR@10`, `AR@100`.
2. **Per-Class AP (12 classes):** Explicitly highlighting small/reflective/ambiguous objects (`Bottle`, `Cup`, `Chair`, `Table`) vs. large objects (`Bus`, `Car`, `Motorbike`).
3. **Per-Lighting Breakdown (10 ExDark conditions):** Disaggregating predictions & ground truth by `imageclasslist.txt` lighting label (`Ambient`, `Strong`, `Single`, `Weak`, `Object`, `Twilight`, `Window`, `Low`, `Screen`, `Shadow`).
4. **Per-Environment Breakdown:** `Indoor` vs. `Outdoor`.
5. **Multi-Seed Variance (Track 2B):** Mean +/- std across seeds `{42, 43, 44}`.

---

## 6. Exit Criteria Before Phase 3 & Phase 4

Phase 2 is complete when:
- All `P2A-*` zero-shot baselines and `P2B-*` fine-tuned baselines (across `3` seeds) are logged with reproducible checkpoints, `resolved_config.yaml`, and per-lighting evaluation tables.
- Lighting conditions and object categories exhibiting the sharpest degradation relative to well-lit subsets (`Strong` / `Ambient`) are ranked to guide Phase 3 corruption severity sweeps (`low_light`, `sensor_noise`, `gaussian_noise`, `motion_blur`, `resolution_downscale`) and Phase 4 meta-learning task definitions.
