# Object Detection Baseline (Milestone 01)

**Research Project:** *Meta-Learning for Adaptive Object Detection in Low-Quality Environments*

This guide documents the Milestone 01 reproducible Faster R-CNN object detection baseline built on top of DegradeLab's existing experimental infrastructure.

---

## 1. Setup & Installation

The core `degradelab` package remains independent of PyTorch. To enable the object detection baseline (`degradelab.detection`), install the `[detection]` extra (`torch`, `torchvision`, and `pycocotools`):

```powershell
# Windows PowerShell (CPU PyTorch + Torchvision + pycocotools)
.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,viz]"
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install pycocotools
```

Or on a GPU / standard PyTorch environment:

```bash
python -m pip install -e ".[detection,dev]"
```

Verify installation:

```bash
python -c "import torch, torchvision, pycocotools; from degradelab.detection import CocoDetectionDataset, build_faster_rcnn_detector; print('OK:', torch.__version__, torchvision.__version__)"
```

---

## 2. Running the Baseline

### A. Fast Synthetic CPU Smoke Test

Generates a small synthetic COCO-format fixture (`square` and `circle` objects) and executes 1 epoch of Faster R-CNN training, COCO evaluation (`AP`, `AP50`, `AP75`), checkpoint saving, and artifact logging:

```bash
# With COCO pretrained weights (downloads Torchvision weights on first run)
python experiments/detection_baseline.py --synthetic-smoke --output-dir experiments/runs/milestone01_smoke --overwrite

# Offline mode without downloading pretrained weights
python experiments/detection_baseline.py --synthetic-smoke --no-pretrained --output-dir experiments/runs/milestone01_smoke_offline --overwrite
```

### B. Full Baseline Experiment (COCO-Format Dataset)

Prepare a COCO-format directory (`train2017/`, `val2017/`, `annotations/instances_train2017.json`, `annotations/instances_val2017.json`) and edit [configs/detection_baseline_coco.yaml](../configs/detection_baseline_coco.yaml), then run:

```bash
python experiments/detection_baseline.py --config configs/detection_baseline_coco.yaml
```

Override device, seed, or output directory from the CLI:

```bash
python experiments/detection_baseline.py --config configs/detection_baseline_coco.yaml --device cuda --seed 42 --output-dir experiments/runs/coco_seed42
```

Evaluate a saved checkpoint only:

```bash
python experiments/detection_baseline.py --config configs/detection_baseline_coco.yaml --eval-only --checkpoint experiments/runs/coco_seed42/checkpoints/best.pt
```

### C. Photometric Degradation Readiness

To evaluate or train with DegradeLab's **coordinate-preserving photometric** corruptions (e.g. `low_light`, `gaussian_noise`, `motion_blur`, `fog`, `jpeg_compression`), configure the `degradation` block as shown in [configs/detection_photometric_eval.yaml](../configs/detection_photometric_eval.yaml):

```bash
python experiments/detection_baseline.py --config configs/detection_photometric_eval.yaml --eval-only --checkpoint experiments/runs/coco_seed42/checkpoints/best.pt
```

> **Geometric Corruption Safety Guard:** Spatial/geometric corruptions (`affine_transform`, `perspective_transform`, `elastic_transform`, `random_occlusion`), `zoom_blur`, and dimension-changing `resolution_downscale(preserve_dimensions=False)` are blocked by `validate_photometric_pipeline()` when `allow_geometric_degradations: false` until bounding-box warping transforms are explicitly implemented and validated.

---

## 3. Run Artifacts & Logging Layout

Each execution writes the following reproducible artifacts under `output_dir`:

```text
<output_dir>/
├── resolved_config.yaml        # Exact validated DetectionExperimentConfig
├── train_log.jsonl             # Per-epoch training losses, LR, duration, and COCO val metrics
├── baseline_summary.json       # Final run summary (explicitly marked is_research_finding: false)
└── checkpoints/
    ├── best.pt                 # Best checkpoint by configured save_best_metric (AP / AP50 / AP75)
    └── last.pt                 # Most recent epoch checkpoint (with optimizer/scheduler state)
```

---

## 4. Architecture Overview (`degradelab.detection`)

- `config.py`: Strict Pydantic v2 schemas (`DetectionExperimentConfig`, `DatasetConfig`, `ModelConfig`, etc.) and YAML/JSON serialization.
- `seed.py`: Deterministic seeding (`set_global_seed`, `seed_worker`, `make_torch_generator`).
- `transforms.py`: Bounding-box sanitization (`[x1, y1, x2, y2]` clipping/filtering), `RandomHorizontalFlipDetection`, `ResizeDetection`, `ToTensorFloat32`, and `PhotometricDegradationTransform`.
- `dataset.py`: `CocoDetectionDataset`, `CategoryMapping`, `detection_collate_fn`, and `create_synthetic_coco_dataset`.
- `models.py`: Modular `BaseDetectorAdapter`, `FasterRCNNDetector`, and `build_faster_rcnn_detector` (`fasterrcnn_resnet50_fpn_v2` / `fasterrcnn_resnet50_fpn` with COCO pretrained weights).
- `metrics.py`: Official `pycocotools` evaluation (`AP`, `AP50`, `AP75`, scale breakdown, AR, and per-class AP).
- `engine.py`: Training/validation loops, atomic checkpoint save/load, JSONL logging, and `run_detection_baseline`.

---

## 5. Remaining Limitations & Open Research Decisions

1. **No meta-learning or adaptation yet:** Milestone 01 establishes a standard supervised fine-tuning / evaluation baseline (`FasterRCNNDetector` wrapped behind `BaseDetectorAdapter`); episodic sampling, MAML/Reptile inner-outer loops, or test-time adaptation modules are deferred to later milestones.
2. **Geometric corruptions disabled:** `affine_transform`, `perspective_transform`, `elastic_transform`, `zoom_blur`, and non-preserving `resolution_downscale` are intentionally blocked until analytical/mask-based bounding-box transformation rules are implemented and tested.
3. **Baseline scope:** Numbers produced by `detection_baseline.py` (especially on the synthetic geometric fixture or short runs) verify pipeline correctness and establish reference baselines; they do **not** constitute research findings on low-quality domain adaptation.
4. **COCO dataset provisioning:** Full COCO 2017 (`train2017`/`val2017`) or target low-quality benchmarks (e.g., ExDark, RTTS, Dawn) must be staged locally; only a small synthetic COCO fixture is bundled/generated for tests.
5. **Single-GPU / CPU execution:** DistributedDataParallel (`DDP`) multi-GPU training is not yet wired; current engine targets single-GPU (`cuda` with optional AMP) and CPU smoke runs.
6. **Head adaptation vs. 91-class COCO evaluation:** Evaluating a COCO-pretrained model directly on 80/91 COCO classes requires `preserve_coco_head_if_compatible: true` (matching COCO's sparse 1..90 category IDs) vs. replacing `FastRCNNPredictor` for custom class sets (`1..K`).
