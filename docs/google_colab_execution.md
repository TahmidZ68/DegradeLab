# Google Colab GPU Execution Guide — DegradeLab Phase 2 (Track 2A & Track 2B)

**Research Program:** *Meta-Learning for Adaptive Object Detection in Low-Quality Environments*  
**Notebook:** [`notebooks/DegradeLab_Phase2_Experiments.ipynb`](../notebooks/DegradeLab_Phase2_Experiments.ipynb)  
**Protocol Reference:** [`docs/phase2_baseline_protocol.md`](phase2_baseline_protocol.md)

---

## 1. Initial Colab Setup & GPU Runtime Selection

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload [`notebooks/DegradeLab_Phase2_Experiments.ipynb`](../notebooks/DegradeLab_Phase2_Experiments.ipynb) or open it directly from GitHub (`File -> Open notebook -> GitHub`).
3. Select a GPU runtime **before executing any cells**:
   - `Runtime -> Change runtime type -> Hardware accelerator: GPU` (e.g., `T4`, `L4`, or `A100`).
4. Run **Section 1** of the notebook to inspect Python, PyTorch, Torchvision, CUDA version, GPU model, and VRAM, and to install only missing lightweight dependencies without blindly downgrading Colab's preinstalled CUDA PyTorch build.
5. Run the included **Faster R-CNN 91-slot inference check** before proceeding to dataset staging.

---

## 2. Google Drive Mounting & Persistent Storage Layout

The notebook mounts Google Drive at `/content/drive` and uses this persistent directory hierarchy under `MyDrive/DegradeLab/`:

```text
MyDrive/DegradeLab/
├── data/
│   └── ExDark/               # User-staged original ExDark dataset (read-only reference)
├── checkpoints/
│   ├── phase2a/              # Track 2A run backups & completion markers
│   └── phase2b/              # Track 2B periodic last.pt / best.pt / train_log.jsonl backups
├── experiments/
│   └── runs/                 # Mirrored experiment run folders
├── reports/                  # Consolidated JSON/Markdown reports + phase2_reports_bundle.zip
└── environment/              # Recorded environment_snapshot.json files per Colab session
```

> **Important:** `data/` and large `.pt` checkpoints are excluded from Git tracking and must never be committed or pushed to GitHub.

---

## 3. Dataset Staging & Phase 1 Benchmark Freeze Verification

1. Place your real ExDark dataset on Google Drive at:
   - `MyDrive/DegradeLab/data/ExDark/ExDark/` (`7,363` images across 12 class folders)
   - `MyDrive/DegradeLab/data/ExDark/ExDark_Annno/` (`7,363` `bbGt` `.txt` files + `imageclasslist.txt`)
   *(Note: standard `Images/` + `Groundtruth/` folder naming is also supported if `imageclasslist.txt` matches SHA-256 `57eb0a9a7f567f6edbff14d6bb7b65106c55edcde51c02515d4a43f83945a1ad`.)*
2. **Section 3** of the notebook:
   - Verifies all **20 SHA-256 checksums** in `experiments/runs/exdark_audit/benchmark_freeze_manifest.json` **without regenerating or modifying the Phase 1 freeze**.
   - Verifies `imageclasslist.txt` hash and exact file counts (`7,363` images and `7,363` `.txt` annotations).
   - Copies ExDark once from Drive to fast local Colab SSD (`/content/data/ExDark`) and links `/content/DegradeLab/data/ExDark`, skipping re-copy if already staged locally in the current runtime.

---

## 4. Track 2A Execution — COCO Zero-Shot Evaluation

Track 2A evaluates Torchvision's COCO-pretrained `fasterrcnn_resnet50_fpn_v2` (preserving the original `91`-slot classification head) across `4` protocols (`all_12`/`strict_10` × `clipped`/`raw`) plus per-lighting and Indoor/Outdoor breakdowns:

1. **256-Image GPU Validation Gate:**
   - Config: `configs/exdark_zeroshot_official_eval.yaml` with `--max-images 256`
   - Verifies `zeroshot_config.json`, `zeroshot_eval_report.json`, `zeroshot_eval_report.md`, `predictions.jsonl`, `gt_and_prediction_ids_match == True`, all 4 protocol entries, and JSON vs. Markdown AP agreement before launching full-split evaluation.
   - Marked `evaluation_scope: "smoke_subset"` (validation only, **not** reported as benchmark mAP).
2. **Full Official Test Evaluation (`2,563` images):**
   - Config: `configs/exdark_zeroshot_official_eval.yaml`
3. **Full Duplicate-Aware Custom Test Evaluation (`1,105` images):**
   - Config: `configs/exdark_zeroshot_duplicate_aware_eval.yaml`

Completed Track 2A runs write a `_COMPLETED.json` verification marker and copy reports cleanly to `MyDrive/DegradeLab/reports/` and `MyDrive/DegradeLab/experiments/runs/`.

---

## 5. Track 2B Execution — Supervised Faster R-CNN Fine-Tuning (`6` Runs)

Track 2B preserves the exact 12-epoch protocol (`lr=0.005`, `batch_size=4`, `StepLR(step_size=4, gamma=0.1)`, `save_best_metric: AP`):

| Run ID | Config | Split | Seed | Validation Split | Held-Out Test Split |
|---|---|---|---:|---|---|
| `p2b_official_s42` | `configs/exdark_baseline_official.yaml` | Official | 42 | `coco_splits/val.json` (`1,800`) | `coco_splits/test.json` (`2,563`) |
| `p2b_official_s43` | `configs/exdark_baseline_official.yaml` | Official | 43 | `coco_splits/val.json` (`1,800`) | `coco_splits/test.json` (`2,563`) |
| `p2b_official_s44` | `configs/exdark_baseline_official.yaml` | Official | 44 | `coco_splits/val.json` (`1,800`) | `coco_splits/test.json` (`2,563`) |
| `p2b_dup_aware_s42` | `configs/exdark_baseline_duplicate_aware.yaml` | Duplicate-Aware | 42 | `duplicate_aware_splits/val.json` (`1,105`) | `duplicate_aware_splits/test.json` (`1,105`) |
| `p2b_dup_aware_s43` | `configs/exdark_baseline_duplicate_aware.yaml` | Duplicate-Aware | 43 | `duplicate_aware_splits/val.json` (`1,105`) | `duplicate_aware_splits/test.json` (`1,105`) |
| `p2b_dup_aware_s44` | `configs/exdark_baseline_duplicate_aware.yaml` | Duplicate-Aware | 44 | `duplicate_aware_splits/val.json` (`1,105`) | `duplicate_aware_splits/test.json` (`1,105`) |

Each run:
- Saves `checkpoints/last.pt` and `checkpoints/best.pt` containing `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `epoch`, `best_metric_value`, `rng_state` (`python`, `numpy`, `torch`, `cuda`), and `experiment_config`.
- Uses validation `AP` strictly for checkpoint selection (`best.pt`), and runs held-out test evaluation **once** after all `12` epochs finish via:
  `python experiments/detection_baseline.py --config <cfg> --eval-only --checkpoint .../checkpoints/best.pt --eval-annotations <test_json> --output-dir <run_dir>/test_eval`

> **Strict Protocol Rule:** Do not silently reduce `batch_size` or change `lr`/`epochs` on smaller GPUs without documenting it as a separate experimental configuration.

---

## 6. Colab Disconnection Recovery & Resumption

If Colab disconnects mid-run:
1. Reconnect runtime (`GPU`), mount Google Drive (**Section 2**), re-sync local SSD dataset (**Section 3**), and re-run **Section 5**.
2. A background sync thread mirrors updated `last.pt`, `best.pt`, `resolved_config.yaml`, and `train_log.jsonl` to `MyDrive/DegradeLab/checkpoints/phase2b/<run_id>/` every `60` seconds during training.
3. On restart, `run_or_resume_track2b()`:
   - **Skips automatically** if `_COMPLETED.json` AND `test_eval/baseline_summary.json` already exist and verify cleanly on Drive.
   - **Resumes automatically** from Drive `checkpoints/last.pt` if training stopped early (`epoch < 11`), preserving `train_log.jsonl`, `best_metric_value`, optimizer/scheduler states, and RNG states.
   - Ignores partial outputs that lack `_COMPLETED.json`.

---

## 7. Downloading Experiment Reports

Section 6 of the notebook builds `MyDrive/DegradeLab/reports/phase2_reports_bundle.zip` containing all JSON/Markdown reports, configs, logs, and environment snapshots (excluding heavy `.pt` checkpoints). You can download it directly from Google Drive or via `google.colab.files.download(...)`.

---

## 8. Troubleshooting Common Colab Issues

- **`cuda_available == False`:** Ensure `Runtime -> Change runtime type -> GPU` is selected; free-tier Colab resets idle GPU sessions to CPU.
- **CUDA Out-of-Memory (OOM):** If a smaller GPU (e.g., `<15 GB` VRAM) OOMs during Faster R-CNN ResNet50-FPN v2 `batch_size=4` training:
  - First clear stale processes/cache (`torch.cuda.empty_cache()`, restart runtime).
  - Do **not** silently alter `configs/exdark_baseline_official.yaml`; create an explicit documented variant config (for example recording adjusted microbatching/image sizing) and log the deviation.
- **`torch` / `pycocotools` / `numpy` import mismatch:** Re-run Section 1 without `--force-reinstall` on `torch`; only install missing packages (`pycocotools`, `pydantic`, `opencv-python-headless`).
- **Pretrained weights download timeout:** Torchvision downloads `fasterrcnn_resnet50_fpn_v2_coco` (~`167 MB`) into `~/.cache/torch/hub/checkpoints/`; retry the cell if GitHub/PyTorch CDN throttles temporarily.
- **Colab `git pull` fails due to local edits:** Check `!git status`; ensure `data/` and `experiments/runs/` remain untracked and clean before pulling updates.
