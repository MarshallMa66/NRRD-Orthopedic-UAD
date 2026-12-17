# NRRD: Normality-Regularized Reverse Distillation for Orthopedic Radiographs

Official implementation of **Unsupervised Anomaly Detection in Orthopedic Radiographs via Normality-Regularized Reverse Distillation** (Liang Ma, Boyang Liu, Shaoyu Zhi, Jiacheng Wei, Guang Yang, Haipeng Zhang, Lei Liu, Xiaofeng Wang).

<p align="center">
  <img src="assets/NRRD_framework.png" width="95%">
</p>

NRRD is a normal-only unsupervised anomaly detection framework for orthopedic radiographs combining:
- **Soft-NRRS** ($\gamma = 0.45$): intensity/contrast calibration toward normal-training-split reference statistics.
- **SNB** ($\beta = 0.01$): stochastic normality bottleneck regularized toward a standard Gaussian prior.
- **PGLD**:
  - Hyperparameters: $\lambda_d = 0.50$, $K = 16$, $m = 0.99$.
  - Sampling range: $$\rho \sim \mathcal{U}(1.5, 2.5)$$
  - Training-only prototype-guided latent deviation against clean Teacher targets (inference uses $z = \mu$).

## Project Layout

```text
.
├── run.py                                  # CLI: prepare, check, nrrs_calibrate, train, test
├── model.py / resnet.py / de_resnet.py     # Teacher, Student (SNB + PGLD), and CosineLoss (fun.py)
├── configs/                                # grazpedwri_ra.json, mura_wrist_uad.json, mura_all_uad.json
├── splits/orthopedic/                      # Fixed patient/study-disjoint split manifests
├── orthopedic/                             # Manifest builder, transforms, datasets, metrics, runner
├── evaluation/                             # GRAZ localization evaluation & dataset audit tools
├── Abnormal score histogram/               # Score distribution plotting script & tests
├── Anomaly Localization Heatmaps/          # Qualitative heatmap & PNG panel export scripts & tests
├── tests/                                  # Unit tests and real-data smoke test
└── run_all_experiments.sh                  # Parameterized calibration + training script
```

## Setup & Datasets

1. Install PyTorch for your CUDA version, then install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   For offline environments, place `wide_resnet50_2-95faca4d.pth` in `$TORCH_HOME/hub/checkpoints/`.

2. Download **GRAZPEDWRI-DX** (<https://figshare.com/articles/dataset/GRAZPEDWRI-DX/14825193>) and **MURA v1.1** (<https://aimi.stanford.edu/datasets/mura-msk-xrays>):
   - `<GRAZ_ROOT>` contains `dataset.csv`, `images_part1/`–`images_part4/`, and `folder_structure/pascalvoc/*.xml`.
   - `<MURA_ROOT>` contains `train/`, `valid/`, and the four official MURA CSV files.

3. Validate local paths against the included manifests (optional):
   ```bash
   python run.py --phase check --config configs/grazpedwri_ra.json --data_root <GRAZ_ROOT>
   ```

## Quick Start

Training accesses only normal training images and saves final weights to `checkpoint_epoch.pth` (`last_epoch` protocol), then evaluates once post-training. Example on `grazpedwri_ra` (swap config and `--data_root` for `mura_wrist_uad` or `mura_all_uad`):

```bash
# 1. Calibrate Soft-NRRS reference statistics
python run.py --phase nrrs_calibrate --config configs/grazpedwri_ra.json \
  --data_root <GRAZ_ROOT> --nrrs_stats results/grazpedwri_ra/nrrs_stats.pt \
  --output_dir results/grazpedwri_ra/nrrs_calibration

# 2. Train NRRD
python run.py --phase train --config configs/grazpedwri_ra.json \
  --data_root <GRAZ_ROOT> --nrrs_stats results/grazpedwri_ra/nrrs_stats.pt \
  --output_dir results/grazpedwri_ra/seed_42

# 3. Standalone evaluation
python run.py --eval_only --config configs/grazpedwri_ra.json \
  --data_root <GRAZ_ROOT> --checkpoint results/grazpedwri_ra/seed_42/checkpoint_epoch.pth \
  --nrrs_stats results/grazpedwri_ra/nrrs_stats.pt --output_dir results/grazpedwri_ra/seed_42_eval
```

Or run calibration + training across all three settings via:
```bash
bash run_all_experiments.sh all <GRAZ_ROOT> <MURA_ROOT>
```

## PGLD Ablations

Pass `--pgld_mode` (`prototype` default, `mmrp`, `clar`, or `none`) to `run.py --phase train`:
```bash
python run.py --phase train --config configs/grazpedwri_ra.json \
  --data_root <GRAZ_ROOT> --nrrs_stats results/grazpedwri_ra/nrrs_stats.pt \
  --pgld_mode mmrp --output_dir results/grazpedwri_ra/seed_42_mmrp
```

## Localization, Audit & Visualization

- **GRAZ localization & projection-stratified evaluation** (`PG-Acc`, `Box-Pixel AP`):
  ```bash
  python evaluation/evaluate_graz_localization.py --data-root <GRAZ_ROOT> \
    --checkpoint results/grazpedwri_ra/seed_42/checkpoint_epoch.pth \
    --nrrs-stats results/grazpedwri_ra/nrrs_stats.pt --output-dir results/grazpedwri_ra/localization
  ```
- **GRAZ labeling & subgroup integrity audit**:
  ```bash
  python evaluation/audit_graz_dataset.py --data-root <GRAZ_ROOT> --output-dir results/grazpedwri_ra/dataset_audit
  ```
- **Anomaly score histogram** (use `study_scores.csv` for MURA):
  ```bash
  python "Abnormal score histogram/plot_abnormal_score_histogram.py" \
    --scores-csv results/grazpedwri_ra/seed_42/image_scores.csv --output-dir visualizations/graz_histogram
  ```
- **GRAZ localization heatmaps & standalone PNG panels**:
  ```bash
  python -B "Anomaly Localization Heatmaps/plot_graz_heatmaps.py" --data-root <GRAZ_ROOT> --run-dir results/grazpedwri_ra/seed_42 --split test
  python -B "Anomaly Localization Heatmaps/export_independent_figures.py" --run-dir <HEATMAP_OUTPUT_DIR>
  ```

## Tests & Notices

```bash
python -B -m unittest discover -s tests -p "test_*.py"
python -B -m unittest discover -s "Abnormal score histogram" -p "test_*.py"
python -B -m unittest discover -s "Anomaly Localization Heatmaps" -p "test_*.py"
```

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dataset citations and dependency notices.
