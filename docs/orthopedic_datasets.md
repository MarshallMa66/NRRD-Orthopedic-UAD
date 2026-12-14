# Orthopedic Dataset Protocol

## Evaluation Settings

- `grazpedwri_ra`: GRAZPEDWRI-DX pediatric wrist radiographs with a deterministic patient-level 80/20 split (`split_seed=42`). Training retains only normal radiographs (`label=0`); testing retains all eligible radiographs (`1,070` normal and `2,852` abnormal, `3,922` total) after excluding `537` images marked `diagnosis_uncertain=1`.
- `mura_wrist_uad`: `XR_WRIST` subset of MURA v1.1 following the official train/validation partition (`5,765` normal training images from `2,134` studies; `659` validation images from `237` studies).
- `mura_all_uad`: All seven MURA upper-extremity regions (`XR_ELBOW`, `XR_FINGER`, `XR_FOREARM`, `XR_HAND`, `XR_HUMERUS`, `XR_SHOULDER`, `XR_WRIST`) pooled into a single unified model (`21,935` normal training images from `8,280` studies; `3,197` validation images from `1,199` studies).

## Preprocessing

1. **Grayscale decoding**: GRAZPEDWRI-DX PNGs are decoded from 16-bit (`I;16`, divided by `65535.0`) or 8-bit (`255.0`) integer intensities into `[0, 1]`. MURA images are converted deterministically to 8-bit grayscale (`L`, divided by `255.0`).
2. **Soft-NRRS calibration** (when enabled, default `nrrs_gamma = 0.45`): using dataset-specific reference statistics $(\mu_N, \sigma_N)$ estimated solely from normal training images, each image is standardized via $(x - \mu_x)/(\sigma_x + \epsilon) \cdot \sigma_N + \mu_N$, blended with the original radiograph via $(1 - \gamma) x + \gamma x_N^{\mathrm{raw}}$, and clipped once to `[0, 1]`.
3. **Letterbox & normalization**: padded to a square with the image minimum intensity, bilinearly resized (`align_corners=False`) to `256 x 256`, replicated to 3 channels, and standardized with ImageNet mean/std.

## Checkpointing & Evaluation

- During `train`, only the normal training split is accessed; final Student decoder weights are saved to `checkpoint_epoch.pth` after the last epoch (`checkpoint_selection = "last_epoch"`).
- Evaluation computes `image_scores.csv` and `metrics.json` (plus `study_scores.csv` for MURA by arithmetic mean across views within each study).
- Manifest validation (`--phase check`) enforces zero patient/study/image overlap between splits, rejects abnormal training samples, verifies MURA study label consistency, and validates GRAZPEDWRI-DX bounding-box bounds.
