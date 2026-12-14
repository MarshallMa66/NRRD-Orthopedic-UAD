"""Orthopedic dataset support for NRRD."""

SCHEMA_VERSION = "orthopedic_manifest_v1"
PREPROCESSING_MODE = "ortho_letterbox_imagenet_v1"
ORTHOPEDIC_MODES = ("grazpedwri_ra", "mura_all_uad", "mura_wrist_uad")
MURA_BODY_PARTS = (
    "XR_ELBOW",
    "XR_FINGER",
    "XR_FOREARM",
    "XR_HAND",
    "XR_HUMERUS",
    "XR_SHOULDER",
    "XR_WRIST",
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def is_orthopedic_mode(name: str) -> bool:
    return str(name).strip().lower() in ORTHOPEDIC_MODES
