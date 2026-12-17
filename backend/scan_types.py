"""Registry of scan types (imaging modality + organ + label set) the system can serve.

Every scan type gets its own dataset folder, its own checkpoint and its own evaluation report: models
are never shared across scan types, because their class sets differ and differences between datasets
would otherwise become shortcuts. Training, evaluation and the API all look up class order here, so a
checkpoint can only be served for the scan type (and class order) it was trained on.

Folder names in ``class_names`` are what the dataset directories must contain
(``<data_dir>/{train,val,test}/<class name>/``); their order defines the label indices.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import config

# How the dashboard colours a class: normal tissue, a cystic finding, a solid / other lesion.
KINDS = ("normal", "cyst", "solid")


@dataclass(frozen=True)
class ScanType:
    key: str
    title: str
    modality: str               # "CT", "Ultrasound", ...
    organ: str
    class_names: tuple[str, ...]      # dataset folder names, in label order
    display_names: tuple[str, ...]    # shown in the API and the dashboard
    short_names: tuple[str, ...]      # compact labels for charts
    kinds: tuple[str, ...]            # one of KINDS per class
    data_dir: Path
    checkpoint_path: Path
    eval_report_path: Path
    source: str                       # where the data comes from (shown in the UI)
    note: str = ""                    # caveat shown with the model

    def __post_init__(self) -> None:
        n = len(self.class_names)
        if not (len(self.display_names) == len(self.short_names) == len(self.kinds) == n) or n < 2:
            raise ValueError(f"scan type {self.key}: class lists must have equal length >= 2")
        if any(k not in KINDS for k in self.kinds):
            raise ValueError(f"scan type {self.key}: unknown class kind in {self.kinds}")

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def outputs_dir(self) -> Path:
        """Training outputs. The kidney CT model keeps the original location for continuity."""
        return config.OUTPUTS_DIR / "training" if self.key == DEFAULT_SCAN_TYPE else config.OUTPUTS_DIR / self.key / "training"

    def public(self) -> dict:
        return {
            "key": self.key, "title": self.title, "modality": self.modality, "organ": self.organ,
            "classes": list(self.display_names), "short_names": list(self.short_names), "kinds": list(self.kinds),
            "source": self.source, "note": self.note or None,
        }


DEFAULT_SCAN_TYPE = "kidney_ct"
_DATA = config.PROJECT_ROOT / "datasets"


def _paths(key: str) -> dict:
    return {
        "data_dir": config._env_path(f"QML_{key.upper()}_DATA_DIR", _DATA / key),
        "checkpoint_path": config.WEIGHTS_DIR / f"{key}.pth",
        "eval_report_path": config.OUTPUTS_DIR / key / "training" / "test_evaluation" / "metrics.json",
    }


SCAN_TYPES: dict[str, ScanType] = {
    s.key: s
    for s in (
        ScanType(
            key="kidney_ct", title="Kidney CT", modality="CT", organ="Kidney",
            class_names=config.CLASS_NAMES, display_names=config.CLASS_DISPLAY_NAMES,
            short_names=("Normal", "Cyst", "Tumour"), kinds=("normal", "cyst", "solid"),
            data_dir=config.DATASET_DIR, checkpoint_path=config.DEFAULT_CHECKPOINT,
            eval_report_path=config.OUTPUTS_DIR / "training" / "test_evaluation" / "metrics.json",
            source="CT KIDNEY DATASET (Islam et al., 2022), normal / cyst / tumour slices",
        ),
        ScanType(
            key="ovary_us_otu", title="Ovarian tumour ultrasound", modality="Ultrasound", organ="Ovary",
            # OTU_2d category order (MMOTU, Zhao et al., 2022); index i = label i in the *_cls.txt files.
            class_names=("ChocolateCyst", "SerousCystadenoma", "Teratoma", "ThecaCellTumor",
                         "SimpleCyst", "NormalOvary", "MucinousCystadenoma", "HighGradeSerous"),
            display_names=("Chocolate cyst (endometrioma)", "Serous cystadenoma", "Mature teratoma (dermoid cyst)",
                           "Theca cell tumour", "Simple cyst", "Normal ovary", "Mucinous cystadenoma",
                           "High-grade serous cystadenocarcinoma"),
            short_names=("Chocolate", "Serous", "Teratoma", "Theca", "Simple", "Normal", "Mucinous", "HGSC"),
            kinds=("cyst", "cyst", "cyst", "solid", "cyst", "normal", "cyst", "solid"),
            source="MMOTU OTU_2d ovarian tumour ultrasound (Zhao et al., 2022), 8 categories",
            note="One hospital; several categories have few images.",
            **_paths("ovary_us_otu"),
        ),
        ScanType(
            key="ovary_us_pcos", title="Ovary ultrasound (PCOS)", modality="Ultrasound", organ="Ovary",
            class_names=("Normal", "PCOS"), display_names=("Normal ovary", "Polycystic ovary (PCOS)"),
            short_names=("Normal", "PCOS"), kinds=("normal", "cyst"),
            source="Kaggle 'PCOS detection using ultrasound images' (infected / notinfected)",
            note=("Shortcut warning: in this Kaggle set image size alone separates the classes (no size occurs in "
                  "both), so its perfect test score reflects image source, not PCOS. Demonstration only."),
            **_paths("ovary_us_pcos"),
        ),
    )
}


class UnknownScanTypeError(KeyError):
    pass


def get_scan_type(key: str | None) -> ScanType:
    key = key or DEFAULT_SCAN_TYPE
    try:
        return SCAN_TYPES[key]
    except KeyError:
        raise UnknownScanTypeError(f"Unknown scan type '{key}'. Known: {', '.join(SCAN_TYPES)}") from None
