#!/usr/bin/env python3
"""
Update imports and model paths in AGNI_MAP/AGNI_PURVA and AGNI_MAP/AGNI_NETRA
so both subsystems are 100% self-contained and never cross-import each other.
"""

from pathlib import Path

AGNI_MAP = Path("/home/kundhan/Documents/data_FirePrediction/AGNI_MAP")

PKG_DIRS = [
    AGNI_MAP / "AGNI_PURVA",
    AGNI_MAP / "AGNI_PURVA/src",
    AGNI_MAP / "AGNI_PURVA/src/inference",
    AGNI_MAP / "AGNI_PURVA/src/risk_assessment",
    AGNI_MAP / "AGNI_NETRA",
    AGNI_MAP / "AGNI_NETRA/src",
    AGNI_MAP / "AGNI_NETRA/src/inference",
    AGNI_MAP / "backend",
    AGNI_MAP / "backend/routes",
    AGNI_MAP / "backend/services",
    AGNI_MAP / "backend/controllers",
    AGNI_MAP / "backend/middleware",
]
for d in PKG_DIRS:
    d.mkdir(parents=True, exist_ok=True)
    init = d / "__init__.py"
    if not init.exists():
        init.write_text('"""Package marker."""\n', encoding="utf-8")

PURVA_REPLACEMENTS = [
    ("from inference.schema import", "from AGNI_PURVA.src.inference.schema import"),
    ("/home/kundhan/Documents/data_FirePrediction/models/pipeline_A_anomaly_ds14", str(AGNI_MAP / "AGNI_PURVA/models/pipeline_A_anomaly")),
    ("/home/kundhan/Documents/data_FirePrediction/models/pipeline_B_chemical_fire_ds05", str(AGNI_MAP / "AGNI_PURVA/models/pipeline_B_chemical_fire")),
    ("/home/kundhan/Documents/data_FirePrediction/models/pipeline_C_electrical_fault_ds15", str(AGNI_MAP / "AGNI_PURVA/models/pipeline_C_electrical_fault")),
    ("/home/kundhan/Documents/data_FirePrediction/models/pipeline_D_preignition_research_ds01", str(AGNI_MAP / "AGNI_PURVA/models/pipeline_D_preignition")),
]

NETRA_REPLACEMENTS = [
    ("from camera.inference.", "from AGNI_NETRA.src.inference."),
    ("/home/kundhan/Documents/data_FirePrediction/camera/models/", str(AGNI_MAP / "AGNI_NETRA/models") + "/"),
    ("from inference.schema import PredictionOutput", "from shared.schemas.events import UnifiedSensorEvent as PredictionOutput"),
]


def apply_replacements(folder: Path, reps: list[tuple[str, str]]) -> int:
    changed = 0
    for py in folder.rglob("*.py"):
        txt = py.read_text(encoding="utf-8")
        orig = txt
        for old, new in reps:
            txt = txt.replace(old, new)
        if txt != orig:
            py.write_text(txt, encoding="utf-8")
            changed += 1
    return changed


def main():
    p_cnt = apply_replacements(AGNI_MAP / "AGNI_PURVA/src", PURVA_REPLACEMENTS)
    n_cnt = apply_replacements(AGNI_MAP / "AGNI_NETRA/src", NETRA_REPLACEMENTS)
    print(f"Updated {p_cnt} files in AGNI_PURVA/src and {n_cnt} files in AGNI_NETRA/src.")


if __name__ == "__main__":
    main()
