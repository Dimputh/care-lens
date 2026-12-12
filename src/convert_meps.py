"""Convert the raw MEPS Excel downloads to parquet (datasets/meps/extracted/*.xlsx -> data/interim/*.parquet).

    python src/convert_meps.py            # convert only files whose parquet is missing (fast no-op otherwise)
    python src/convert_meps.py --force    # re-convert everything
    python src/convert_meps.py --out DIR  # write somewhere else (used to verify against data/interim)

build_dataset.py needs h225, h234 (longitudinal) and h213a, h220a (year-1 Prescribed Medicines);
eda.py also reads the Rx files. Unzip the AHRQ downloads into datasets/meps/extracted/ first
(see datasets/DATASETS.md). Reading uses the calamine engine (python-calamine), falling back to openpyxl.
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "datasets" / "meps" / "extracted"
REQUIRED = ["h225", "h234", "h213a", "h220a"]
OPTIONAL = ["h224", "h233", "h229a"]   # full-year files, not used by the model


def find_xlsx(name: str) -> Path | None:
    for p in RAW.glob("*.xlsx"):
        if p.stem.lower() == name:
            return p
    return None


def read_xlsx(path: Path) -> pd.DataFrame:
    try:
        return pd.read_excel(path, engine="calamine")
    except ImportError:
        return pd.read_excel(path, engine="openpyxl")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "data" / "interim"))
    ap.add_argument("--only", nargs="*", help="file stems to convert (default: required + optional found)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    missing_required = []
    for name in a.only or REQUIRED + OPTIONAL:
        target = out / f"{name}.parquet"
        if target.exists() and not a.force:
            print(f"ok    {name}: {target.relative_to(ROOT) if target.is_relative_to(ROOT) else target} exists")
            continue
        src = find_xlsx(name)
        if src is None:
            print(f"MISS  {name}: no {name}.xlsx in {RAW}")
            if name in REQUIRED:
                missing_required.append(name)
            continue
        t0 = time.time()
        df = read_xlsx(src)
        df.to_parquet(target, index=False)
        print(f"conv  {name}: {src.name} -> {target.name} {df.shape} in {time.time() - t0:.0f}s")
    if missing_required:
        print(f"required MEPS files missing: {missing_required}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
