"""Load the analytic dataset and slice it into model inputs."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config as C


@dataclass
class Dataset:
    X: pd.DataFrame          # features only
    y: np.ndarray            # target (CARE_GAP_Y2 by default)
    groups: np.ndarray       # household id for grouped CV
    weights: np.ndarray      # survey weight
    meta: pd.DataFrame       # DUPERSID, DUID, PANEL, LONGWT (+ subgroup columns for fairness)

    def __len__(self):
        return len(self.y)


def load_analytic() -> pd.DataFrame:
    """Analytic dataset + engineered features (config.DERIVED)."""
    df = pd.read_parquet(C.DATA_PATH)
    child = df.AGEY1X < 18
    df["AGE_CHILD"] = child.astype(float)
    df["AGE_65PLUS"] = (df.AGEY1X >= 65).astype(float)
    # Blood pressure is asked of adults only; a child with no answer has no diagnosis on record.
    df.loc[child, "HIBPDXY1"] = df.loc[child, "HIBPDXY1"].fillna(0)
    return df


def get_dataset(features=None, panel=None, df=None, target=C.TARGET) -> Dataset:
    """features: list of columns (default MAIN_FEATURES); panel: 24, 25 or None for pooled;
    target: CARE_GAP_Y2 (care-gap risk) or config.NEED_TARGET (needs care)."""
    df = load_analytic() if df is None else df
    if panel is not None:
        df = df[df.PANEL == panel]
    df = df.reset_index(drop=True)
    features = list(features or C.MAIN_FEATURES)
    leaked = set(features) & set(C.LEAKAGE_COLS + [C.TARGET])
    if leaked:
        raise ValueError(f"outcome columns used as features: {leaked}")
    meta_cols = [C.ID, C.GROUP, "PANEL", C.WEIGHT, "AGEY1X", "SEX", "RACETHX", "POVCATY1", "INSCOVY1"]
    return Dataset(
        X=df[features].copy(),
        y=df[target].to_numpy(int),
        groups=df[C.GROUP].to_numpy(),
        weights=df[C.WEIGHT].to_numpy(float),
        meta=df[meta_cols].copy(),
    )
