"""Fetch the UCI workbook and separate the target, features and split groups."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
DIGEST = "56c885f84457f6680f8438f02bfcdac9579323d8a94465ee5f26e32baa727602"
TARGET = "default payment next month"
STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAID = [f"PAY_AMT{i}" for i in range(1, 7)]
INPUTS = ["LIMIT_BAL", *STATUS, *BILLS, *PAID]


def load():
    path = ROOT / ".cache" / "credit.zip"
    if path.exists():
        blob = path.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            blob = response.read()
    if sha256(blob).hexdigest() != DIGEST:
        raise ValueError("Unexpected UCI archive. Verify its provenance before using it.")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(blob)
    with ZipFile(BytesIO(blob)) as archive:
        with archive.open("default of credit card clients.xls") as source:
            frame = pd.read_excel(source, engine="xlrd", header=1)
    if len(frame) != 30_000 or not frame.ID.is_unique or not frame[TARGET].isin([0, 1]).all():
        raise ValueError("Unexpected cohort or labels")
    return frame


def features(frame):
    x = frame[INPUTS].copy()
    if x.isna().any().any() or (x.LIMIT_BAL <= 0).any():
        raise ValueError("Missing feature or invalid limit")
    x["recent_utilization"] = x.BILL_AMT1 / x.LIMIT_BAL
    x["late_months"] = (x[STATUS] > 0).sum(axis=1)
    x["max_delay"] = x[STATUS].max(axis=1).clip(lower=0)
    x["balance_change"] = (x.BILL_AMT1 - x.BILL_AMT6) / x.LIMIT_BAL
    x["payment_to_limit"] = x[PAID].mean(axis=1) / x.LIMIT_BAL
    return x


def partition(x, y):
    """Return positional indices for training, probability calibration and testing."""
    groups = pd.util.hash_pandas_object(x[INPUTS], index=False).to_numpy()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = [valid for _, valid in splitter.split(x, y, groups)]
    return np.concatenate(folds[2:]), folds[1], folds[0]
