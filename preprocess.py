import warnings, random
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from typing import List
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); torch.backends.cudnn.deterministic = True

def train_test_split_scale(df: pd.DataFrame, time_col: str):
    df[time_col] = df[time_col].astype(np.int64)
    df = df.sort_values(time_col).reset_index(drop=True)

    # Add time-gap feature (minutes since previous transaction)
    df["delta_minutes"] = df[time_col].diff().fillna(df[time_col]) / 60.0
    df["delta_minutes"] = df["delta_minutes"].clip(0, 1e5)

    # Feature columns: V1..V28 + Amount + delta_minutes
    pc_cols = [f"V{i}" for i in range(1, 29)]
    FEATURE_COLS = pc_cols + ["Amount", "delta_minutes"]

    # Time-aware split by quantiles
    q80 = df[time_col].quantile(0.80)
    q90 = df[time_col].quantile(0.90)

    df_train = df[df[time_col] < q80].copy()
    df_val   = df[(df[time_col] >= q80) & (df[time_col] < q90)].copy()
    df_test  = df[df[time_col] >= q90].copy()

    # Scale numeric features
    scaler = StandardScaler()
    df_train[FEATURE_COLS] = scaler.fit_transform(df_train[FEATURE_COLS])
    df_val[FEATURE_COLS]   = scaler.transform(df_val[FEATURE_COLS])
    df_test[FEATURE_COLS]  = scaler.transform(df_test[FEATURE_COLS])

    return df_train, df_val, df_test, FEATURE_COLS

# ---------------------------
# Sequence builder (single global series)
# ---------------------------
@dataclass
class SeqPack:
    X: np.ndarray
    mask: np.ndarray
    y: np.ndarray
    t: np.ndarray

def build_sequences_single(df: pd.DataFrame, time_col: str, feature_cols: List[str],
                           label_col: str, L: int) -> SeqPack:
    xs, masks, ys, ts = [], [], [], []
    feats  = df[feature_cols].values.astype(np.float32)  # (N, F)
    labels = df[label_col].values.astype(np.int64)
    times  = df[time_col].values

    n = len(df)
    if n == 0:
        return SeqPack(np.empty((0,L,len(feature_cols))), np.empty((0,L)), np.empty((0,)), np.empty((0,)))

    pad = np.zeros((L-1, feats.shape[1]), dtype=np.float32)
    padded_feats = np.vstack([pad, feats])

    for t in range(L-1, L-1+n):
        window = padded_feats[t-(L-1):t+1]                 # (L, F)
        valid_len = min(L, t+1) - (L-1)                    # grows from 1..L
        m = np.zeros(L, dtype=np.int64); m[L-valid_len:] = 1
        xs.append(window); masks.append(m)
        ys.append(labels[t-(L-1)]); ts.append(times[t-(L-1)])

    return SeqPack(np.stack(xs), np.stack(masks), np.asarray(ys), np.asarray(ts))

# ---------------------------
# Build Dataset
# ---------------------------
class FraudSeqDataset(Dataset):
    def __init__(self, X, mask, y):
        self.X = torch.from_numpy(X)               # (N, L, F)
        self.mask = torch.from_numpy(mask)         # (N, L)
        self.y = torch.from_numpy(y).float()       # (N,)
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx):
        return self.X[idx], self.mask[idx], self.y[idx]

def build_dataset(pack_tr, pack_va, pack_te, batch_size):
    ds_tr = FraudSeqDataset(pack_tr.X, pack_tr.mask, pack_tr.y)
    ds_va = FraudSeqDataset(pack_va.X, pack_va.mask, pack_va.y)
    ds_te = FraudSeqDataset(pack_te.X, pack_te.mask, pack_te.y)

    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True,  pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, pin_memory=True)
    dl_te = DataLoader(ds_te, batch_size=batch_size, shuffle=False, pin_memory=True)

    return dl_tr, dl_va, dl_te
