# timeimm.py - Time-IMM dataset loader for MM-ISTS

import os
from typing import List, Optional, Tuple

import pandas as pd
import torch


_UNIT_SECONDS = {
    "seconds": 1.0,
    "minutes": 60.0,
    "hours": 3600.0,
    "days": 86400.0,
    "weeks": 604800.0,
}


def _resolve_time_unit_scale(time_unit: str, unit_scale: Optional[float]) -> float:
    if time_unit == "custom":
        if unit_scale is None:
            raise ValueError("time_unit='custom' requires unit_scale")
        return float(unit_scale)
    if time_unit not in _UNIT_SECONDS:
        raise ValueError(f"Unknown time_unit: {time_unit}")
    return _UNIT_SECONDS[time_unit]


def _zscore_normalize(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    def _norm_col(col: pd.Series) -> pd.Series:
        mean = col.mean()
        std = col.std()
        if std and std != 0:
            return (col - mean) / std
        return col - mean

    df[feature_cols] = df[feature_cols].apply(_norm_col, axis=0)
    return df


def _load_record_texts(
    text_path: str,
    base_ts: pd.Timestamp,
    sec_per_unit: float,
) -> List[Tuple[float, str]]:
    texts: List[Tuple[float, str]] = []
    if not os.path.isfile(text_path):
        return texts

    tdf = pd.read_csv(text_path, parse_dates=["date_time"])
    tdf = tdf.sort_values("date_time")
    text_cols = [c for c in tdf.columns if c not in ("date_time", "record_id")]
    if len(text_cols) != 1:
        raise ValueError(f"Expected 1 text column in {text_path}, got {text_cols}")

    text_col = text_cols[0]
    for _, row in tdf.iterrows():
        txt = row[text_col]
        if pd.isna(txt):
            continue
        t_rel = (row["date_time"] - base_ts).total_seconds() / sec_per_unit
        texts.append((t_rel, str(txt)))
    return texts


def load_timeimm_chunks(
    dataset_root: str,
    history: int,
    pred_window: int,
    stride: int,
    time_unit: str,
    unit_scale: Optional[float],
    device: torch.device,
) -> Tuple[List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[float, str]]]], int]:
    """Load Time-IMM entities and construct chunks following IMM-TSF."""
    proc_dir = os.path.join(dataset_root, "processed")
    if not os.path.isdir(proc_dir):
        raise FileNotFoundError(f"Time-IMM processed folder not found: {proc_dir}")

    sec_per_unit = _resolve_time_unit_scale(time_unit, unit_scale)
    rec_ids = sorted(
        d for d in os.listdir(proc_dir)
        if os.path.isdir(os.path.join(proc_dir, d))
    )

    raw_data = []
    for rec in rec_ids:
        ts_path = os.path.join(proc_dir, rec, "time_series.csv")
        if not os.path.isfile(ts_path):
            continue

        df = pd.read_csv(ts_path)
        df["_ts_raw"] = pd.to_datetime(df["date_time"])
        df = df.sort_values("_ts_raw")

        feat_cols = [
            c for c in df.columns
            if c not in ("date_time", "record_id", "_ts_raw")
        ]
        df = _zscore_normalize(df, feat_cols)

        secs = (df["_ts_raw"] - df["_ts_raw"].min()).dt.total_seconds()
        units = secs / sec_per_unit
        tt = torch.tensor(units.values, dtype=torch.float32, device=device)

        vals_np = df[feat_cols].values.astype("float32")
        mask_np = ~pd.isna(vals_np)
        vals = torch.nan_to_num(torch.tensor(vals_np, device=device))
        mask = torch.tensor(mask_np.astype("float32"), device=device)

        if mask.sum() == 0:
            raise ValueError(f"Mask for {rec} is all zeros")

        text_path = os.path.join(proc_dir, rec, "text.csv")
        texts = _load_record_texts(text_path, df["_ts_raw"].min(), sec_per_unit)
        raw_data.append((rec, tt, vals, mask, texts))

    total = history + pred_window
    chunks: List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor, List[Tuple[float, str]]]] = []
    for rec, tt, vals, mask, record_texts in raw_data:
        t_max = tt.max().item()
        st = tt.min().item()
        cnt = 0
        drop_count = 0

        while st + total <= t_max:
            idx = ((tt >= st) & (tt < st + total)).nonzero(as_tuple=False).squeeze(1)
            if idx.numel() >= 2:
                sub_tt = tt[idx] - st
                sub_vals = vals[idx]
                sub_mask = mask[idx]

                hist_mask = sub_mask[sub_tt < history]
                pred_mask = sub_mask[sub_tt >= history]
                if hist_mask.sum() == 0 or pred_mask.sum() == 0:
                    st += stride
                    continue

                if sub_mask.sum() == 0:
                    raise ValueError(f"Sub mask for {rec} is all zeros")

                hist_end = st + history
                selected = [
                    (t - st, payload)
                    for (t, payload) in record_texts
                    if st <= t < hist_end
                ]

                chunk_id = f"{rec}_chunk{cnt}"
                cnt += 1

                # IMM-TSF drops chunks without history-window text.
                if len(selected) == 0:
                    drop_count += 1
                    st += stride
                    continue

                chunks.append((chunk_id, sub_tt, sub_vals, sub_mask, selected))
            st += stride

        denom = cnt + drop_count
        drop_ratio = drop_count / denom if denom > 0 else 0.0
        print(f"Record {rec}: {cnt} chunks created, {drop_count} dropped ({drop_ratio:.2%})")

    if not chunks:
        raise RuntimeError("No chunks created; check history/pred_window/stride")

    input_dim = raw_data[0][2].size(-1) if raw_data else 0
    return chunks, input_dim
