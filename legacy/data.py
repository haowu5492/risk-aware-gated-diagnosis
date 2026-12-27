"""AI4I 数据读取、检查与特征构造；标签始终与模型输入分离。"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_COLUMNS = [
    "Type", "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
]
NUMERIC_COLUMNS = RAW_COLUMNS[1:]
TARGET = "Machine failure"
FAULT_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
REQUIRED_COLUMNS = ["UDI", "Product ID", *RAW_COLUMNS, TARGET, *FAULT_COLUMNS]
LIMITS = {"L": 11000.0, "M": 12000.0, "H": 13000.0}


def load_data(path):
    """保留原始记录；遇到无效输入时立即给出可定位的错误。"""
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"找不到数据文件：{path}")
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError) as exc:
        raise ValueError(f"无法读取 CSV：{exc}") from exc
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError("数据缺少字段：" + "、".join(missing))
    if frame.empty:
        raise ValueError("数据文件没有样本。")
    if frame[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("数据含有缺失值，请检查原始文件；程序不会静默填补。")
    if not frame["Type"].isin(LIMITS).all():
        raise ValueError("Type 只能是 L、M、H。")
    for column in ["UDI", *NUMERIC_COLUMNS, TARGET, *FAULT_COLUMNS]:
        try:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ValueError(f"字段 {column} 含有非法数值。") from exc
        if not np.isfinite(frame[column].to_numpy(dtype=float)).all():
            raise ValueError(f"字段 {column} 含有无穷或非法数值。")
    if ((frame["UDI"] < 1) | (frame["UDI"] % 1 != 0)).any():
        raise ValueError("UDI 必须是正整数。")
    if frame["UDI"].duplicated().any():
        raise ValueError("UDI 存在重复，无法唯一定位演示样本。")
    frame["UDI"] = frame["UDI"].astype(int)
    for column in NUMERIC_COLUMNS:
        invalid = frame[column] <= 0 if column in NUMERIC_COLUMNS[:3] else frame[column] < 0
        if invalid.any():
            raise ValueError(f"字段 {column} 超出允许范围：温度、转速须大于 0，扭矩、磨损须不小于 0。")
    for column in [TARGET, *FAULT_COLUMNS]:
        if not frame[column].isin([0, 1]).all():
            raise ValueError(f"标签字段 {column} 只能取 0 或 1。")
        frame[column] = frame[column].astype(int)
    return frame


def features(raw):
    """只读取白名单特征；即使传入完整 CSV，也不会读取编号或故障标签。"""
    x = raw.loc[:, RAW_COLUMNS]
    result = pd.DataFrame(index=x.index)
    result["type"] = x["Type"]
    result["temp_diff"] = x["Process temperature [K]"] - x["Air temperature [K]"]
    result["speed"] = x["Rotational speed [rpm]"]
    result["power"] = x["Torque [Nm]"] * result["speed"] * (2 * np.pi / 60)
    result["stress"] = x["Tool wear [min]"] * x["Torque [Nm]"] / x["Type"].map(LIMITS)
    result["wear"] = x["Tool wear [min]"]
    return result


def audit_data(frame):
    fault_sum = frame[FAULT_COLUMNS].sum(axis=1)
    mismatch = frame[TARGET] != (fault_sum > 0).astype(int)
    return {
        "rows": len(frame),
        "columns": list(frame.columns),
        "missing_cells": int(frame[REQUIRED_COLUMNS].isna().sum().sum()),
        "failure_count": int(frame[TARGET].sum()),
        "normal_count": int((frame[TARGET] == 0).sum()),
        "failure_rate": float(frame[TARGET].mean()),
        "subtype_counts": {c: int(frame[c].sum()) for c in FAULT_COLUMNS},
        "multi_fault_count": int((fault_sum > 1).sum()),
        "label_mismatch_count": int(mismatch.sum()),
        "label_mismatches": frame.loc[mismatch, ["UDI", TARGET, *FAULT_COLUMNS]].to_dict("records"),
        "multi_fault_udis": frame.loc[fault_sum > 1, "UDI"].tolist(),
        "policy": "保留全部原始标签；总故障为主要目标，子标签仅核对；不纠正、不删除差异记录。",
    }
