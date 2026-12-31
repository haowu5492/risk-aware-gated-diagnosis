"""论文中的展示顺序与可复现实验的原始编号。

原始编号用于保存的 CSV、JSON 以及 core.predict。展示编号仅用于论文和界面。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Method:
    raw_id: int
    name: str
    color: str
    marker: str
    dash: str

    @property
    def column(self):
        return f"M{self.raw_id}"


METHODS = {
    "M1": Method(1, "单规则", "#435e83", "square-open", "solid"),
    "M2": Method(4, "硬门控", "#c86916", "triangle-up", "dash"),
    "M3": Method(5, "全局软门控", "#8653a1", "diamond-open", "dot"),
    "M4": Method(8, "局部软门控", "#007e72", "circle", "solid"),
}
PROPOSED = "M4"
GATES = tuple(code for code, method in METHODS.items() if method.raw_id >= 4)
CONTROLS = {"局部软门控（无风险约束）": "M7", "局部软门控（随机搜索）": "M6"}


def method_label(code):
    suffix = "（本文）" if code == PROPOSED else ""
    return f"{code}  {METHODS[code].name}{suffix}"


def paper_summary(summary):
    """筛选四种主实验方法，保留原始列名便于核对。"""
    by_column = {method.column: code for code, method in METHODS.items()}
    rows = summary.loc[summary["method"].isin(by_column)].copy()
    rows.rename(columns={"method": "raw_method"}, inplace=True)
    rows.insert(1, "method", rows["raw_method"].map(by_column))
    rows.insert(2, "name", rows["method"].map({k: v.name for k, v in METHODS.items()}))
    return rows.sort_values(["task", "method", "noise"]).reset_index(drop=True)
