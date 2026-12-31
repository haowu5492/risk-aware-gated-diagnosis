"""课程演示入口。在仓库根目录执行 streamlit run app.py。"""

import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import (
    HYDRAULIC_FEATURES,
    HYDRAULIC_PHASE_FEATURES,
    LEVELS,
    O,
    ROOT,
    channels,
    derive,
    evidence,
    load,
    parts,
    predict_saved,
    signal,
)
from methods import CONTROLS, GATES, METHODS, PROPOSED, method_label, paper_summary

NOISE_OPTIONS = [f"{level}%" for level in LEVELS]


@st.cache_resource
def read(task):
    x, t, y, _ = load(task)
    models = [joblib.load(f) for f in sorted(O.glob(task + "?.joblib"))]
    if not models:
        raise FileNotFoundError(f"{task} 缺少留出模型")
    held_out = np.concatenate([rows for _, rows in models])
    if not np.array_equal(np.sort(held_out), np.arange(len(y))):
        raise ValueError(f"{task} 留出记录有缺失或重复，请重新运行实验。")
    return x, t, y, models


def search_records(task, fold):
    return json.loads((O / f"{task}{fold}.json").read_text(encoding="utf-8"))


def confusion_matrix(task, column, level, classes):
    """演示固定为种子 42 / 500。每折只读取需要的列。"""
    columns = ["seed", "rep", "noise", "y", column]
    counts = np.zeros((classes, classes), dtype=int)
    for model_path in sorted(O.glob(task + "?.joblib")):
        path = model_path.with_suffix(".csv.gz")
        data = pd.read_csv(path, usecols=columns)
        subset = data.query("seed == 42 and rep == 500 and noise == @level")
        if subset.empty:
            raise ValueError(f"{path.name} 缺少当前噪声档或演示种子的预测记录。")
        counts += np.bincount(
            subset.y * classes + subset[column], minlength=classes**2
        ).reshape(classes, classes)
    return counts


def table(container, columns, rows, highlight=None):
    # All cell values are fixed labels or formatted numerical model output.
    header = "".join(f"<th>{v}</th>" for v in columns)
    body = ""
    for i, row in enumerate(rows):
        cells = "".join(f"<td>{v}</td>" for v in row)
        style = ' class="best"' if i == highlight else ""
        body += f"<tr{style}>{cells}</tr>"
    container.markdown(
        f'<div style="overflow:auto"><table class="metrics"><thead><tr>{header}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def describe_rule(m, index, ai):
    mode = m.get("feature_mode", "smooth" if m.get("robust") else "raw")
    if ai:
        reason = ["温差与转速", "低功率", "高功率", "过载比"][index]
    else:
        feature_names = (
            HYDRAULIC_FEATURES
            if mode != "raw"
            else ("均值", "标准差", "分段差", "极差")
        )
        names = [ch + v for ch in channels for v in feature_names]
        if mode == "phase":
            names.extend(HYDRAULIC_PHASE_FEATURES)
        if mode == "windows":
            names.extend(f"FS1 第 {i} 个 10 秒段均值" for i in range(1, 7))
        reason = " 且 ".join(
            names[h] + (" > " if sign > 0 else " ≤ ") + f"{cut:.3f}"
            for h, cut, sign in m["paths"][index][1]
        )
    return reason


def show_diagnosis(task, labels, x, t, y, models):
    ai = task == "AI"
    c = len(labels)
    a, b = st.columns([1, 2])
    row = (
        int(
            a.number_input(
                "记录编号" if ai else "周期编号",
                1,
                len(y),
                4815 if ai else 943,
                key=task,
            )
        )
        - 1
    )
    selected_noise = b.radio(
        "附加噪声 · 训练标准差的比例", NOISE_OPTIONS, horizontal=True
    )
    level = int(selected_noise[:-1])
    fold = next(i for i, (_, j) in enumerate(models) if row in j)
    m, j = models[fold]
    ix = np.flatnonzero(j == row)[0]
    xx = signal(x[j], t[j], level, 500, m["sd"])[ix : ix + 1]
    tt = t[row : row + 1]
    manual = False
    if ai:
        manual = st.checkbox("手动修改读数")
        if manual:
            cols = st.columns(5)
            xx = np.array(
                [
                    [
                        col.number_input(n, min_value=0.0, value=float(q))
                        for col, n, q in zip(
                            cols,
                            ["环境 K", "工艺 K", "转速 rpm", "扭矩 Nm", "磨损 min"],
                            xx[0],
                        )
                    ]
                ]
            )
        values = derive(xx, tt).iloc[0]
        st.caption(
            f"产品 {tt[0]}　 /　温差 {values.temp_diff:.2f} K　 /　功率 {values.power:.1f} W　 /　过载比 {values.stress:.3f}　 /　磨损 {values.wear:.1f} min"
        )
    else:
        st.caption(
            "60 秒周期　 /　"
            + "　 /　".join(
                f"{n} 均值 {a.mean():.3f}" for n, a in zip(channels, parts(xx))
            )
        )
    e, idx = evidence(m, xx, tt)
    rec = search_records(task, fold)
    for col, code in zip(st.columns(len(GATES)), GATES):
        method = METHODS[code]
        color = method.color
        r = rec[f"{method.column}_42"]
        z, g, s = predict_saved(e, method.raw_id, r)
        style = "background:#f1fbf8;" if code == PROPOSED else ""
        detail = ""
        if not ai and method.raw_id != 4 and not r["fallback"]:
            adjustment = 3 ** (2 * r["p"][2] - 1)
            detail = f"<br><small>严重分级系数 {adjustment:.2f}</small>"
        col.markdown(
            f'<div class="panel" style="border-top:4px solid {color};{style}"><b style="color:{color}">{method_label(code)}</b>'
            f'<div class="result">{labels[z[0]]}</div>'
            f'<div class="weight"><div style="background:{color};width:{g[0]:.3%}"></div></div>'
            f"<small>规则权重 {g[0]:.1%}　·　所选等级得分 {s[0,z[0]]:.3f}</small>{detail}</div>",
            unsafe_allow_html=True,
        )
    reason = describe_rule(m, idx[0], ai)
    actual = "手动输入" if manual else "真实标签　" + labels[y[row]]
    st.markdown(
        f'<div class="info">{actual}　｜　最近规则　{reason}　｜　边界距离 {e[0,0]:+.3f}</div>',
        unsafe_allow_html=True,
    )
    table(
        st,
        ["辅助证据", *labels],
        [
            ["贝叶斯", *[f"{v:.4f}" for v in e[0, 2 : c + 2]]],
            ["模糊推理", *[f"{v:.4f}" for v in e[0, c + 2 : 2 * c + 2]]],
        ],
    )
    st.caption(
        f"留出折 {fold}　·　搜索种子 42　·　扰动种子 500　·　单例分数不代表整体准确率"
    )


def show_analysis(task, labels):
    ai = task == "AI"
    summary = paper_summary(pd.read_csv(O / "summary.csv").query("task==@task"))
    available = set(zip(summary.method, summary.noise))
    if any((code, level) not in available for code in METHODS for level in LEVELS):
        st.error("当前任务的实验汇总不完整，请在训练完成后运行 python report.py。")
        return
    metric = "故障 F1" if ai else "宏平均 F1"
    a, b = st.columns([1.12, 1])
    a.markdown(f"**{metric} 随噪声强度的变化**")
    fig = go.Figure()
    for code, method in METHODS.items():
        v = summary[summary.method == code]
        fig.add_scatter(
            x=v.noise,
            y=v.F1,
            name=code,
            mode="lines+markers",
            line=dict(
                color=method.color, width=3 if code == PROPOSED else 2, dash=method.dash
            ),
            marker=dict(symbol=method.marker, size=13 if code == "M3" else 8),
        )
    fig.update_layout(
        height=272,
        margin=dict(t=12, b=15, l=54, r=12),
        hovermode="x unified",
        legend=dict(orientation="h", y=-0.16, x=0.5, xanchor="center"),
        font=dict(size=14),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )
    fig.update_xaxes(
        tickvals=LEVELS,
        ticksuffix="%",
        title=None,
        ticktext=[f"{x}%" for x in LEVELS],
        zeroline=False,
    )
    fig.update_yaxes(tickformat=".3f", gridcolor="#dee6ed")
    a.plotly_chart(
        fig, use_container_width=True, theme=None, config={"displayModeBar": False}
    )
    group = b.radio("指标汇总", ["四档平均", *NOISE_OPTIONS], horizontal=True)
    sub = summary if group == "四档平均" else summary[summary.noise == int(group[:-1])]
    scores = sub.groupby("method")[["F1", "Recall", "Miss"]].mean()
    rows = []
    for code in METHODS:
        v = scores.loc[code]
        rows.append(
            [method_label(code), f"{v.F1:.4f}", f"{v.Recall:.2%}", f"{v.Miss:.2%}"]
        )
    table(
        b,
        [
            "方法",
            metric,
            "召回率" if ai else "严重召回率",
            "漏报率" if ai else "跨级漏报率",
        ],
        rows,
        list(METHODS).index(PROPOSED),
    )
    b.caption(
        "召回率和漏报率均以真实故障为分母。"
        if ai
        else "跨级漏报指严重泄漏被判为无泄漏。M3 与 M4 的曲线重合。"
    )
    a, b = st.columns(2)
    code = a.selectbox(
        "混淆矩阵 · 行为真实类别，列为预测类别",
        list(reversed(METHODS)),
        format_func=method_label,
    )
    level = b.selectbox("矩阵噪声档位 (%)", LEVELS, index=len(LEVELS) - 1)
    cm = confusion_matrix(task, METHODS[code].column, level, len(labels))
    table(st, ["真实 / 预测", *labels], [[label, *r] for label, r in zip(labels, cm)])
    st.caption("矩阵合并外层折，固定种子 42 / 500。曲线使用所有重复。")


def show_search(task, models):
    ai = task == "AI"
    a, b, d = st.columns(3)
    fold = a.selectbox("验证配置 · 外层折", range(len(models)))
    options = {method_label(k): METHODS[k].column for k in reversed(GATES)}
    options.update(CONTROLS)
    method = options[b.selectbox("门控方法", list(options))]
    seed = d.selectbox("搜索种子", [42, 43, 44])
    r = search_records(task, fold)[f"{method}_{seed}"]
    parameters = [("α", r["p"][0])]
    if method != "M4":
        parameters.append(("w", r["p"][1]))
    if ai:
        parameters.append(("τ", r["p"][2]))
    elif method != "M4":
        parameters.append(("严重分级系数", 3 ** (2 * r["p"][2] - 1)))
    st.write("**最优组合**　" + "　 /　".join(f"{n} = {v:.4f}" for n, v in parameters))
    h = pd.DataFrame(
        r["history"],
        columns=["验证得分", "约束违反量"],
        index=range(1, len(r["history"]) + 1),
    )
    fig = px.line(
        h,
        markers=True,
        labels={"index": "迭代轮次", "value": "指标", "variable": "记录"},
    )
    fig.update_layout(height=210, margin=dict(t=10, b=10), font=dict(size=14))
    st.plotly_chart(fig, use_container_width=True)
    message = "验证风险检查　｜　" + (
        "无约束对照"
        if method == "M7"
        else "已回退" if r["fallback"] else "满足平均及最高噪声约束"
    )
    ids = [0, 2] if ai else range(4)
    st.markdown(f'<div class="info">{message}</div>', unsafe_allow_html=True)
    risks = ["平均漏判率", "平均跨级漏报率", "最高噪声档漏判率", "最高噪声档跨级漏报率"]
    table(
        st,
        ["验证指标", "候选风险", "固定参照上限"],
        [[risks[i], f"{r['risk'][i]:.3%}", f"{r['limit'][i]:.3%}"] for i in ids],
    )
    st.caption("风险上限用于验证集选参，实际效果以留出集评测为准。")


def main():
    st.set_page_config(
        page_title="工业诊断实验室", layout="wide", initial_sidebar_state="expanded"
    )
    css = (ROOT / "dashboard.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    st.sidebar.markdown(
        '<div class="brand">工业设备故障诊断</div>', unsafe_allow_html=True
    )
    st.sidebar.caption("风险约束自适应混合推理")
    page = st.sidebar.radio("工作区", ["智能诊断", "实验分析", "遗传优化"])
    name = st.sidebar.radio("数据源", ["加工设备 · AI4I", "液压泵 · HY"])
    ai = "AI4I" in name
    task = "AI" if ai else "HY"
    labels = ["正常", "故障"] if ai else ["无泄漏", "轻微泄漏", "严重泄漏"]
    try:
        x, t, y, models = read(task)
        st.sidebar.divider()
        st.sidebar.write("**数据概览**　" + f"{len(y):,} 条")
        for n, count in zip(labels, np.bincount(y)):
            st.sidebar.caption(f"{n}　{count:,}　/　{count/len(y):.1%}")
            st.sidebar.progress(float(count / len(y)))
        st.sidebar.caption("离线模型　·　逐折留出评测")
        st.subheader(page + "　 /　" + name)
        if page == "智能诊断":
            show_diagnosis(task, labels, x, t, y, models)
        elif page == "实验分析":
            show_analysis(task, labels)
        else:
            show_search(task, models)
    except FileNotFoundError as exc:
        st.error(f"演示文件未准备好。{exc}")
        st.code("python prepare.py\npython run.py\npython report.py", language="shell")


if __name__ == "__main__":
    main()
