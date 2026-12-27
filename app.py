import streamlit as st
import plotly.express as px
import json, joblib
from core import *

st.set_page_config(
    page_title="工业诊断实验室", layout="wide", initial_sidebar_state="expanded"
)


@st.cache_resource
def read(task):
    x, t, y, _ = load(task)
    files = sorted(O.glob(task + "?.joblib"))
    models = [joblib.load(f) for f in files]
    assert sum(len(j) for m, j in models) == len(x)
    return x, t, y, models


st.sidebar.markdown("### ◈　工业诊断实验室")
st.sidebar.caption("CONDITION MONITORING　 /　01")
page = st.sidebar.radio("工作区", ["智能诊断", "实验分析", "遗传优化"])
name = st.sidebar.radio("数据源", ["加工设备 · AI4I", "液压泵 · HY"])
ai = "AI4I" in name
task = "AI" if ai else "HY"
labels = ["正常", "故障"] if ai else ["无泄漏", "轻微泄漏", "严重泄漏"]
c = len(labels)
x, t, y, models = read(task)
st.sidebar.divider()
st.sidebar.write("**数据概览**　" + f"{len(y):,} 条")
for n, count in zip(labels, np.bincount(y)):
    st.sidebar.caption(f"{n}　{count:,}　/　{count/len(y):.1%}")
    st.sidebar.progress(float(count / len(y)))
st.sidebar.caption("离线模型　·　逐折留出评测")
st.subheader(page + "　 /　" + name)
summary = pd.read_csv(O / "summary.csv").query("task==@task")
if page == "智能诊断":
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
    l = b.radio(
        "附加噪声 · 训练标准差的比例", ["0%", "1%", "3%", "5%"], horizontal=True
    )
    level = int(l[:-1])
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
    rec = json.loads((O / f"{task}{fold}.json").read_text())
    for col, i, title in zip(
        st.columns(3), [4, 5, 8], ["硬门控", "全局软门控", "局部软门控"]
    ):
        r = rec[f"M{i}_42"]
        z, g, s = predict(e, 4 if r["fallback"] else i, r["p"])
        with col.container(border=True):
            st.caption(f"M{i}　{title}")
            st.subheader(labels[z[0]])
            st.progress(float(g[0]))
            st.caption(f"规则权重 {g[0]:.1%}　·　所选等级得分 {s[0,z[0]]:.3f}")
            if not ai and i != 4 and not r["fallback"]:
                st.caption(f"严重分级系数 {3 ** (2 * r['p'][2] - 1):.2f}")
    if ai:
        reason = ["温差与转速", "低功率", "高功率", "过载比"][idx[0]]
    else:
        feature_names = (
            HYDRAULIC_FEATURES
            if m.get("feature_mode")
            else ("均值", "标准差", "分段差", "极差")
        )
        names = [ch + v for ch in channels for v in feature_names]
        if m.get("feature_mode") == "phase":
            names.extend(HYDRAULIC_PHASE_FEATURES)
        if m.get("feature_mode") == "windows":
            names.extend(f"FS1 第 {i} 个 10 秒段均值" for i in range(1, 7))
        reason = " 且 ".join(
            names[h] + (" > " if sign > 0 else " ≤ ") + f"{cut:.3f}"
            for h, cut, sign in m["paths"][idx[0]][1]
        )
    st.info(
        f"最接近的规则　{reason}　｜　标准化距离 {e[0,0]:+.3f}　｜　"
        + ("手动输入" if manual else "原标签核对：" + labels[y[row]])
    )
    st.dataframe(
        pd.DataFrame(
            [e[0, 2 : c + 2], e[0, c + 2 : 2 * c + 2]],
            columns=labels,
            index=["贝叶斯", "模糊证据"],
        ),
        use_container_width=True,
    )
    st.caption(
        f"留出折 {fold}　·　搜索种子 42　·　扰动种子 500　·　单例分数不代表整体准确率"
    )
elif page == "实验分析":
    a, b = st.columns([2, 1])
    metric = "故障 F1" if ai else "Macro-F1"
    fig = px.line(
        summary[summary.method != "M0"],
        x="noise",
        y="F1",
        color="method",
        markers=True,
        labels={"noise": "噪声比例 (%)", "F1": metric, "method": "方法"},
    )
    fig.update_layout(height=330, margin=dict(t=18, b=16, l=10, r=10))
    a.plotly_chart(fig, use_container_width=True)
    b.write("**四档等权均值**")
    b.dataframe(
        summary.groupby("method")[["F1", "Recall", "Miss"]].mean().round(4),
        use_container_width=True,
    )
    st.caption(
        "M0 固定参照 · M1 规则 · M2 贝叶斯 · M3 模糊 · M4 硬门控 · M5 全局 · M6 随机搜索 · M7 无约束 · M8 完整方法"
    )
    st.caption(
        "Recall 为故障或严重泄漏召回率，Miss 为故障或严重泄漏被判为第 0 类的比例。"
    )
    a, b = st.columns(2)
    code = a.selectbox(
        "混淆矩阵 · 行为真值，列为预测", ["M" + str(i) for i in range(8, -1, -1)]
    )
    level = b.selectbox("噪声档位 (%)", LEVELS)
    df = pd.concat([pd.read_csv(f) for f in O.glob(task + "?.csv.gz")]).query(
        "seed==42 and rep==500 and noise==@level"
    )
    cm = np.bincount(df.y * c + df[code], minlength=c * c).reshape(c, c)
    st.table(pd.DataFrame(cm, columns=labels, index=labels))
    st.caption("矩阵合并外层折，固定种子 42 / 500。曲线使用所有重复。")
else:
    a, b, d = st.columns(3)
    fold = a.selectbox("验证配置 · 外层折", range(len(models)))
    method = b.selectbox("门控方法", ["M8", "M7", "M6", "M5", "M4"])
    seed = d.selectbox("搜索种子", [42, 43, 44])
    r = json.loads((O / f"{task}{fold}.json").read_text())[f"{method}_{seed}"]
    parameters = [("α", r["p"][0])]
    if method != "M4":
        parameters.append(("w", r["p"][1]))
    if ai:
        parameters.append(("τ", r["p"][2]))
    elif method != "M4":
        parameters.append(("严重分级系数", 3 ** (2 * r["p"][2] - 1)))
    st.write("**最优组合**　" + "　 /　".join(f"{n} = {v:.4f}" for n, v in parameters))
    h = pd.DataFrame(
        r["history"], columns=["验证得分", "约束违反量"], index=range(1, 11)
    )
    fig = px.line(
        h,
        markers=True,
        labels={"index": "迭代轮次", "value": "指标", "variable": "记录"},
    )
    fig.update_layout(height=240, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)
    st.write(
        "**验证风险检查**　"
        + (
            "无约束对照"
            if method == "M7"
            else "已回退" if r["fallback"] else "满足平均及最高噪声约束"
        )
    )
    ids = [0, 2] if ai else range(4)
    st.table(
        pd.DataFrame(
            [[r["risk"][i], r["limit"][i]] for i in ids],
            columns=["候选风险", "固定参照上限"],
            index=[
                ["平均漏判", "平均跨级漏判", "最高噪声漏判", "最高噪声跨级漏判"][i]
                for i in ids
            ],
        ).round(5)
    )
    st.caption("验证约束不保证在留出集成立。液压漏判包括严重泄漏被降为轻微或无泄漏。")
