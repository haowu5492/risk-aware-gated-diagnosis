"""训练/验证/测试隔离，参数搜索、优化对比、噪声实验和结果导出。"""
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from data import FAULT_COLUMNS, NUMERIC_COLUMNS, RAW_COLUMNS, TARGET, audit_data, features
from inference import BINS, DiscreteBayes, FuzzyInference, HybridInference, RuleEngine

SEED = 42
THRESHOLDS = [i / 10 for i in range(1, 10)]
WIDTHS = [0.5, 1.0, 1.5, 2.0]
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]
METHOD_NAMES = {
    "all_normal": "全部正常基线", "rules": "确定性规则", "bayes": "贝叶斯网络",
    "fuzzy_fixed": "固定模糊推理", "fuzzy_tuned": "优化模糊推理", "hybrid": "混合推理",
}


def metrics(target, scores, threshold=0.5):
    predicted = (np.asarray(scores) >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        target, predicted, average="binary", zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
    return dict(accuracy=float(accuracy_score(target, predicted)), precision=float(precision),
                recall=float(recall), f1=float(f1), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def pick_best(candidates):
    """F1 优先、召回率次之；完全同分时保留按固定网格顺序遇到的首项。"""
    best = max(candidates, key=lambda row: (row["f1"], row["recall"]))
    for row in candidates:
        row["selected"] = row is best
    return best


def prepare(frame):
    """只用训练集拟合，用验证集选择参数；此函数不计算测试指标。"""
    if len(frame) < 10 or frame[TARGET].value_counts().reindex([0, 1], fill_value=0).min() < 5:
        raise ValueError("分层实验要求至少 10 条记录，且正常、故障两类各至少 5 条。")
    positions = np.arange(len(frame))
    try:
        train, remaining = train_test_split(positions, test_size=0.4, stratify=frame[TARGET], random_state=SEED)
        validation, test = train_test_split(remaining, test_size=0.5,
                                           stratify=frame.iloc[remaining][TARGET], random_state=SEED)
    except ValueError as exc:
        raise ValueError(f"无法进行 60/20/20 分层划分：{exc}") from exc
    train_x = features(frame.iloc[train])
    validation_x = features(frame.iloc[validation])
    train_y = frame.iloc[train][TARGET].to_numpy()
    validation_y = frame.iloc[validation][TARGET].to_numpy()
    bayes = DiscreteBayes().fit(train_x, train_y)
    validation_bayes = bayes.scores(validation_x)
    searches = []
    candidates = [dict(method="bayes", threshold=t, **metrics(validation_y, validation_bayes, t))
                  for t in THRESHOLDS]
    chosen_bayes = pick_best(candidates)
    searches.extend(candidates)
    bayes.threshold = chosen_bayes["threshold"]
    candidates = []
    for width in WIDTHS:
        scores = FuzzyInference(width=width).scores(validation_x)
        for threshold in THRESHOLDS:
            candidates.append(dict(method="fuzzy_tuned", width=width, threshold=threshold,
                                   **metrics(validation_y, scores, threshold)))
    chosen_fuzzy = pick_best(candidates)
    searches.extend(candidates)
    fuzzy = FuzzyInference(chosen_fuzzy["width"], chosen_fuzzy["threshold"])
    validation_fuzzy = fuzzy.scores(validation_x)
    rules = RuleEngine()
    validation_rules = rules.scores(validation_x)
    candidates = []
    for weight in WEIGHTS:
        hybrid = HybridInference(bayes, fuzzy, weight=weight)
        scores = hybrid.combine(validation_rules, validation_bayes, validation_fuzzy)
        for threshold in THRESHOLDS:
            candidates.append(dict(method="hybrid", weight=weight, threshold=threshold,
                                   **metrics(validation_y, scores, threshold)))
    chosen_hybrid = pick_best(candidates)
    searches.extend(candidates)
    hybrid = HybridInference(bayes, fuzzy, chosen_hybrid["weight"], chosen_hybrid["threshold"])
    return dict(
        splits={"train": train, "validation": validation, "test": test},
        models={"all_normal": None, "rules": rules, "bayes": bayes,
                "fuzzy_fixed": FuzzyInference(), "fuzzy_tuned": fuzzy, "hybrid": hybrid},
        search=pd.DataFrame(searches),
        selected={"bayes_threshold": bayes.threshold, "fuzzy_width": fuzzy.width,
                  "fuzzy_threshold": fuzzy.threshold, "hybrid_bayes_weight": hybrid.weight,
                  "hybrid_threshold": hybrid.threshold},
    )


def model_scores(model, frame):
    return np.zeros(len(frame)) if model is None else model.scores(frame)


def json_write(path, value):
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def csv_write(frame, path):
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def benchmark_rules(test_x):
    """同样的记录、输出和同步分轮语义下对比两种调度方式。"""
    records, results, rows = test_x.to_dict("records"), {}, []
    for mode in ("scan", "indexed"):
        engine = RuleEngine(mode)
        samples = []
        for _ in range(3):
            start = perf_counter()
            output = [engine.infer(record) for record in records]
            samples.append(perf_counter() - start)
        results[mode] = output
        rows.append(dict(mode=mode, samples=len(records), repeats=3,
                         total_checks=sum(r["checks"] for r in output),
                         checks_per_sample=float(np.mean([r["checks"] for r in output])),
                         total_rounds=sum(r["rounds"] for r in output),
                         rounds_per_sample=float(np.mean([r["rounds"] for r in output])),
                         inference_ms=median(samples) * 1000))
    for left, right in zip(results["scan"], results["indexed"]):
        for key in ("is_failure", "facts", "trace", "rounds"):
            if left[key] != right[key]:
                raise AssertionError(f"两种规则引擎输出不一致：{key}")
    for row in rows:
        row["same_results_and_paths"] = True
        row["speedup_vs_scan"] = rows[0]["inference_ms"] / row["inference_ms"]
    return pd.DataFrame(rows)


def noise_experiment(frame, prepared):
    train = frame.iloc[prepared["splits"]["train"]]
    test = frame.iloc[prepared["splits"]["test"]]
    standard_deviation = train[NUMERIC_COLUMNS].std(ddof=0).to_numpy()
    raw = test[RAW_COLUMNS].copy()
    target = test[TARGET].to_numpy()
    rows = []
    for level in (0.0, 0.01, 0.03, 0.05):
        for seed in ([SEED] if level == 0 else [42, 43, 44]):
            noisy = raw.copy()
            noise = np.random.default_rng(seed).normal(size=(len(raw), len(NUMERIC_COLUMNS)))
            values = raw[NUMERIC_COLUMNS].to_numpy() + noise * standard_deviation * level
            # 仅限制物理下界，不利用标签或测试统计量修复数据。
            noisy[NUMERIC_COLUMNS] = np.maximum(values, np.array([1, 1, 1, 0, 0]))
            x = features(noisy)
            for method, model in prepared["models"].items():
                scores = model_scores(model, x)
                rows.append(dict(method=method, noise_level=level, seed=seed,
                                 **metrics(target, scores, getattr(model, "threshold", 0.5))))
    runs = pd.DataFrame(rows)
    summary_rows = []
    for (method, level), group in runs.groupby(["method", "noise_level"], sort=False):
        row = dict(method=method, noise_level=level, repeats=len(group))
        for name in ("accuracy", "precision", "recall", "f1"):
            row[name + "_mean"] = float(group[name].mean())
            row[name + "_std"] = float(group[name].std(ddof=0))
        summary_rows.append(row)
    return runs, pd.DataFrame(summary_rows), dict(zip(NUMERIC_COLUMNS, standard_deviation.tolist()))


def configure_fonts():
    from matplotlib import font_manager
    installed = {font.name for font in font_manager.fontManager.ttflist}
    choices = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "SimSun"]
    available = [font for font in choices if font in installed]
    plt.rcParams.update({"font.sans-serif": available + ["DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10,
                         "figure.dpi": 120, "savefig.dpi": 170})
    return bool(available)


def make_plots(output, comparison, rule_stats, noise_summary, audit):
    chinese = configure_fonts()
    names = [METHOD_NAMES[m] if chinese else m.replace("_", "\n") for m in comparison.method]
    fig, ax = plt.subplots(figsize=(11, 5))
    positions = np.arange(len(names))
    for j, (metric, label) in enumerate([("precision", "Precision"), ("recall", "Recall"), ("f1", "F1")]):
        bars = ax.bar(positions + (j - 1) * 0.25, comparison[metric], 0.25, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set(xticks=positions, xticklabels=names, ylim=(0, 1.15), ylabel="Score",
           title="故障类指标对比（测试集）" if chinese else "Failure-class metrics on test set")
    ax.legend(loc="upper left", ncols=3)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "performance.png")
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (_, row), name in zip(axes.flat, comparison.iterrows(), names):
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]], dtype=int)
        ax.imshow(matrix, cmap="Blues")
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, str(count), ha="center", va="center", fontsize=13,
                    color="white" if count > matrix.max() / 2 else "black")
        ax.set(title=name, xticks=[0, 1], yticks=[0, 1],
               xticklabels=["Normal", "Failure"], yticklabels=["Normal", "Failure"],
               xlabel="Predicted", ylabel="True")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrices.png")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, metric, title in zip(axes, ["checks_per_sample", "inference_ms"],
                                 ["Rule checks per sample", "Time for test set (ms)"]):
        bars = ax.bar(rule_stats["mode"], rule_stats[metric], color=["#808fa6", "#247c85"])
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(title=title, ylim=(0, max(rule_stats[metric]) * 1.2))
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("规则调度优化：结论与推理路径相同" if chinese else "Rule scheduling: identical results and traces")
    fig.tight_layout()
    fig.savefig(output / "rule_optimization.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for method in METHOD_NAMES:
        group = noise_summary[noise_summary.method == method]
        ax.errorbar(group.noise_level * 100, group.f1_mean, yerr=group.f1_std,
                    marker="o", capsize=3, label=METHOD_NAMES[method] if chinese else method)
    ax.set(xlabel="Noise SD / training feature SD (%)", ylabel="Failure-class F1", ylim=(-0.03, 1.05),
           xticks=[0, 1, 3, 5], title="噪声鲁棒性（均值及标准差）" if chinese else "Noise robustness (mean and SD)")
    ax.legend(ncols=2, fontsize=9)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "noise_robustness.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(["Normal", "Failure"], [audit["normal_count"], audit["failure_count"]],
                  color=["#247c85", "#e59448"])
    ax.bar_label(bars, padding=3)
    ax.set(ylabel="Records", ylim=(0, audit["rows"] * 1.08),
           title="数据类别分布" if chinese else "Class distribution")
    fig.tight_layout()
    fig.savefig(output / "class_distribution.png")
    plt.close(fig)


def write_summary(output, comparison, rule_stats, audit, prepared):
    lines = ["# 实验结果解读", "", "本文件由程序依据本次实际运行结果生成。", "",
             f"数据共 {audit['rows']} 条，故障 {audit['failure_count']} 条（{audit['failure_rate']:.2%}）。",
             f"多故障记录 {audit['multi_fault_count']} 条，总标签与子标签不一致 {audit['label_mismatch_count']} 条；均原样保留。", "",
             "| 方法 | 准确率 | 故障精确率 | 故障召回率 | 故障 F1 |", "|---|---:|---:|---:|---:|"]
    for row in comparison.itertuples():
        lines.append(f"| {METHOD_NAMES[row.method]} | {row.accuracy:.4f} | {row.precision:.4f} | {row.recall:.4f} | {row.f1:.4f} |")
    indexed = comparison.set_index("method")
    delta = indexed.loc["fuzzy_tuned", "f1"] - indexed.loc["fuzzy_fixed", "f1"]
    best = comparison.loc[comparison.f1.idxmax()]
    lines.extend(["", f"测试集最高故障 F1 的方法为 {METHOD_NAMES[best.method]}，F1={best.f1:.4f}（同分取表中首项）。",
                  f"模糊调参相对固定参数的测试 F1 差值为 {delta:+.4f}；参数是在验证集选择，测试结果可能无提升。",
                  f"混合方法测试 F1={indexed.loc['hybrid', 'f1']:.4f}；这是规则门控与分数融合的课程实现，不声称科研首创。",
                  "", "验证集选出的参数：", "", "```json", json.dumps(prepared["selected"], ensure_ascii=False, indent=2), "```", "",
                  f"规则平均检查次数：全扫描 {rule_stats.iloc[0].checks_per_sample:.2f}，索引触发 {rule_stats.iloc[1].checks_per_sample:.2f}。",
                  f"本机本次测得索引触发相对全扫描加速比 {rule_stats.iloc[1].speedup_vs_scan:.2f}；耗时为 3 次运行中位数，存在系统波动。",
                  "两种引擎逐条验证了结论、事实集、推理路径及有效轮数一致。有效轮数不包含无新增事实的终止检查；检查次数包含终止检查。", "",
                  "全部正常基线虽准确率较高，但故障召回率和 F1 为 0，不能据准确率判断诊断有效性。",
                  "噪声实验使用训练集标准差，1%/3%/5% 各重复 3 个固定种子，模型与阈值不变，详见 noise_summary.csv。", "",
                  "## 解释与局限", "",
                  "- 散热、功率、过载规则来自数据生成机制，因此规则基线很强；这不是在真实设备上验证了因果诊断能力。",
                  "- 磨损故障含随机成分；随机故障缺少可直接推断的观测证据，不能保证识别。",
                  "- 贝叶斯网络假设证据条件独立，派生证据实际可能相关；后验数值未经概率校准。",
                  "- 模糊分数及混合分数都是风险指标，不能解释为真实故障概率；原因提示也不等于子类型分类结论。",
                  "- 采用随机分层的当前记录故障识别；数据具有序列特征，未验证按时间预测未来故障或跨设备泛化。",
                  "- AI4I 是公开合成基准数据，原始标签差异可能影响可达到的指标。",
                  "", "数据来源：https://archive.ics.uci.edu/dataset/601/ai4i （CC BY 4.0）。", ""])
    (output / "结果解读.md").write_text("\n".join(lines), encoding="utf-8")


def run_experiment(frame, data_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    print("[1/5] 检查数据并划分训练/验证/测试集……", flush=True)
    audit = audit_data(frame)
    json_write(output / "data_audit.json", audit)
    csv_write(pd.DataFrame(audit["label_mismatches"]), output / "label_mismatches.csv")
    prepared = prepare(frame)
    csv_write(prepared["search"], output / "validation_search.csv")
    split_rows = []
    split_config = {}
    for name, indices in prepared["splits"].items():
        portion = frame.iloc[indices]
        split_config[name] = dict(rows=len(portion), failures=int(portion[TARGET].sum()))
        split_rows.extend(dict(UDI=int(udi), split=name, target=int(target))
                          for udi, target in portion[["UDI", TARGET]].itertuples(index=False, name=None))
    csv_write(pd.DataFrame(split_rows), output / "split_assignments.csv")
    test = frame.iloc[prepared["splits"]["test"]]
    test_x, target = features(test), test[TARGET].to_numpy()
    predictions = test[["UDI", TARGET, *FAULT_COLUMNS]].reset_index(drop=True).copy()
    print("[2/5] 参数已锁定，评测测试集……", flush=True)
    rows = []
    for method, model in prepared["models"].items():
        model_scores(model, test_x)  # 预热；不参与参数选择。
        times = []
        for _ in range(3):
            start = perf_counter()
            scores = model_scores(model, test_x)
            times.append(perf_counter() - start)
        threshold = getattr(model, "threshold", 0.5)
        elapsed_ms = median(times) * 1000
        rows.append(dict(method=method, threshold=threshold, **metrics(target, scores, threshold),
                         inference_ms=elapsed_ms, ms_per_sample=elapsed_ms / len(test)))
        predictions[method + "_score"] = scores
        predictions[method + "_prediction"] = (scores >= threshold).astype(int)
    comparison = pd.DataFrame(rows)
    csv_write(comparison, output / "metrics.csv")
    csv_write(predictions, output / "test_predictions.csv")
    print("[3/5] 对比规则引擎调度与逐条推理路径……", flush=True)
    rule_stats = benchmark_rules(test_x)
    csv_write(rule_stats, output / "rule_optimization.csv")
    print("[4/5] 运行固定参数的噪声实验……", flush=True)
    noise_runs, noise_summary, standard_deviation = noise_experiment(frame, prepared)
    csv_write(noise_runs, output / "noise_runs.csv")
    csv_write(noise_summary, output / "noise_summary.csv")
    import platform
    import sklearn
    config = dict(
        seed=SEED, data_file=str(Path(data_path).resolve()),
        data_sha256=hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
        versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                      matplotlib=matplotlib.__version__, sklearn=sklearn.__version__),
        split=split_config, raw_input_columns=RAW_COLUMNS, target=TARGET,
        excluded_input_columns=["UDI", "Product ID", TARGET, *FAULT_COLUMNS],
        grids=dict(thresholds=THRESHOLDS, fuzzy_widths=WIDTHS, hybrid_bayes_weights=WEIGHTS),
        selection="验证集故障 F1 最大，召回率次之，完全同分取固定网格首项；不重新拟合训练+验证集。",
        selected=prepared["selected"], noise_train_std=standard_deviation,
        noise_levels=[0.0, 0.01, 0.03, 0.05], noise_seeds=[42, 43, 44],
        noise_policy="数值原始特征独立高斯噪声，SD=比例×训练集SD(ddof=0)，重算派生特征并限制物理下界。",
        timing="测试特征预先计算，预热后计时3次取中位数；包含各方法实际推理及解释构造成本，不含训练、预处理、绘图。",
        score_kinds=dict(all_normal="常数基线", rules="0/1逻辑结论", bayes="未校准模型后验概率",
                         fuzzy_fixed="模糊风险分数", fuzzy_tuned="模糊风险分数", hybrid="规则门控混合分数"),
        data_source="https://archive.ics.uci.edu/dataset/601/ai4i", data_license="CC BY 4.0",
    )
    json_write(output / "experiment_config.json", config)
    bayes = prepared["models"]["bayes"]
    json_write(output / "bayes_parameters.json", dict(
        prior=bayes.prior.tolist(), alpha=bayes.alpha, numeric_bins=BINS,
        type_codes={"L": 0, "M": 1, "H": 2}, bin_policy="左闭右开，searchsorted(side=right)",
        conditional_tables={name: table.tolist() for name, table in zip(["type", *BINS], bayes.tables)},
        table_axes="每表行对应Y=0,1，列对应证据区间0,1,2",
    ))
    print("[5/5] 保存图表与中文结果解读……", flush=True)
    make_plots(output, comparison, rule_stats, noise_summary, audit)
    write_summary(output, comparison, rule_stats, audit, prepared)
    return comparison, prepared
