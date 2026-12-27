"""三种可解释推理方法及其混合；不调用现成分类器。"""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Rule:
    name: str
    requires: tuple
    conclusion: str
    text: str
    field: str = ""
    operator: str = ""
    boundary: float = 0

    def matches(self, facts, values):
        if not set(self.requires).issubset(facts):
            return False
        if not self.field:
            return True
        value = values[self.field]
        return {"lt": value < self.boundary, "gt": value > self.boundary,
                "ge": value >= self.boundary}[self.operator]


RULES = (
    Rule("R01", ("temp_known",), "low_gap", "温差 < 8.6 K", "temp_diff", "lt", 8.6),
    Rule("R02", ("speed_known",), "low_speed", "转速 < 1380 rpm", "speed", "lt", 1380),
    Rule("R03", ("power_known",), "low_power", "功率 < 3500 W", "power", "lt", 3500),
    Rule("R04", ("power_known",), "high_power", "功率 > 9000 W", "power", "gt", 9000),
    Rule("R05", ("stress_known",), "overstress", "磨损×扭矩超过产品类型对应上限", "stress", "gt", 1),
    Rule("R06", ("wear_known",), "wear_risk", "磨损 ≥ 200 min，仅提示磨损风险", "wear", "ge", 200),
    Rule("R07", ("low_gap", "low_speed"), "HDF", "温差不足且转速低 → 散热故障"),
    Rule("R08", ("low_power",), "PWF", "功率低于下限 → 功率故障"),
    Rule("R09", ("high_power",), "PWF", "功率高于上限 → 功率故障"),
    Rule("R10", ("overstress",), "OSF", "过载比大于 1 → 过载故障"),
    Rule("R11", ("HDF",), "failure", "散热故障 → 设备故障"),
    Rule("R12", ("PWF",), "failure", "功率故障 → 设备故障"),
    Rule("R13", ("OSF",), "failure", "过载故障 → 设备故障"),
)
INITIAL_FACTS = frozenset({"temp_known", "speed_known", "power_known", "stress_known", "wear_known"})
CAUSE_NAMES = {"HDF": "散热故障", "PWF": "功率故障", "OSF": "过载故障"}


class RuleEngine:
    """同步分轮正向推理：scan 全扫描；indexed 仅检查新事实关联的规则。"""

    def __init__(self, mode="indexed"):
        if mode not in {"scan", "indexed"}:
            raise ValueError("规则引擎模式只能是 scan 或 indexed。")
        self.mode = mode
        self.index = defaultdict(set)
        for i, rule in enumerate(RULES):
            for fact in rule.requires:
                self.index[fact].add(i)

    def infer(self, values):
        facts, delta, fired = set(INITIAL_FACTS), set(INITIAL_FACTS), set()
        trace, checks, rounds = [], 0, 0
        while delta:
            if self.mode == "scan":
                candidates = range(len(RULES))
            else:
                candidates = sorted({i for fact in delta for i in self.index[fact]})
            additions, steps = set(), []
            for i in candidates:
                if i in fired:
                    continue
                checks += 1
                rule = RULES[i]
                if rule.matches(facts, values):
                    fired.add(i)
                    additions.add(rule.conclusion)
                    premises = ', '.join(f"{fact}(x)" for fact in rule.requires)
                    steps.append(f"第{rounds + 1}轮 {rule.name}: {rule.text} [{premises} → {rule.conclusion}(x)]")
            delta = additions - facts
            if delta:
                rounds += 1
                trace.extend(steps)
                facts.update(delta)
        return {"is_failure": "failure" in facts, "facts": sorted(facts),
                "trace": trace, "checks": checks, "rounds": rounds}

    def scores(self, frame):
        return np.array([float(self.infer(row)["is_failure"]) for row in frame.to_dict("records")])

    def diagnose(self, values):
        result = self.infer(values)
        reasons = [name for code, name in CAUSE_NAMES.items() if code in result["facts"]]
        if "wear_risk" in result["facts"]:
            reasons.append("刀具磨损风险（不等同于已发生磨损故障）")
        if not result["is_failure"]:
            reasons.insert(0, "未命中确定性故障规则，不代表设备绝对正常")
        result.update(method="rules", score=float(result["is_failure"]),
                      score_kind="逻辑结论（0/1，非概率）", reasons=reasons)
        return result


# 物理意义离散化：各区间左闭右开，极端区间延伸至无穷。
BINS = {"temp_diff": [8.6, 10.0], "speed": [1380, 1600],
        "power": [3500, 9000], "stress": [0.8, 1.0], "wear": [200, 240]}
EVIDENCE = ["type", *BINS]


def discretize(frame):
    encoded = np.empty((len(frame), len(EVIDENCE)), dtype=int)
    encoded[:, 0] = frame["type"].map({"L": 0, "M": 1, "H": 2}).to_numpy(dtype=int)
    for j, (name, cuts) in enumerate(BINS.items(), start=1):
        encoded[:, j] = np.searchsorted(cuts, frame[name].to_numpy(), side="right")
    return encoded


class DiscreteBayes:
    """Y→E1,...,E6 的朴素贝叶斯网络，证据在给定 Y 时条件独立。"""

    def __init__(self, threshold=0.5, alpha=1.0):
        if alpha <= 0:
            raise ValueError("拉普拉斯平滑参数须大于 0。")
        self.threshold, self.alpha = threshold, alpha

    def fit(self, frame, target):
        x, y = discretize(frame), np.asarray(target, dtype=int)
        if len(x) != len(y) or set(np.unique(y)) != {0, 1}:
            raise ValueError("贝叶斯训练需要长度一致的输入与两类 0/1 标签。")
        count = np.bincount(y, minlength=2)
        self.prior = (count + self.alpha) / (len(y) + 2 * self.alpha)
        self.tables = []
        for j in range(len(EVIDENCE)):
            table = np.array([np.bincount(x[y == c, j], minlength=3) for c in (0, 1)], dtype=float)
            self.tables.append((table + self.alpha) / (count[:, None] + 3 * self.alpha))
        return self

    def scores(self, frame):
        x = discretize(frame)
        logs = np.tile(np.log(self.prior), (len(x), 1))
        for j, table in enumerate(self.tables):
            logs += np.log(table[:, x[:, j]].T)
        logs -= logs.max(axis=1, keepdims=True)
        probabilities = np.exp(logs)
        return probabilities[:, 1] / probabilities.sum(axis=1)

    def diagnose(self, frame):
        codes = discretize(frame)[0]
        score = float(self.scores(frame)[0])
        trace = [f"先验 P(故障)={self.prior[1]:.6f}；对数域累加各证据似然后归一化"]
        contributions = []
        for j, name in enumerate(EVIDENCE):
            normal, failure = self.tables[j][:, codes[j]]
            ratio = float(np.log(failure / normal))
            trace.append(f"{name} 区间={codes[j]}: P(E|正常)={normal:.6f}, P(E|故障)={failure:.6f}, 对数似然比={ratio:+.4f}")
            contributions.append((ratio, name))
        support = [name for ratio, name in sorted(contributions, reverse=True) if ratio > 0]
        reasons = ["支持故障的证据：" + "、".join(support)] if support else ["当前证据整体更支持正常类"]
        trace.append(f"P(故障|证据)={score:.6f}，判定阈值={self.threshold:.2f}")
        return dict(method="bayes", is_failure=score >= self.threshold, score=score,
                    score_kind="模型后验概率（条件独立假设，未经概率校准）", reasons=reasons, trace=trace)


def high_membership(value, center, half_width):
    """中心处为 0.5；center±half_width 外分别为 0、1。"""
    if half_width <= 0:
        raise ValueError("隶属函数宽度必须大于 0。")
    return np.clip(0.5 + (np.asarray(value) - center) / (2 * half_width), 0, 1)


class FuzzyInference:
    def __init__(self, width=1.0, threshold=0.5):
        if width <= 0:
            raise ValueError("模糊宽度系数必须大于 0。")
        self.width, self.threshold = width, threshold

    def activations(self, frame):
        w = self.width
        low_gap = 1 - high_membership(frame["temp_diff"], 8.6, 0.86 * w)
        low_speed = 1 - high_membership(frame["speed"], 1380, 138 * w)
        low_power = 1 - high_membership(frame["power"], 3500, 350 * w)
        high_power = high_membership(frame["power"], 9000, 900 * w)
        return np.column_stack([
            np.minimum(low_gap, low_speed), np.maximum(low_power, high_power),
            high_membership(frame["stress"], 1.0, 0.1 * w),
            high_membership(frame["wear"], 220, 20 * w),
        ])

    def scores(self, frame):
        return self.activations(frame).max(axis=1)

    def diagnose(self, frame):
        activations = self.activations(frame)[0]
        names = ["散热风险", "功率风险", "过载风险", "磨损风险"]
        score = float(activations.max())
        trace = ["低隶属度=1−高隶属度；AND=min、OR=max；四条风险规则取 max"]
        trace.extend(f"{name}激活程度={value:.6f}" for name, value in zip(names, activations))
        trace.append(f"宽度系数={self.width:g}，最终风险={score:.6f}，阈值={self.threshold:.2f}")
        reasons = [f"主要风险：{names[int(activations.argmax())]}（风险提示，不是已确认故障类别）"]
        return dict(method="fuzzy", is_failure=score >= self.threshold, score=score,
                    score_kind="模糊风险分数（非概率）", reasons=reasons, trace=trace)


class HybridInference:
    def __init__(self, bayes, fuzzy, weight=0.5, threshold=0.5):
        self.bayes, self.fuzzy = bayes, fuzzy
        self.weight, self.threshold = weight, threshold
        self.rules = RuleEngine()

    def combine(self, rules, bayes, fuzzy):
        blend = self.weight * np.asarray(bayes) + (1 - self.weight) * np.asarray(fuzzy)
        return np.where(np.asarray(rules) > 0, 1.0, blend)

    def scores(self, frame):
        return self.combine(self.rules.scores(frame), self.bayes.scores(frame), self.fuzzy.scores(frame))

    def diagnose(self, frame):
        rule = self.rules.diagnose(frame.iloc[0].to_dict())
        b, f = self.bayes.diagnose(frame), self.fuzzy.diagnose(frame)
        score = float(self.combine([rule["score"]], [b["score"]], [f["score"]])[0])
        if rule["is_failure"]:
            reasons, trace = rule["reasons"], ["命中确定性故障规则，直接判定故障", *rule["trace"]]
        else:
            reasons = [*b["reasons"], *f["reasons"]]
            trace = ["未命中确定性故障规则，进入不确定性融合分支",
                     f"融合={self.weight:g}×{b['score']:.6f}+{1-self.weight:g}×{f['score']:.6f}={score:.6f}",
                     *["贝叶斯：" + step for step in b["trace"]],
                     *["模糊：" + step for step in f["trace"]]]
        trace.append(f"混合判定阈值={self.threshold:.2f}")
        return dict(method="hybrid", is_failure=score >= self.threshold, score=score,
                    score_kind="规则门控后的混合分数（非概率）", reasons=reasons, trace=trace)
