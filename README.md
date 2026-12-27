# 局部软门控与工业设备故障诊断

AI4I 当前故障二分类和液压泵内泄漏三分类。仅用于课程实验，不能据此控制设备。

## 复现

在项目根目录使用 Python 3.12。建议使用独立虚拟环境，数据和模型在本机生成。首次下载液压压缩包约 73 MiB。只加载本机生成的 joblib 文件。

```shell
python -m pip install -r requirements.txt
python prepare.py
python run.py
python report.py
python verify.py
python hydraulic_check.py
python -m streamlit run app.py --server.address 127.0.0.1
```

旧基线可单独运行 python legacy/main.py experiment --data data/ai4i2020.csv --output baseline 。其单次留出数字不与新协议混用。
诊断页按记录匹配留出模型，默认 AI4I 第 4815 条及液压第 943 个周期，选择 0% 和 5% 可核查加工设备的临界记录，以及液压第 943 个周期的严重泄漏分级。模型分数不是校准后的故障概率。

## 协议与文件

- core.py 实现传感器特征、规则路径、混合评分。液压先对 FS1、PS1、EPS1 做 1 秒分段平均，提取周期均值、标准差、首尾三分之一均值差和 P95−P05，并增加六个 10 秒流量均值。使用训练折浅树提取规则。AI4I 使用 legacy 下的离散贝叶斯及模糊推理。
- run.py 按 AI4I 外五内三折或液压按冷却工况留组。液压内层按连续部件工况分组，外层冷却区段继续完整留出。内层拼接验证预测，外层分别评估。噪声标准差为训练通道标准差的 0%、1%、3%、5%。每档等权，非零档测试种子 500 至 504，搜索种子 42 至 44。不同搜索运行共享初始化候选 H。每轮 20 个候选，共 10 轮，重复项尝试重新采样一次，固定硬门控在规则全覆盖时可能对参数不敏感。
- M0 是固定风险参照，M1 至 M3 为规则、贝叶斯、模糊推理。M4 硬门控，M5 全局软门控，M6 局部随机搜索，M7 局部无约束遗传搜索，M8 局部受约束遗传搜索。除 M7 外，M4 至 M8 同时限制平均和最高噪声风险。无可行解回退 M0。
- results 下每折 csv.gz 保存行号（从零开始）、真值和预测，json 保存搜索记录，joblib 保存本地模型。report.py 导出 metrics、summary、search 和 offset 表。offset 只改变 AI4I 明确功率规则上限，保留原始辅助分支。verify.py 重放全部留出数据。reference 下的汇总表供对照，耗时因机器而异。
- 三分类 Recall 是严重泄漏召回率，Miss 为严重泄漏判为无泄漏的比例。结果仅代表受控工况。验证约束可能无法在留出工况保持。

## 液压修订对照

同一外层分组及 5% 噪声下，原版 M8 的严重泄漏召回为 9.96%，修订后为 67.80%，宏 F1 由 0.4787 升至 0.6967。旧版和修订版汇总见 reference。修订后的遗传与随机搜索在主实验只有一次预测差异，使用新噪声种子时固定局部门控的宏 F1 略高于两种搜索。结果支持采用稳健特征，尚未支持遗传算法在该任务中有稳定优势。三个冷却区段间的严重泄漏召回依然存在明显差异。

液压软门控可在轻微与严重规则距离相近、已判泄漏时重新分配两种泄漏等级的分数。遗传和随机搜索使用相同参数范围和预算。调节系数只用于液压软门控，AI4I 第三参数仍是二分类阈值。

补充复测使用冻结模型和新种子 900 至 904，不重新选参。对照试验的外层数据来自同一试验台。可使用下面命令复现旧预处理和中间版本。

```shell
python run.py HY --hydraulic-features raw --fixed-severity --leave-cooler-inner --output results/original
python run.py HY --hydraulic-features smooth --fixed-severity --leave-cooler-inner --output results/smooth
python hydraulic_check.py --original results/original
```

## 数据许可

原始数据未随仓库分发。数据均来自 UCI，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用。派生结果包含特征变换和模拟噪声。

- [AI4I 2020 Predictive Maintenance Dataset](https://doi.org/10.24432/C5HS5C)，2020。
- Helwig, Pignanelli & Schütze, [Condition monitoring of hydraulic systems](https://doi.org/10.24432/C5CW21)，2015。

