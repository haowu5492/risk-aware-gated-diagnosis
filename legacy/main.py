"""命令行入口：python main.py demo --udi 1 / python main.py experiment。"""
import argparse
import sys
from pathlib import Path

from data import FAULT_COLUMNS, RAW_COLUMNS, TARGET, features, load_data
from experiments import METHOD_NAMES, prepare, run_experiment

ROOT = Path(__file__).resolve().parent


def parser():
    result = argparse.ArgumentParser(description="工业加工设备智能故障诊断：规则、贝叶斯、模糊与混合推理")
    commands = result.add_subparsers(dest="command", required=True)
    for command, help_text in [("demo", "解释指定记录的诊断过程"), ("experiment", "运行完整实验并保存结果")]:
        sub = commands.add_parser(command, help=help_text)
        sub.add_argument("--data", type=Path, default=ROOT / "ai4i2020.csv", help="AI4I CSV 文件路径")
        if command == "demo":
            sub.add_argument("--udi", required=True, type=int, help="需要解释的样本 UDI 正整数")
        else:
            sub.add_argument("--output", type=Path, default=ROOT / "results", help="结果目录，同名结果文件会覆盖")
    return result


def show_demo(frame, udi):
    selected = frame.loc[frame["UDI"] == udi]
    if selected.empty:
        raise ValueError(f"样本编号 UDI={udi} 不存在，请使用数据文件中的 UDI。")
    print("拟合训练集并用验证集选择参数（与完整实验保持一致）……", flush=True)
    prepared = prepare(frame)
    x = features(selected)
    row = selected.iloc[0]
    print(f"\n样本 UDI={udi}；诊断只读取以下运行参数：")
    print("  逻辑变量 x 绑定为当前记录；编号仅用于查找和展示，不参与故障判断。")
    for name in RAW_COLUMNS:
        print(f"  {name}: {row[name]}")
    values = x.iloc[0]
    print(f"派生量：温差={values.temp_diff:.3f} K，功率={values.power:.3f} W，过载比={values.stress:.5f}")
    for method in ("rules", "bayes", "fuzzy_tuned", "hybrid"):
        model = prepared["models"][method]
        diagnosis = model.diagnose(x.iloc[0].to_dict()) if method == "rules" else model.diagnose(x)
        name = METHOD_NAMES[method]
        print(f"\n【{name}】{'故障' if diagnosis['is_failure'] else '未判为故障'}")
        print(f"  分数={diagnosis['score']:.6f}；含义：{diagnosis['score_kind']}")
        for reason in diagnosis["reasons"]:
            print("  原因：" + reason)
        for step in diagnosis["trace"]:
            print("  " + step)
    print("\n【真实标签核对：以下标签不参与本条记录的诊断输入】")
    print(f"  Machine failure={row[TARGET]}；" + "，".join(f"{name}={row[name]}" for name in FAULT_COLUMNS))
    split = next(name for name, indices in prepared["splits"].items() if selected.index[0] in frame.index[indices])
    print(f"  本条属于 {split} 集；演示不代表独立测试结果，正式指标见 experiment 输出。")
    if int(row[TARGET]) != int(any(int(row[name]) for name in FAULT_COLUMNS)):
        print("  注意：该条记录的总故障标签与子标签不一致，程序保留原值。")
    print("  随机故障没有可直接推断的规则；风险提示不等于已经确认故障子类型。")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        frame = load_data(args.data)
        if args.command == "demo":
            show_demo(frame, args.udi)
        else:
            comparison, _ = run_experiment(frame, args.data, args.output)
            print("\n测试集结果（故障类为正类）：")
            print(comparison[["method", "accuracy", "precision", "recall", "f1"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
            print(f"\n结果已保存到：{args.output.resolve()}")
        return 0
    except (ValueError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    # Windows 管道环境可能默认采用本地代码页；统一 CLI 输出，避免中文被错误解码。
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
