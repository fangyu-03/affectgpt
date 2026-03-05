"""
OVMERD+ 推理结果快速检查：是否“全部为同一预测（如 neutral）”，便于在评估前发现推理/LoRA 问题。

用法（在 AffectGPT 项目根目录执行）：
  python scripts/check_inference_ovmerd.py --result_dir output/results-ovmerdplus/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus_20260226151

若输出显示“所有预测均为同一值”，建议：
  1. 重新跑推理时留意终端：若每条样本都出现 “Warning: skip sample ... due to: ...” 且带 traceback，
     说明推理时每条都抛错，被兜底成了 neutral。根据 traceback 修（常见为 LoRA/ckpt 未正确加载或维度不匹配）。
  2. 只推理 1 条样本看完整报错：在 inference_hybird.py 主循环里临时加 “if ii == 1: break”，再跑一次推理，
     看第一个样本的完整异常堆栈。
  3. 确认 config 中 OVMERD+ 数据路径存在：dataset/dataset/ovmerdplus-process（相对项目根）。
"""
import os
import sys
import argparse
import glob
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)


def main():
    parser = argparse.ArgumentParser(description="检查 OVMERD+ 推理结果是否全为同一预测")
    parser.add_argument("--result_dir", type=str, required=True,
                        help="推理结果目录，如 output/results-ovmerdplus/xxx_20260226151")
    args = parser.parse_args()
    result_dir = os.path.join(ROOT, args.result_dir) if not os.path.isabs(args.result_dir) else args.result_dir
    if not os.path.isdir(result_dir):
        print(f"目录不存在: {result_dir}")
        sys.exit(1)

    # 找所有 checkpoint_*.npz（不含 -openset）
    reason_npzs = sorted(glob.glob(os.path.join(result_dir, "checkpoint_*.npz")))
    reason_npzs = [f for f in reason_npzs if "-openset" not in f and "-sentiment" not in f]
    if not reason_npzs:
        print(f"未找到 checkpoint_*.npz: {result_dir}")
        sys.exit(1)

    print(f"结果目录: {result_dir}")
    print(f"checkpoint 数量: {len(reason_npzs)}")
    # 只检查最后一个 epoch 的 reason 与 openset
    last_reason = reason_npzs[-1]
    base = last_reason[:-4]
    openset_npz = base + "-openset.npz"
    name2reason = np.load(last_reason, allow_pickle=True)["name2reason"].tolist()
    reasons = list(name2reason.values())
    unique_reasons = list(set(reasons))
    print(f"\n【原始 reason】文件: {os.path.basename(last_reason)}")
    print(f"  样本数: {len(name2reason)}")
    print(f"  不同 reason 数量: {len(unique_reasons)}")
    if len(unique_reasons) <= 5:
        print(f"  取值: {unique_reasons}")
    else:
        print(f"  前 5 个: {unique_reasons[:5]} ...")

    if os.path.exists(openset_npz):
        data = np.load(openset_npz, allow_pickle=True)
        items = data["fileitems"]
        unique_preds = np.unique(items)
        print(f"\n【openset 预测】文件: {os.path.basename(openset_npz)}")
        print(f"  不同预测数: {len(unique_preds)}")
        if len(unique_preds) <= 10:
            print(f"  取值: {unique_preds.tolist()}")
        else:
            print(f"  前 10 个: {unique_preds[:10].tolist()} ...")
        if len(unique_preds) == 1:
            print(f"\n>>> 所有预测均为同一值: '{unique_preds[0]}'，评估 P/R/WF 会全为 0。")
            print(">>> 建议按本脚本顶部说明排查：是否推理时每条都抛错被兜底为 neutral，或 LoRA/ckpt 未正确加载。")
    else:
        print(f"\n未找到 openset 文件: {openset_npz}（评估时会从 reason 自动生成或需 --no_debug 调 LLM）")

    # OVMERD+ 数据路径提示
    try:
        import config
        dd = config.DATA_DIR.get("OVMERDPlus", "dataset/dataset/ovmerdplus-process")
        abs_path = os.path.join(ROOT, dd) if not os.path.isabs(dd) else dd
        exists = "存在" if os.path.isdir(abs_path) else "不存在"
        print(f"\n【OVMERD+ 数据目录】config.DATA_DIR['OVMERDPlus'] = {dd}")
        print(f"  绝对路径: {os.path.abspath(abs_path)} ({exists})")
    except Exception:
        print("\n【OVMERD+ 数据目录】config 未配置或无法读取，默认应为: dataset/dataset/ovmerdplus-process（相对项目根）")


if __name__ == "__main__":
    main()
