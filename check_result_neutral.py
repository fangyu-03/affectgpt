#!/usr/bin/env python3
"""
检查推理结果 npz 中占位标签 (neutral) 的比例。
若大量样本因 face 格式异常被跳过，会写入 'neutral' 占位，可用此脚本检测。
用法：
  python check_result_neutral.py output/results-ovmerdplus/emercoarse_xxx/checkpoint_000030_loss_0.266.npz
  或指定目录检查该目录下所有 npz
"""
import argparse
import os
import numpy as np


def check_npz(path: str):
    npz = np.load(path, allow_pickle=True)
    name2reason = npz["name2reason"].tolist()
    total = len(name2reason)
    if total == 0:
        print(f"  {path}: 0 样本")
        return
    neutral_count = sum(
        1
        for v in name2reason.values()
        if str(v).strip().lower() == "neutral"
    )
    pct = 100 * neutral_count / total
    print(f"  {path}")
    print(f"    总样本: {total} | neutral 占位: {neutral_count} ({pct:.1f}%) | 有效推理: {total - neutral_count}")
    if pct > 50:
        print(f"    ⚠ 超过一半为占位，可能大量 face 异常被跳过")


def main():
    parser = argparse.ArgumentParser(description="检查 npz 中 neutral 占位比例")
    parser.add_argument("path", help="npz 文件路径或目录")
    args = parser.parse_args()
    p = args.path
    if os.path.isfile(p) and p.endswith(".npz"):
        check_npz(p)
    elif os.path.isdir(p):
        for f in sorted(os.listdir(p)):
            if f.endswith(".npz"):
                check_npz(os.path.join(p, f))
    else:
        print(f"无效路径: {p}")


if __name__ == "__main__":
    main()
