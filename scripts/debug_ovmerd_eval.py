#!/usr/bin/env python
"""
调试 OVMERD+ 评估全为 0 的问题：检查 name2gt 与 name2pred 的 key 是否匹配。
不依赖 scipy，可直接运行。
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import numpy as np
import pandas as pd
import config
from toolkit.utils.functions import string_to_list
from toolkit.utils.read_files import func_read_key_from_csv


def get_name2gt():
    """从 ovlabel.csv 构建 name2openset（与 OVMERDPlus_Dataset 一致）。"""
    ov_path = os.path.join(config.DATA_DIR["OVMERDPlus"], "ovlabel.csv")
    if not os.path.exists(ov_path):
        print(f"[ERROR] ovlabel.csv 不存在: {ov_path}")
        return {}
    df = pd.read_csv(ov_path)
    name2openset = {}
    for _, row in df.iterrows():
        name = row["name"]
        openset = string_to_list(row["openset"])
        if len(openset) == 0:
            openset = ["neutral"]
        name2openset[name] = ", ".join(openset)
    return name2openset


def get_name2pred_from_openset_npz(npz_path):
    """从 *-openset.npz 读取 name2pred（与 calculate_ov_zeroshot 一致）。"""
    data = np.load(npz_path, allow_pickle=True)
    filenames = data["filenames"]
    fileitems = data["fileitems"]
    name2pred = {}
    for (name, item) in zip(filenames, fileitems):
        name2pred[str(name)] = item if isinstance(item, str) else str(item)
    return name2pred


def main():
    model_dir = "emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2"
    input_dir = os.path.join(ROOT, "output", "results-ovmerdplus", model_dir)
    openset_npz = os.path.join(input_dir, "checkpoint_000060_loss_0.221-openset.npz")

    print("=" * 60)
    print("OVMERD+ 评估调试：检查 name2gt 与 name2pred 的 key 匹配")
    print("=" * 60)

    # 1. name2gt
    name2gt = get_name2gt()
    print(f"\n1. name2gt (来自 ovlabel.csv): {len(name2gt)} 条")
    if len(name2gt) > 0:
        sample_keys = list(name2gt.keys())[:3]
        print(f"   示例 key 类型: {type(sample_keys[0])}, 示例: {repr(sample_keys)}")
        print(f"   示例 value: {repr(name2gt[sample_keys[0]])}")

    # 2. 检查 subtitle 的 test names
    subtitle_csv = config.PATH_TO_TRANSCRIPTIONS["OVMERDPlus"]
    test_names = func_read_key_from_csv(subtitle_csv, "name")
    print(f"\n2. 测试集 (subtitle_eng.csv name 列): {len(test_names)} 条")
    if len(test_names) > 0:
        print(f"   示例: {repr(test_names[:3])}")

    # 3. name2pred from openset npz
    if not os.path.exists(openset_npz):
        print(f"\n[ERROR] openset npz 不存在: {openset_npz}")
        return
    name2pred = get_name2pred_from_openset_npz(openset_npz)
    print(f"\n3. name2pred (来自 openset npz): {len(name2pred)} 条")
    if len(name2pred) > 0:
        sample_keys = list(name2pred.keys())[:3]
        print(f"   示例 key 类型: {type(sample_keys[0])}, 示例: {repr(sample_keys)}")
        print(f"   示例 value: {repr(name2pred[sample_keys[0]])}")

    # 4. 交集
    process_names = [n for n in name2gt if n in name2pred]
    print(f"\n4. 交集 (name2gt ∩ name2pred): {len(process_names)} 条")
    if len(process_names) == 0:
        print("   [问题] 交集为空！评估会返回 0,0,0")
        # 进一步诊断
        gt_keys_set = set(name2gt.keys())
        pred_keys_set = set(name2pred.keys())
        in_gt_not_pred = gt_keys_set - pred_keys_set
        in_pred_not_gt = pred_keys_set - gt_keys_set
        print(f"   仅在 name2gt 中: {len(in_gt_not_pred)} 条")
        if len(in_gt_not_pred) > 0:
            print(f"      示例: {list(in_gt_not_pred)[:5]}")
        print(f"   仅在 name2pred 中: {len(in_pred_not_gt)} 条")
        if len(in_pred_not_gt) > 0:
            print(f"      示例: {list(in_pred_not_gt)[:5]}")
        # 检查类型
        gt_sample = next(iter(name2gt.keys()))
        pred_sample = next(iter(name2pred.keys()))
        print(f"\n   类型检查: gt key repr={repr(gt_sample)}, pred key repr={repr(pred_sample)}")
        print(f"   gt_sample == pred_sample (若同值): {gt_sample == pred_sample}")
        # 检查是否 name2pred 的 key 来自 test_names 而 name2gt 来自 ovlabel
        overlap_gt_test = gt_keys_set & set(test_names)
        overlap_pred_test = pred_keys_set & set(test_names)
        print(f"\n   name2gt ∩ test_names: {len(overlap_gt_test)}")
        print(f"   name2pred ∩ test_names: {len(overlap_pred_test)}")
    else:
        print("   交集非空，评估应能正常计算。")
        print(f"   前 3 条 GT vs Pred:")
        for n in process_names[:3]:
            print(f"     [{n}] gt={repr(name2gt[n])} | pred={repr(name2pred[n])}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
