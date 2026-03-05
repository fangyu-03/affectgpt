"""
生成论文表 2：开放词汇 OV-MERD+ 上 Precision / Recall / WF（Fs），便于与 SECap、Qwen-Audio、SALMONN 等对比。

用法（在 AffectGPT 项目根目录执行）：
  cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT
  python scripts/run_ov_table_for_paper.py --save output/table2_ov_mercaptionplus_ovmerd.csv

可选：--models "显示名1:目录名1,显示名2:目录名2,..."
  目录名为 output/results-ovmerdplus/ 下的子目录名（即各 checkpoint 跑完推理后的目录）。
  不指定则使用默认列表（需先跑出对应推理结果）。
"""
import os
import sys
import argparse
import pandas as pd

# 保证可导入 evaluation-scoreonly 所在目录
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation_scoreonly import main_zeroshot_scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", type=str, default="output/table2_ov.csv", help="输出 CSV 路径")
    parser.add_argument("--models", type=str, default="",
                        help="模型列表，格式：'显示名1:目录名1,显示名2:目录名2'；不指定则用默认")
    args = parser.parse_args()

    if args.models:
        model_list = [tuple(p.split(":", 1)) for p in args.models.split(",")]
    else:
        # 默认示例：请用 --models 传入你实际跑出的目录名，例如：
        # --models "AffectGPT(r=8):emercoarse_..._lz,AffectGPT(r=16):emercoarse_..._lz,AffectGPT+LoRA-LAS(r=4):xxx_r4_时间戳,AffectGPT+LoRA-LAS(r=8):xxx_r8_时间戳,AffectGPT+LoRA-LAS(r=16):xxx_r16_时间戳"
        model_list = [
            ("AffectGPT(r=16)", "emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz"),
            ("AffectGPT+LoRA(基线)", "emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora"),
        ]

    rows = []
    modality = "A T"
    for display_name, dirname in model_list:
        input_dir = os.path.join("output", "results-ovmerdplus", dirname.strip())
        if not os.path.isdir(input_dir):
            print("Skip (not found): %s -> %s" % (display_name, input_dir))
            rows.append({"模型": display_name, "模态": modality, "Precision": "", "Recall": "", "WF": ""})
            continue
        try:
            fscore, precision, recall = main_zeroshot_scores(input_dir, debug=True, inter_print=False)
            # 表 2 通常为百分制
            rows.append({
                "模型": display_name,
                "模态": modality,
                "Precision": round(precision * 100, 2),
                "Recall": round(recall * 100, 2),
                "WF": round(fscore * 100, 2),
            })
            print("%s: Precision=%.2f Recall=%.2f WF=%.2f" % (display_name, precision*100, recall*100, fscore*100))
        except Exception as e:
            print("Error for %s: %s" % (display_name, e))
            rows.append({"模型": display_name, "模态": modality, "Precision": "", "Recall": "", "WF": ""})

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    df.to_csv(args.save, index=False, encoding="utf-8-sig")
    print("Saved:", args.save)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
