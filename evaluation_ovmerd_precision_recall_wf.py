"""
OVMERD+ 评估：只输出 Precision、Recall、WF 三个指标。

【位置】项目根目录：AffectGPT/evaluation_ovmerd_precision_recall_wf.py

【指标含义】
- Precision：开放词汇情感预测与 GT 在 emotion wheel 上的平均 precision（重叠率）
- Recall：同上，recall
- WF：F1（2*P*R/(P+R)），即论文中的 Fs / Weighted F1

【依赖】
- 推理结果目录：output/results-ovmerdplus/<模型目录名>/ 下需有 checkpoint_*.npz 与 *-openset.npz
- 若缺少 *-openset.npz，需先运行一次 evaluation-scoreonly 时加载 LLM 生成，或使用本脚本 --debug=False（不推荐，占显存）
- OVMERD+ 数据路径（config）：DATA_DIR['OVMERDPlus'] = dataset/dataset/ovmerdplus-process（相对项目根），
  绝对路径示例：<项目根>/dataset/dataset/ovmerdplus-process；若评估前想自检推理结果，可运行 scripts/check_inference_ovmerd.py

【用法】
  cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT

  # 单模型，结果打印并保存 CSV
  python evaluation_ovmerd_precision_recall_wf.py \\
    --model_dir emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus_20260226150 \\
    --save output/ovmerdplus_precision_recall_wf.csv

  # 多模型对比（逗号分隔「显示名:目录名」）
  python evaluation_ovmerd_precision_recall_wf.py \\
    --models "基线:xxx_lz,LoRA:xxx_lora_20260226" \\
    --save output/ovmerdplus_precision_recall_wf.csv
"""
import os
import sys
import argparse
import importlib.util

# 项目根 = 本脚本所在目录
ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)

# 加载 evaluation-scoreonly（文件名含连字符，用 importlib）
_scoreonly_path = os.path.join(ROOT, "evaluation-scoreonly.py")
_spec = importlib.util.spec_from_file_location("evaluation_scoreonly", _scoreonly_path)
_scoreonly = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_scoreonly)
main_zeroshot_scores = _scoreonly.main_zeroshot_scores


def evaluate_one_model(model_dir: str, debug: bool = True, detail: bool = False):
    """
    对单个模型在 OVMERDPlus 上评估，返回 (precision, recall, wf)，均为 0~1。
    model_dir: output/results-ovmerdplus/ 下的子目录名。
    detail: True 时打印每个 checkpoint 的 P/R/WF，便于多 checkpoint 对比选优。
    """
    input_dir = os.path.join(ROOT, "output", "results-ovmerdplus", model_dir.strip())
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"结果目录不存在: {input_dir}")
    # main_zeroshot_scores 返回 (best_score1, best_score2, best_score3) = (fscore, precision, recall)
    wf, precision, recall = main_zeroshot_scores(
        input_dir, debug=debug, test_epochs="", inter_print=detail
    )
    return precision, recall, wf


def main():
    parser = argparse.ArgumentParser(
        description="OVMERD+ 评估：输出 Precision / Recall / WF 三列"
    )
    parser.add_argument(
        "--model_dir",
        type=str,
        default="",
        help="单模型时：output/results-ovmerdplus/ 下的目录名",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help='多模型：逗号分隔 "显示名:目录名"，如 "A:dir1,B:dir2"',
    )
    parser.add_argument(
        "--save",
        type=str,
        default="output/ovmerdplus_precision_recall_wf.csv",
        help="保存 CSV 路径（列：模型, Precision, Recall, WF）",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=True,
        help="True 时不加载 LLM，只读已有 .npz（默认 True）",
    )
    parser.add_argument(
        "--no_debug",
        action="store_true",
        help="加载 LLM；缺 *-openset.npz 时会自动生成（占显存）",
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="打印每个 checkpoint 的 P/R/WF，便于多 checkpoint 选优",
    )
    args = parser.parse_args()

    debug = args.debug and not args.no_debug

    if args.models:
        model_list = [tuple(p.split(":", 1)) for p in args.models.split(",")]
    elif args.model_dir:
        model_list = [("model", args.model_dir.strip())]
    else:
        print("请指定 --model_dir 或 --models")
        sys.exit(1)

    rows = []
    for display_name, dir_name in model_list:
        dir_name = dir_name.strip()
        try:
            precision, recall, wf = evaluate_one_model(dir_name, debug=debug, detail=args.detail)
            p_pct = round(precision * 100, 2)
            r_pct = round(recall * 100, 2)
            wf_pct = round(wf * 100, 2)
            rows.append(
                {"模型": display_name, "Precision": p_pct, "Recall": r_pct, "WF": wf_pct}
            )
            print(f"{display_name}: Precision={p_pct} Recall={r_pct} WF={wf_pct}")
        except Exception as e:
            print(f"{display_name} 评估失败: {e}")
            rows.append(
                {"模型": display_name, "Precision": "", "Recall": "", "WF": ""}
            )

    import pandas as pd

    df = pd.DataFrame(rows)
    save_path = args.save
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    df.to_csv(save_path, index=False, encoding="utf-8-sig")
    print(f"已保存: {save_path}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
