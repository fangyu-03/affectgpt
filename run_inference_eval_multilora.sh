#!/bin/bash
# AffectGPT MultiLoRA（mercaptionplus + meld）训练完成后：推理 + 评估
# 使用前：把下面的 <时间戳> 换成你训练输出目录名，例如：
#   emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora_20260224192

set -e
cd "$(dirname "$0")"

# ========== 必改：训练得到的时间戳目录名 ==========
# 在 output/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora/ 下看到的带日期的目录名
TIMESTAMP="<时间戳>"

CFG="train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora.yaml"

echo "========== 1. 推理（生成 .npz）=========="
echo "若已推理过可跳过；脚本会跳过已存在的 .npz。"

# 方式 A：只推理 MELD（只评估 MELD 时用这个即可）
python inference_hybird.py --cfg-path "$CFG" --dataset=MELD

# 方式 B：推理 MER-UniBench 全部（MELD, IEMOCAPFour, CMUMOSI, CMUMOSEI, SIMS, SIMSv2, OVMERDPlus）
# python inference_hybird.py --cfg-path "$CFG" --dataset=inferenceData

# 若需指定某一轮 checkpoint（默认用最新时间戳下最后一轮）：
# python inference_hybird.py --cfg-path "$CFG" --dataset=MELD --options inference.ckpt_name=emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora_${TIMESTAMP}

echo ""
echo "========== 2. 评估（读 .npz 算指标，保存表格）=========="
python evaluation-scoreonly.py \
  --save_table output/multilora_mercaptionplus_meld.csv \
  --datasets meld \
  --multilora_model "$TIMESTAMP" \
  --multilora_label " (mercaptionplus+meld)"

echo ""
echo "结果已保存到: output/multilora_mercaptionplus_meld.csv"
