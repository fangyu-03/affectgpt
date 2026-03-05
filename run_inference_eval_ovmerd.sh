#!/bin/bash
# 训练完成后：在 OVMERD(Plus) 上推理 + 评估
# 使用前：把下面的 <时间戳> 换成你 output/ 下实际的时间戳目录名（例如 20260226150）

set -e
cd "$(dirname "$0")"

CFG="train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus.yaml"
# 在 output/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus/ 下看到的带日期目录名
TIMESTAMP="<时间戳>"
MODEL_DIR="emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus_${TIMESTAMP}"

echo "========== 1. 推理（仅 OVMERDPlus，生成 .npz）=========="
# 不指定 ckpt_name 时会自动选 output/ 下 checkpoint 数量最多的目录；若需指定某一时间戳：
# python inference_hybird.py --cfg-path "$CFG" --dataset=OVMERDPlus --options inference.ckpt_name="$MODEL_DIR"
python inference_hybird.py --cfg-path "$CFG" --dataset=OVMERDPlus

echo ""
echo "========== 2. 评估（仅 OVMERD，读 .npz 算指标）=========="
python evaluation-scoreonly.py \
  --save_table output/mer_ovmerd_lora_mercaptionplus_ovmerdplus.csv \
  --datasets ovmerdplus \
  --multilora_model "$MODEL_DIR" \
  --multilora_label " (mercaptionplus+ovmerd)"

echo ""
echo "结果已保存到: output/mer_ovmerd_lora_mercaptionplus_ovmerdplus.csv"
