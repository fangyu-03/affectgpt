#!/bin/bash
# LoRA 推理脚本：用 LoRA checkpoint 在 MER-UniBench 各数据集上推理
# 结果保存到 output/results-{dataset}/emercoarse_xxx_lora_20260221144/
# 评估时使用：python evaluation-scoreonly.py --unibench --save_table output/mer_unibench_comparison.csv --lora_model emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_20260221144

export CUDA_VISIBLE_DEVICES=0

python inference_hybird.py \
  --zeroshot \
  --dataset='inferenceData' \
  --cfg-path=train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora.yaml
