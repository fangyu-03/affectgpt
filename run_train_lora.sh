#!/bin/bash
# LoRA 微调训练脚本
# 用法：
#   1. 修改 CKPT3 为你的原生 best checkpoint 路径（.pth 文件）
#   2. 运行：bash run_train_lora.sh
# 或用命令行覆盖：--options "model.ckpt_3=你的路径"

# 原生 checkpoint 路径（你当前目录下的子目录 + 任意 epoch）
CKPT3="output/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz_20250110100/checkpoint_000060_loss_0.480.pth"

# 训练输出：output/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora/
# LoRA 推理时用该目录下的 checkpoint，结果会保存到 output/results-{dataset}/emercoarse_..._lora/

export CUDA_VISIBLE_DEVICES=0

python train.py \
  --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora.yaml \
  --options "model.ckpt_3=${CKPT3}"
