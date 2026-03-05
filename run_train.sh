#!/bin/bash

# AffectGPT 训练脚本
# 使用方法: bash run_train.sh

# 设置 GPU
export CUDA_VISIBLE_DEVICES=0

# 设置配置文件
CFG_PATH="train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz.yaml"

# 开始训练
echo "========== 开始训练 =========="
python -u train.py \
  --cfg-path=${CFG_PATH}

echo "========== 训练完成 =========="

