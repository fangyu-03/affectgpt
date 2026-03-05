#!/bin/bash

# AffectGPT 单样本推理脚本
# 使用方法: bash run_inference_sample.sh

# 设置 GPU
export CUDA_VISIBLE_DEVICES=0

# 设置配置文件
CFG_PATH="train_configs/mercaptionplus_outputhybird_bestsetup_bestfusion_frame_lz.yaml"

# 设置视频、音频和字幕路径
VIDEO_PATH="demo/sample_00000000.mp4"
AUDIO_PATH="demo/sample_00000000.wav"
SUBTITLE="I don't know! I, I, I don't have experience in this area."

# 单样本推理
echo "========== 开始单样本推理 =========="
python -u inference_sample.py \
  --zeroshot \
  --video_path=${VIDEO_PATH} \
  --audio_path=${AUDIO_PATH} \
  --subtitle="${SUBTITLE}" \
  --cfg-path=${CFG_PATH} \
  --options "inference.test_epoch=30"

echo "========== 推理完成 =========="

