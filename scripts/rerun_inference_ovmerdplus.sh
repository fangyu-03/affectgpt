#!/bin/bash
# 因 get_user_message 曾导致推理结果全为 neutral，本脚本删除 OVMERDPlus 的旧 npz 后重新跑推理。
# 训练 .pth 无需重训，只重跑推理即可。
set -e
cd "$(dirname "$0")/.."
ROOT="output/results-ovmerdplus/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus_20260226151"
echo "删除 OVMERDPlus 该 run 下所有 .npz（以便重新推理）..."
rm -f "$ROOT"/*.npz
echo "已删除。正在重新跑推理（OVMERDPlus 全量，无 --max_samples）..."
python inference_hybird.py \
  --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus.yaml \
  --dataset OVMERDPlus
echo "推理完成。可再跑评估脚本。"
