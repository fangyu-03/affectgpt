#!/bin/bash
# 方向二 (LoRA-MEF) 可视化：
# 1. compare4.png - Baseline vs 方向二 XY 对比（横轴=Baseline WF，纵轴=LoRA WF）
# 2. compare4_direction2.png - 方向二单独散点图（难度 vs WF，好/坏）
# 用法：conda activate Affectgpt && bash scripts/run_plot_compare4_direction2.sh
cd "$(dirname "$0")/.."

BASELINE="emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz_20250110100"
DIRECTION1="emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus_20260226151"
DIRECTION2="emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2"

# 1. XY 对比：Baseline vs 方向二 -> output/compare4.png
python scripts/plot_scatter_baseline_vs_finegrained.py \
  --baseline_dir "$BASELINE" \
  --finegrained_dir "$DIRECTION2" \
  --baseline_label "Baseline (AffectGPT)" \
  --finegrained_label "方向二 (LoRA-MEF)" \
  --save output/compare4.png

# 2. 方向二单独散点图 -> output/compare4_direction2.png
python scripts/plot_scatter_two_models.py \
  --baseline_dir "$BASELINE" \
  --direction1_dir "$DIRECTION1" \
  --direction2_dir "$DIRECTION2" \
  --save_dir output \
  --name compare4 \
  --direction2_label "方向二 (LoRA-MEF)"
