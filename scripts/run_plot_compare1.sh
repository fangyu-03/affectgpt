#!/bin/bash
# compare1：Baseline vs 方向一 (LoRA-ESC)，y=x 散点对比图
# 样式同 compare2：绿=LoRA更好，红=Baseline更好
# 用法：conda activate Affectgpt && bash scripts/run_plot_compare1.sh
cd "$(dirname "$0")/.."

BASELINE="emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz_20250110100"
DIRECTION1="emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus_20260226151"

python scripts/plot_scatter_baseline_vs_finegrained.py \
  --baseline_dir "$BASELINE" \
  --finegrained_dir "$DIRECTION1" \
  --baseline_label "Baseline (AffectGPT)" \
  --finegrained_label "Direction1 (LoRA-ESC)" \
  --save output/compare1.png
