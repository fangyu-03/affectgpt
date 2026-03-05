#!/bin/bash
# compare2：Baseline vs 方向二 (LoRA-MEF)，y=x 散点对比图
# 样式：绿=LoRA更好，红=Baseline更好
# 用法：conda activate Affectgpt && bash scripts/run_plot_compare2.sh
cd "$(dirname "$0")/.."

BASELINE="emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz_20250110100"
DIRECTION2="emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2"

python scripts/plot_scatter_baseline_vs_finegrained.py \
  --baseline_dir "$BASELINE" \
  --finegrained_dir "$DIRECTION2" \
  --baseline_label "Baseline (AffectGPT)" \
  --finegrained_label "Direction2 (LoRA-MEF)" \
  --save output/compare2.png
