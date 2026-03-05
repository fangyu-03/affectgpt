#!/bin/bash
# 对比散点图：Baseline vs LoRA，证明 LoRA 在每样本上的优势
# 横轴=Baseline WF，纵轴=LoRA WF；点在对角线上方=LoRA更好
cd "$(dirname "$0")/.."

python scripts/plot_scatter_baseline_vs_finegrained.py \
  --baseline_dir emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz_20250110100 \
  --finegrained_dir emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus_20260226151 \
  --save output/compare4.png
