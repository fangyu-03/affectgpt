#!/bin/bash
# 分析 LoRA 在难样本/特定类别上是否更优
cd "$(dirname "$0")/.."

python scripts/analyze_lora_by_difficulty_and_category.py \
  --baseline_dir emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz_20250110100 \
  --lora_dir emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus_20260226151 \
  --save_dir output
