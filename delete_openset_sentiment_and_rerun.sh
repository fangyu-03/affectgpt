#!/bin/bash
# 删除 LoRA 结果目录下的 *-openset.npz 和 *-sentiment.npz（保留 checkpoint_*.npz），然后重新跑 MER-UniBench 评估

set -e
cd "$(dirname "$0")"

LORA_MODEL="${1:-emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_20260221144}"
DATASETS="mer2023 mer2024 meld iemocapfour cmumosi cmumosei sims simsv2 ovmerdplus"

echo "删除各数据集下 ${LORA_MODEL} 的 *-openset.npz 与 *-sentiment.npz ..."
for ds in $DATASETS; do
  dir="output/results-${ds}/${LORA_MODEL}"
  if [ -d "$dir" ]; then
    deleted=0
    for f in "$dir"/*-openset.npz "$dir"/*-sentiment.npz; do
      [ -f "$f" ] && rm -v "$f" && deleted=1
    done
    [ "$deleted" = 0 ] && echo "  $dir: 无匹配文件"
  else
    echo "  跳过（目录不存在）: $dir"
  fi
done

echo ""
echo "重新跑 MER-UniBench 评估..."
python evaluation-scoreonly.py --unibench --save_table output/mer_unibench_comparison.csv --lora_model "$LORA_MODEL"
