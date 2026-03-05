#!/bin/bash
# 删除旧的推理结果脚本
# 用于删除使用旧 checkpoint 推理的结果，以便使用新的官方 checkpoint 重新推理

cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT

echo "========== 删除旧的推理结果 =========="
echo ""

# 查找所有 results-* 目录
results_dirs=$(ls -d output/results-* 2>/dev/null)

if [ -z "$results_dirs" ]; then
    echo "未找到推理结果目录"
    exit 0
fi

echo "找到以下推理结果目录："
echo "$results_dirs"
echo ""

# 显示每个目录的大小
echo "各目录大小："
for dir in $results_dirs; do
    if [ -d "$dir" ]; then
        size=$(du -sh "$dir" 2>/dev/null | cut -f1)
        echo "  $dir: $size"
    fi
done
echo ""

# 确认删除
read -p "确认删除所有推理结果？(y/n): " confirm

if [ "$confirm" = "y" ] || [ "$confirm" = "Y" ]; then
    echo ""
    echo "正在删除..."
    
    # 删除所有 results-* 目录
    for dir in $results_dirs; do
        if [ -d "$dir" ]; then
            echo "删除: $dir"
            rm -rf "$dir"
        fi
    done
    
    echo ""
    echo "✅ 删除完成！"
    echo ""
    echo "现在可以使用新的官方 checkpoint 重新运行推理："
    echo "CUDA_VISIBLE_DEVICES=7 python -u inference_hybird.py \\"
    echo "  --zeroshot \\"
    echo "  --dataset='inferenceData' \\"
    echo "  --cfg-path=train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz.yaml \\"
    echo "  --options \"inference.test_epochs=30-60\" \"inference.skip_epoch=5\""
else
    echo "❌ 已取消删除"
fi

echo ""
echo "========== 完成 =========="
