#!/bin/bash
# 删除已推理的结果脚本

echo "========== 删除已推理结果 =========="
echo ""

# 检查是否存在推理结果
if [ -d "output/results-meld" ] || [ -d "output/results-iemocapfour" ] || [ -d "output/results-cmumosi" ]; then
    echo "找到以下推理结果目录："
    ls -d output/results-* 2>/dev/null
    echo ""
    read -p "确认删除所有推理结果？(y/n): " confirm
    
    if [ "$confirm" = "y" ] || [ "$confirm" = "Y" ]; then
        echo "正在删除..."
        rm -rf output/results-*
        echo "✅ 删除完成！"
    else
        echo "❌ 已取消删除"
    fi
else
    echo "未找到推理结果目录"
fi

echo ""
echo "========== 完成 =========="
