#!/bin/bash
# 修复 huggingface-hub 版本脚本
# 将 huggingface-hub 降级到兼容版本 (>=0.34.0,<1.0)

echo "当前 huggingface-hub 版本："
pip show huggingface-hub | grep Version

echo ""
echo "正在降级 huggingface-hub 到 0.36.2 (兼容 transformers 4.49.0，满足 >=0.34.0,<1.0)..."
pip install "huggingface-hub==0.36.2" --force-reinstall --no-deps --user

echo ""
echo "验证安装："
pip show huggingface-hub | grep Version

echo ""
echo "测试 transformers 导入："
python -c "from transformers import AutoTokenizer; print('✓ Transformers 导入成功')" 2>&1

echo ""
echo "完成！如果还有问题，请检查错误信息。"
