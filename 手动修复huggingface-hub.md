# 手动修复 huggingface-hub 版本

## ✅ 已确认的问题

- **当前版本**: `huggingface-hub==1.3.5`
- **需要版本**: `huggingface-hub>=0.34.0,<1.0`（满足 transformers 4.49.0 的要求）
- **推荐版本**: `huggingface-hub==0.36.2`（最高兼容版本）

## 🚀 修复步骤

### 步骤1：激活你的 conda 环境

```bash
conda activate Affectgpt
```

### 步骤2：降级 huggingface-hub（仅修改这一个包）

```bash
pip install "huggingface-hub==0.36.2" --force-reinstall --no-deps
```

**说明**：
- `--force-reinstall`: 强制重新安装
- `--no-deps`: 不安装依赖（只修改这一个包，不影响其他环境）

### 步骤3：验证安装

```bash
# 检查版本
pip show huggingface-hub | grep Version

# 应该显示：Version: 0.36.2

# 测试 transformers 导入
python -c "from transformers import AutoTokenizer; print('✓ Transformers 导入成功')"
```

### 步骤4：重新运行推理

```bash
CUDA_VISIBLE_DEVICES=7 python -u inference_hybird.py \
  --zeroshot \
  --dataset='inferenceData' \
  --cfg-path=train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz.yaml \
  --options "inference.test_epochs=30-60" "inference.skip_epoch=5"
```

## 📝 完整命令（一键执行）

```bash
# 激活环境
conda activate Affectgpt

# 降级 huggingface-hub
pip install "huggingface-hub==0.36.2" --force-reinstall --no-deps

# 验证
pip show huggingface-hub | grep Version
python -c "from transformers import AutoTokenizer; print('OK')"
```

## ⚠️ 注意事项

1. **只修改这一个包**：使用 `--no-deps` 确保不影响其他依赖
2. **训练环境不受影响**：由于训练能跑通，说明其他版本都是匹配的
3. **如果遇到权限问题**：可能需要使用 `sudo` 或联系管理员

## 🔍 如果还有问题

如果降级后仍有问题，请检查：

1. **确认版本**：
   ```bash
   pip show huggingface-hub
   ```

2. **检查 transformers 版本要求**：
   ```bash
   python -c "import transformers; print(transformers.__version__)"
   ```

3. **查看完整错误信息**：运行推理脚本，查看具体错误
