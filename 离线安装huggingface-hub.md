# 离线安装 huggingface-hub 指南

## 为什么离线也需要 huggingface-hub？

即使离线，`transformers` 库在导入时也会检查 `huggingface-hub` 的版本，这是硬性依赖。但离线环境下，`huggingface-hub` 只是作为依赖存在，**不会触发网络下载**（因为模型已经本地下载好了）。

## 离线安装方法

### 方法1：从其他有网络的环境下载 whl 文件（推荐）

**步骤1：在有网络的环境中下载 whl 文件**

```bash
# 在有网络的环境中执行
pip download "huggingface-hub>=0.34.0,<1.0" -d ./packages

# 或者指定具体版本
pip download "huggingface-hub==0.99.0" -d ./packages
```

这会下载 `huggingface-hub` 及其依赖的 whl 文件到 `./packages` 目录。

**步骤2：将 whl 文件传输到离线环境**

使用 scp、U盘或其他方式将 `packages` 目录传输到离线服务器。

**步骤3：在离线环境中安装**

```bash
# 在离线环境中执行
pip install ./packages/huggingface_hub-*.whl --no-index --find-links ./packages
```

---

### 方法2：使用 conda 离线安装

**步骤1：在有网络的环境中创建离线包**

```bash
# 创建 conda 包
conda create --name temp_env python=3.10
conda activate temp_env
conda install -c conda-forge huggingface-hub=0.99.0 --download-only -p ./conda_packages
```

**步骤2：传输到离线环境并安装**

```bash
# 在离线环境中
conda install --offline -p ./conda_packages huggingface-hub
```

---

### 方法3：手动修改版本检查（不推荐，仅临时方案）

如果无法安装 `huggingface-hub`，可以临时修改 transformers 的版本检查：

**警告**：这会修改核心库代码，不推荐用于生产环境！

```python
# 修改文件：site-packages/transformers/utils/versions.py
# 找到 _compare_versions 函数，临时注释掉版本检查

# 或者设置环境变量跳过检查（如果 transformers 支持）
export TRANSFORMERS_OFFLINE=1
```

---

## 推荐方案

**最佳实践**：使用**方法1**，从有网络的环境下载 whl 文件，然后离线安装。

**具体操作**：

1. **在有网络的环境中**：
```bash
# 创建下载目录
mkdir -p /tmp/huggingface_hub_packages

# 下载 huggingface-hub 0.99.0 及其依赖
pip download "huggingface-hub==0.99.0" -d /tmp/huggingface_hub_packages

# 打包
cd /tmp
tar -czf huggingface_hub_packages.tar.gz huggingface_hub_packages/
```

2. **传输到离线服务器**（使用 scp 或其他方式）

3. **在离线服务器上安装**：
```bash
# 解压
tar -xzf huggingface_hub_packages.tar.gz

# 安装
pip install huggingface_hub_packages/huggingface_hub-*.whl --no-index --find-links huggingface_hub_packages/
```

---

## 验证安装

安装后验证：

```bash
python -c "import huggingface_hub; print(huggingface_hub.__version__)"
```

应该显示版本在 `0.34.0` 到 `0.99.x` 之间。

然后测试 transformers 导入：

```bash
python -c "from transformers import AutoTokenizer; print('OK')"
```

如果成功，说明问题已解决。

---

## 总结

- ✅ **离线也需要安装** `huggingface-hub`（作为依赖）
- ✅ **离线不会触发下载**（模型已本地存在）
- ✅ **推荐方法**：从有网络环境下载 whl 文件，然后离线安装
- ❌ **不推荐**：修改核心库代码
