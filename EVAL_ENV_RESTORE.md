# AffectGPT 环境复现（按作者声明版本）

作者声明的依赖（[README / 源码](https://github.com/zeroQiaoba/AffectGPT/tree/master/AffectGPT)）：

- **python** == 3.10  
- **pytorch** == 2.4.0  
- **CUDA** == 12.1  
- **transformers** == 4.49.0  
- **tokenizers** == 0.21.0  
- **vllm** == 0.6.1  

当前若出现 `torch.amp.GradScaler`、`torch.nn.attention` 或 transformers/vllm 相关报错，多半是 PyTorch 或 transformers 版本与上述不一致，请按下面步骤**统一改成作者版本**。

---

## 一、建议：新建环境再按顺序安装（最稳）

```bash
conda create -n Affectgpt python=3.10 -y
conda activate Affectgpt
```

### 1. 安装 PyTorch 2.4.0 + CUDA 12.1（必须先装）

```bash
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
```

### 2. 安装 transformers / tokenizers / vllm（作者版本）

```bash
pip install transformers==4.49.0 tokenizers==0.21.0
pip install vllm==0.6.1
```

### 3. 安装项目其余依赖

在项目根目录下，若有 `requirements.txt` 或其它依赖列表，再执行，例如：

```bash
pip install scipy tqdm pandas numpy pyyaml omegaconf  # 按项目实际缺什么补什么
```

---

## 二、在现有 Affectgpt 环境中对齐作者版本

若不想新建环境，在现有 `Affectgpt` 环境中**按顺序**执行（顺序不能反，且 vllm 可能会把 transformers 升级，所以最后要再锁一次 transformers）：

```bash
conda activate Affectgpt

# 1. 先统一到 PyTorch 2.4.0 + CUDA 12.1（必须最先）
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121

# 2. 安装作者指定的 transformers / tokenizers
pip install transformers==4.49.0 tokenizers==0.21.0

# 3. 安装 vllm（若它把 transformers 升级了，执行完第 4 步再锁回）
pip install vllm==0.6.1

# 4. 再次锁回 torch 和 transformers（避免被 vllm 依赖带偏）
pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install --force-reinstall transformers==4.49.0 tokenizers==0.21.0
```

若仍报 `Replicate`、`GradScaler`、`torch.nn.attention` 等，说明当前 transformers 仍不是 4.49.0，请执行 `pip show transformers` 查看版本，并再次执行上面的第 4 步。

---

## 三、验证版本

```bash
python -c "
import torch; print('torch', torch.__version__)
import transformers; print('transformers', transformers.__version__)
import tokenizers; print('tokenizers', tokenizers.__version__)
import vllm; print('vllm', vllm.__version__)
"
```

期望：torch 2.4.0，transformers 4.49.0，tokenizers 0.21.0，vllm 0.6.1。

---

## 四、依赖列表文件

项目下已添加 `requirements-affectgpt-author.txt`，内容为上述作者版本说明及安装顺序，可直接参考；PyTorch 需用上面 `--index-url` 命令安装，不要用该文件里的 pip 装 torch。
