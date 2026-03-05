# LoRA 基线实施说明

## 一、MER-UniBench 完整流程（checkpoint 不是最后一步）

```
训练 → checkpoint (.pth) → inference (.npz) → evaluation-scoreonly → MER-UniBench 对比表
```

- **checkpoint**：训练产物，供 inference 使用
- **inference**：用 checkpoint 在 MER-UniBench 9 个数据集上推理，生成 .npz
- **evaluation-scoreonly**：读 .npz 计算各数据集指标
- **MER-UniBench 对比表/图**：最终产出，汇总 9 个数据集的对比结果

---

## 二、评估结果保存位置

### 1. 推理结果（.npz 文件）

推理结果由 `inference_hybird.py` 保存，路径规则：

```
output/results-{dataset}/{ckpt3_name}/{epoch}.npz
```

- **base_root**：`inference.base_root`（如 `output/results`）
- **ckpt3_name**：checkpoint 目录名（如 `emercoarse_xxx_bestepoch`）
- **epoch**：checkpoint 文件名去掉 `.pth`，如 `checkpoint_000030`
- **dataset**：MER2023、OVMERDPlus、CMUMOSEI 等（小写）

示例：

```
output/results-mer2023/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz/checkpoint_000030.npz
output/results-ovmerdplus/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz/checkpoint_000030.npz
output/results-cmumosei/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz/checkpoint_000030.npz
```

### 2. 评估脚本（evaluation-scoreonly.py）

- **只读取**上述 .npz 文件计算 HIT/WAF/Fs 等指标
- **不保存**评估结果到文件，默认只打印到控制台
- 新增功能：使用 `--save_table` 可保存「原生 vs LoRA」对比表到 CSV

### 3. MER-UniBench 对比表（最终产出）

```bash
# MER-UniBench 9 数据集对比表（推荐）
python evaluation-scoreonly.py --unibench --save_table output/mer_unibench_comparison.csv

# 或简写（默认 unibench）
python evaluation-scoreonly.py --save_table output/mer_unibench_comparison.csv

# 自定义模型列表（显示名:目录名）
python evaluation-scoreonly.py --unibench --save_table output/mer_unibench.csv --models "AffectGPT (原生):emercoarse_xxx_lz,AffectGPT+LoRA:emercoarse_xxx_lora"

# 自定义数据集（非 MER-UniBench）
python evaluation-scoreonly.py --save_table output/compare.csv --datasets mer2023,ovmerdplus,cmumosei
```

MER-UniBench 输出列：`模型 | MER2023 | MER2024 | MELD | IEMOCAP | CMU-MOSI | CMU-MOSEI | SIMS | SIMSv2 | OV-MERD+ | 均值`

**注意**：若使用 MER2023/MER2024，需在 `config.py` 中取消 DATA_DIR 等相关配置的注释。

---

## 二、LoRA 微调现状与配置

### 当前已内置 LoRA

`my_affectgpt/models/affectgpt.py` 中已使用 **peft** 库对 LLM 做 LoRA 微调：

- 所有 LLM 层：`q_proj, k_proj, v_proj, o_proj, gate_proj, down_proj, up_proj`
- 默认 `lora_r=16`，`lora_alpha=32`，`lora_dropout=0.05`
- 通过 `frozen_llm=False` 控制 LoRA 是否可训练

### 配置方式

在训练配置 YAML（如 `train_configs/emercoarse_xxx.yaml`）中，通过 `model` 覆盖：

```yaml
model:
  lora_r: 16
  frozen_llm: False
  use_hierarchical_lora: False  # True=分层 LoRA，False=全局 LoRA 基线
  lora_select_ratio: 0.33       # 分层时取后 1/3 层
```

### LoRA 训练与评估流程（让 AffectGPT+LoRA 出现在对比表中）

1. **LoRA 训练**（使用 `train_configs/emercoarse_xxx_lora.yaml`）：
   ```bash
   # 修改 ckpt_3 为原生 best checkpoint 路径
   python train.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora.yaml
   ```
   输出目录：`output/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora/`

2. **LoRA 推理**：用 LoRA checkpoint 在各 MER-UniBench 数据集上跑 inference，结果保存到 `output/results-{dataset}/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora/`

3. **MER-UniBench 对比表**：
   ```bash
   python evaluation-scoreonly.py --unibench --save_table output/mer_unibench_comparison.csv
   ```
   AffectGPT (原生) 行保持不变，AffectGPT + LoRA (基线) 行会填入 LoRA 在各数据集上的得分。

### LoRA 基线流程（第三张图步骤）

1. **基线验证**：训练带 LoRA 的 AffectGPT，记录各数据集指标
2. **推理**：用 LoRA checkpoint 跑 `inference_hybird.py`，生成 `output/results-{dataset}/{modelname_lora}/` 下的 .npz
3. **评估**：`evaluation-scoreonly.py` 读 .npz 算指标
4. **对比表**：`--save_table output/baseline_comparison.csv` 生成原生 vs LoRA 表格

---

## 三、三种 LoRA 方案实现难度分析（48G 4090 + 离线）

| 方案 | 核心创新 | 实现难度 | 显存/依赖 | 推荐度 |
|------|----------|----------|-----------|--------|
| **方向 1：分层 LoRA** | 仅对「情绪相关层」做 LoRA，如 Whisper 声学层 + LLM 语义层 | ⭐ 较易 | 与全局 LoRA 相当，peft 可指定 target_modules | **推荐** |
| **方向 2：LoRA + 数据蒸馏** | 少量标注 + AffectGPT 伪标签蒸馏 | ⭐⭐ 中等 | 需伪标签生成流程、蒸馏 loss | 适合低资源 |
| **方向 3：多模态对齐 LoRA** | 音频/视频/文本分别 LoRA + 模态对齐损失 | ⭐⭐⭐ 较难 | 需设计新 loss、改动多 | 研究深度大 |

### 推荐：方向 1（分层 LoRA）

- 改动集中：只需在 `affectgpt.py` 中修改 `target_modules`，选择部分层（如后几层 LLM、情绪相关层）
- 离线友好：peft 已内置，无需额外依赖
- 显存友好：参数量小于全局 LoRA，48G 4090 足够
- 符合第三张图「定制化 LoRA（如分层 LoRA）」的落地步骤

---

## 四、分层 LoRA 实现要点（在现有代码基础上）

在 `affectgpt.py` 的 LoRA 配置处（约 109–117 行），将原来的「全部层」改为「仅部分层」：

```python
# 原：所有层
layer_num = len(self.llama_model.model.layers)
target_modules = ['model.layers.'+str(i)+'.'+ k for i in range(layer_num) for k in [...]]

# 分层：仅后 1/3 层（情绪相关语义）
layer_num = len(self.llama_model.model.layers)
select_layers = list(range(layer_num * 2 // 3, layer_num))  # 示例：后 1/3
target_modules = ['model.layers.'+str(i)+'.'+ k for i in select_layers for k in
                  ["self_attn.q_proj", "self_attn.v_proj", "mlp.gate_proj", "mlp.up_proj"]]
```

建议将「分层 LoRA」作为单独分支或配置项，通过 `use_hierarchical_lora=True/False` 或类似开关控制，不破坏原有全局 LoRA 逻辑。

---

## 五、快速检查清单

- [ ] 确认 `output/results-{dataset}/{modelname}/` 下已有 .npz
- [ ] 训练配置中 `frozen_llm: False` 且 `lora_r` 已设置
- [ ] LoRA checkpoint 推理结果放在 `output/results-{dataset}/{modelname_lora}/`
- [ ] 运行 `evaluation-scoreonly.py --save_table output/baseline_comparison.csv` 生成对比表
- [ ] 按第三张图步骤：基线 → 分层 LoRA 创新 → 消融/对比实验 → 评估强化 → 论文撰写
