# CCF-B 论文路线图：基于改进 LoRA 的开放词汇多模态情感识别

## 一、整体流程（5 步）

| 阶段 | 内容 | 产出 |
|------|------|------|
| **1** | MercaptionPlus + MELD 训练与评估 | 闭集 MER-UniBench 对比表（证明 MultiLoRA 基线） |
| **2** | LoRA 创新（LoRA-LAS）+ 开放词汇训练 | MercaptionPlus + OVMERD(Plus) 联合训练，支持 r=4/8/16 消融 |
| **3** | 多数据集推理 | 在 MELD / IEMOCAP / OVMERD+ 等上生成 .npz |
| **4** | 开放词汇评估表 | Precision / Recall / WF，与 SECap、Qwen-Audio、SALMONN 等对比 |
| **5** | EmoPrefer 偏好评估/优化 | 用 EmoPrefer-Data 做偏好一致率或 DPO 微调，作为加分项 |

---

## 二、阶段 1：MercaptionPlus + MELD 评估（你当前在做）

- **训练**：`train_configs/emercoarse_..._lora_multilora.yaml`（mercaptionplus + meld）
- **推理**：`inference_hybird.py --dataset=inferenceData`
- **评估**：`evaluation-scoreonly.py --save_table output/mer_unibench_multilora.csv --unibench --multilora_model <时间戳> --multilora_label " (mercaptionplus+meld)"`
- **目标**：得到「AffectGPT (原生) / AffectGPT+LoRA / AffectGPT+MultiLoRA」三行、9 数据集列，作为闭集泛化表格。

---

## 三、阶段 2：LoRA 创新（LoRA-LAS）与开放词汇训练

### 3.1 创新点命名与含义

- **LoRA-LAS**（Low-Rank Adaptation with **L**ayer-wise **A**lpha **S**caling）：对高层（后 1/3 层）施加 LoRA，并对这些层使用更大 `lora_alpha`，使开放词汇情感生成更依赖高层语义，同时控制参数量。
- **秩 (r) 消融**：固定 LoRA-LAS 结构，分别取 **r=4, r=8, r=16** 训练三版，表格中报告 Precision / Recall / WF，证明「秩越大效果越好但存在边际收益」。

### 3.2 实现与配置（本仓库已支持/将支持）

- **use_hierarchical_lora: True** + **lora_select_ratio: 0.33**：仅后 1/3 层 LoRA（即 LoRA-LAS 的「局部」部分）。
- **lora_alpha**：可选 32（与现有一致）或 64（LoRA-LAS 强调高层时使用）。
- **lora_r**：在 yaml 中设为 **4 / 8 / 16**，分别训练三个 checkpoint，用于表 2 的 r=4/8/16 三行。

开放词汇训练配置（示例）：

- 配置名：`train_configs/emercoarse_..._lora_mercaptionplus_ovmerdplus.yaml`（已存在）
- 数据集：**mercaptionplus**（hybird）+ **ovmerdplus**（ovlabel）
- 为做表 2，需跑三份训练（仅改 `lora_r`）：
  - `lora_r: 4`  → 输出目录带 `_r4` 或单独时间戳
  - `lora_r: 8`  → 同上
  - `lora_r: 16` → 同上

### 3.3 训练命令示例

```bash
# r=4
python train.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus.yaml --options model.lora_r=4

# r=8
python train.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus.yaml --options model.lora_r=8

# r=16（默认）
python train.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus.yaml
```

保存好每个 run 的 **时间戳目录名**，用于阶段 3、4 的推理与评估。

---

## 四、阶段 3：其他数据集上推理

- 对上述每个 **r=4 / r=8 / r=16** 的 checkpoint（以及若有「无 LoRA-LAS」的 AffectGPT 基线），在 **OVMERD+** 及需要的其他数据集上跑推理：
  ```bash
  python inference_hybird.py --cfg-path <对应 yaml> --dataset=inferenceData
  ```
- 若只做开放词汇表 2，可只跑 **OVMERDPlus**：
  ```bash
  python inference_hybird.py --cfg-path ... --dataset=OVMERDPlus
  ```
- 确保 `output/results-ovmerdplus/<各模型目录>/` 下存在 `.npz`（及需要的 `-openset.npz`）。

---

## 五、阶段 4：评估表（证明有效性 + 秩的影响 + 泛化性）

### 5.1 表 2 目标格式（与附图一致）

| 模型 | 模态 | Precision | Recall | WF |
|------|------|-----------|--------|-----|
| SECap | A T | 54.52 | 39.37 | 45.72 |
| Qwen-Audio | A T | 52.44 | 41.43 | 46.29 |
| SALMONN | A T | 50.20 | 45.92 | 47.96 |
| AffectGPT(r=8) | A T | … | … | … |
| AffectGPT(r=16) | A T | … | … | … |
| AffectGPT+LoRA-LAS(r=4) | A T | … | … | … |
| AffectGPT+LoRA-LAS(r=8) | A T | **…** | **…** | **…** |
| AffectGPT+LoRA-LAS(r=16) | A T | **…** | **…** | **…** |

- **WF**：与现有代码中开放词汇的 **Fs**（或 weighted F）一致；若你处 WF 定义为 2*P*R/(P+R)，可在评估脚本里统一命名。
- **Precision / Recall**：本仓库在 OV-MERD+ 上已有 `wheel_metric_calculation` → `calculate_ov_zeroshot` 返回 (fscore, precision, recall)，可直接用。

### 5.2 本仓库出表方式

- 对 **OVMERD+**，每个模型目录跑一次 `main_zeroshot_scores`（或现有 unibench 流程中 OV-MERD+ 列），即可得到该模型的 Precision、Recall、Fs。
- 脚本 `scripts/run_ov_table_for_paper.py`（见下）将汇总：  
  - 你提供的「模型显示名 → 结果目录」列表，以及  
  - 可选：SECap / Qwen-Audio / SALMONN 的固定数值（你从原文或自己跑 EmoPrefer 得到），  
  输出一张 CSV（模型, Precision, Recall, WF），便于贴入论文表 2。

### 5.3 对比基线（SECap / Qwen-Audio / SALMONN）

- 表中前三行来自参考文献或 EmoPrefer 的评测结果（同一 OV 任务、同一指标）。
- 若你用 EmoPrefer 跑出这些模型的 OV 结果，可填同一张表；否则从原论文表 2 摘录，并在论文中说明数据来源。

---

## 六、阶段 5：EmoPrefer 评估优化

- **路径**：`/data2/zxd/AffectGPT/AffectGPT/AffectGPT/EmoPrefer`
- **用途**：  
  - **评估**：用 EmoPrefer-Data 的 574 对偏好，让 AffectGPT（或 AffectGPT+LoRA-LAS）对每条生成「a1 / a2 / same」，计算与 GT 一致率，作为「偏好对齐」指标。  
  - **优化**（可选）：用 EmoPrefer-Data 做 DPO 微调，再在 OV-MERD+ 上评估，证明「偏好优化后开放词汇指标不降或提升」。
- **集成方式**：  
  - **方案 A**：在 EmoPrefer 的 `utils/` 下增加 **AffectGPT 封装**（读入 audio/video 路径 + prompt，调用本仓库 `inference_hybird` 或 Chat 接口，返回模型输出字符串），在 `main_dpo_batch.py` 中增加 `--model=affectgpt`，与 qwen25omni 等并列，直接跑偏好选择与一致率。  
  - **方案 B**：单独写脚本，读取 `EmoPrefer/dataset/preference_emoprefer.csv`，用本仓库对每条 (name, a1, a2) 做推理（prompt：选 a1/a2/same），统计与 GT preference 的一致率，不依赖 EmoPrefer 的 DPO 代码，仅作「偏好对齐评估」。
- **数据**：EmoPrefer-Data 574 对；EmoPrefer-Data-V2 2096 对。视频/音频需与 MER2025 或本仓库路径对齐。

---

## 七、创新点汇总（供论文书写）

1. **LoRA-LAS**：层间 Alpha 缩放 / 高层局部 LoRA，面向开放词汇情感生成的高层语义适配，并做 r=4/8/16 消融。  
2. **双数据训练、多数据评估**：MercaptionPlus + MELD（闭集）与 MercaptionPlus + OVMERD(Plus)（开放词汇）分别训练，在 MER-UniBench 与 OV-MERD+ 上统一评估，证明泛化。  
3. **与 SECap / Qwen-Audio / SALMONN 对比**：在相同 OV 设定下对比 Precision / Recall / WF，证明 LoRA 的泛化性与效果。  
4. **EmoPrefer**：引入情感偏好数据做评估或 DPO，体现「人类情感偏好对齐」。

---

## 八、建议写作顺序

1. 先完成阶段 1 的 MultiLoRA（mercaptionplus+meld）表格，确保三行、9 列无误。  
2. 实现并固定 LoRA-LAS 配置，跑 r=4/8/16 三组开放词汇训练（阶段 2）。  
3. 对三组 + 基线做 OVMERD+ 推理与评估，填表 2（阶段 3、4）。  
4. 再补 SECap / Qwen-Audio / SALMONN 的数值与 EmoPrefer 实验（阶段 5）。  
5. 最后整理方法描述、实验设置、表 2 与 MER-UniBench 表、以及 EmoPrefer 结果，成稿 CCF-B。

---

## 九、本仓库已提供的文件

- `train_configs/emercoarse_..._lora_multilora.yaml`：MercaptionPlus + MELD。  
- `train_configs/emercoarse_..._lora_mercaptionplus_ovmerdplus.yaml`：MercaptionPlus + OVMERDPlus（开放词汇），支持通过 `--options model.lora_r=4/8/16` 做秩消融。  
- `my_affectgpt/evaluation/wheel.py`：`func_get_name2reason`、`wheel_metric_calculation`（Precision / Recall / Fs）。  
- `evaluation-scoreonly.py`：`calculate_ov_zeroshot` 返回 (fscore, precision, recall)，对应表 2 的 WF / Precision / Recall。  
- 下文将添加：**LoRA-LAS 开关与 lora_alpha 配置**、**OV 表 2 汇总脚本** 的说明或脚本路径。
