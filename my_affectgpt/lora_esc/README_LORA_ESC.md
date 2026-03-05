# 方向一：情绪标签感知的对比型 LoRA (LoRA-ESC)

本目录为 **方向一** 的独立实现，便于识别与维护。  
训练数据：**mercaptionplus**；评估：**ovmerd**。不修改现有库版本与其余代码，仅在此目录内新增与接入说明。

---

## 1. PEFT 安装与放置

- **推荐**：PEFT 为 Hugging Face 的 Python 库，通过当前环境安装即可，无需下载到项目目录：
  ```bash
  pip install peft
  ```
  项目已使用 PEFT 做 LoRA（如 `affectgpt.py` 中的 `get_peft_model`），只要环境中已安装即可。

- **若需将 PEFT 源码放在项目内**（例如离线或固定版本）：
  - 在项目根目录下新建目录，例如：`third_party/` 或 `vendor/`
  - 克隆到当前项目目录下：
    ```bash
    cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT
    mkdir -p third_party
    git clone https://github.com/huggingface/peft third_party/peft
    pip install -e third_party/peft
    ```
  - 或仅把 `third_party/peft` 加入 `PYTHONPATH`：
    ```bash
    export PYTHONPATH="/data2/zxd/AffectGPT/AffectGPT/AffectGPT/third_party/peft:$PYTHONPATH"
    ```
  建议优先使用 `pip install peft`，无需改项目目录结构。

---

## 2. 情感词典与相似度矩阵

- 从情感词典（HowNet / 知网情感词典等）预计算「情绪标签 → 语义相似度矩阵」。
- 矩阵保存为 JSON，默认路径：`my_affectgpt/lora_esc/data/emotion_similarity_matrix.json`。
- 可通过环境变量指定目录：`export LORA_ESC_DATA_DIR=/path/to/your/data`

**JSON 格式**（二选一）：

- 方式一：直接写 `labels` + `matrix`（N×N，与 labels 顺序一致）：
  ```json
  {
    "labels": ["欣慰", "狂喜", "悲伤", "委屈", "中性", ...],
    "matrix": [[1.0, 0.6, 0.1, ...], [0.6, 1.0, ...], ...]
  }
  ```
- 方式二：`labels` + `pairwise`（键为 "标签1-标签2"，值为相似度 0~1）：
  ```json
  {
    "labels": ["欣慰", "狂喜", "悲伤", ...],
    "pairwise": {"欣慰-狂喜": 0.6, "欣慰-悲伤": 0.1, ...}
  }
  ```

示例文件：`data/emotion_similarity_matrix.example.json`，可复制为 `emotion_similarity_matrix.json` 后按 HowNet/知网 结果替换。

**无词典时**：可用占位矩阵（同标签=1，不同=0），见下方「训练循环集成」中的 `build_placeholder_similarity_matrix`。

---

## 3. 对比损失（LoRA-ESC）

- 文件：`emotion_semantic_contrastive_loss.py`
- 行为：
  - **高相似度**（近义，如「欣慰-狂喜」）：特征在空间中**远离**，便于区分细粒度情绪。
  - **低相似度**：特征**靠近**，保持核心情绪分类稳定。
- 与现有 CE 损失**叠加**使用，训练时只优化 LoRA 参数，主模型冻结（与当前 PEFT 用法一致）。

---

## 4. 训练循环集成（已完成）

已接入：`BaseTask.train_step` 在配置启用时自动叠加 LoRA-ESC 对比损失；AffectGPT `forward` 返回 `emotion_embeddings`（multi 路 mean）；batch 中带 `ovlabel`（来自数据集 annotation）。

**启用方式**：在训练配置的 `run` 下增加（或取消注释）：

```yaml
run:
  use_lora_esc: True
  lora_esc_weight: 0.1   # 对比损失权重，可调
```

例如使用 `train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus.yaml` 时，将该文件末尾的 `# use_lora_esc: True` 与 `# lora_esc_weight: 0.1` 取消注释即可。训练时使用带 ovlabel 的数据集（如 mercaptionplus）即可自动使用对比损失。

---

## 5. 文件一览（方向一专用，便于识别）

| 文件 | 说明 |
|------|------|
| `my_affectgpt/lora_esc/__init__.py` | 导出相似度矩阵与对比损失接口 |
| `my_affectgpt/lora_esc/emotion_similarity_matrix.py` | 从 JSON 加载/占位构建情绪相似度矩阵 |
| `my_affectgpt/lora_esc/emotion_semantic_contrastive_loss.py` | 情绪语义对比损失实现 |
| `my_affectgpt/lora_esc/data/emotion_similarity_matrix.example.json` | 示例矩阵，可复制为正式 JSON 并用 HowNet/知网 结果替换 |
| `my_affectgpt/lora_esc/README_LORA_ESC.md` | 本说明（PEFT、词典、损失、集成步骤） |

按上述步骤即可完成「仅改损失 + 适配策略、几行代码」的方向一接入，且与 LoRA-LAS 等方案无重叠。
