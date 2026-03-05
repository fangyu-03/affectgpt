# 方向二：可学习 gate_scale + 多 checkpoint 评估 — 操作说明

## 一、代码修改摘要

已完成以下修改：

1. **`my_affectgpt/models/affectgpt_mef.py`**
   - 新增可学习参数 `gate_scale`（初始值 0.1），替代固定 0.1
   - 训练时 `gate_scale` 会随梯度更新，并限制在 [0, 1] 范围

2. **`my_affectgpt/conversation/conversation_video.py`**
   - 推理时使用 `model.gate_scale` 施加门控残差

3. **`evaluation_ovmerd_precision_recall_wf.py`**
   - 新增 `--detail` 参数：打印每个 checkpoint 的 P/R/WF，便于选优

---

## 二、需要删除并重新执行的内容

### 1. 删除旧的训练 checkpoint（必须）

因新增 `gate_scale` 参数，**旧 checkpoint 不包含该参数**。若从旧 checkpoint 续训，`gate_scale` 会保持初始值 0.1 且不参与训练。

**建议：删除方向二训练输出目录，从头训练。**

```bash
# 删除方向二训练输出（含 checkpoint）
rm -rf output/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2/
```

### 2. 删除旧的推理结果（必须）

旧 npz 是用固定 0.1 或 dtype 修复前的模型生成的，需重新推理。

```bash
# 删除方向二推理结果
rm -rf output/results-ovmerdplus/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2/
```

---

## 三、重新执行流程

### Step 1：重新训练（方向二）

```bash
cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT
conda activate Affectgpt

python train.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2.yaml
```

训练完成后，checkpoint 会保存在：
`output/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2/<时间戳>/`

### Step 2：多 checkpoint 推理

在推理配置中设置 `test_epochs` 为范围（如 50–60），`skip_epoch` 控制采样间隔：

```bash
# 示例：对 epoch 50,55,60 做推理（需根据实际 checkpoint 调整范围）
python inference_hybird.py \
  --zeroshot \
  --dataset=OVMERDPlus \
  --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2.yaml \
  --options "inference.test_epochs=50-60" "inference.skip_epoch=5" \
  "inference.ckpt_root=output/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2/<你的时间戳目录>"
```

将 `<你的时间戳目录>` 替换为实际目录名（如 `emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2`）。

### Step 3：多 checkpoint 评估

```bash
# 打印每个 checkpoint 的 P/R/WF，并输出最佳结果
python evaluation_ovmerd_precision_recall_wf.py \
  --model_dir emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2 \
  --save output/ovmerdplus_precision_recall_wf2.csv \
  --detail
```

`--detail` 会打印每个 checkpoint 的 Precision/Recall/WF，脚本会自动选取 WF 最高的 checkpoint 作为最终结果。

---

## 四、可选：仅评估不重训

若暂时不想重训，只想用**多 checkpoint 评估**现有结果：

1. **不要删除**训练 checkpoint
2. **删除**旧推理结果：`rm -rf output/results-ovmerdplus/emercoarse_..._ovmerdplus2/`
3. 对多个 checkpoint 重新推理（Step 2）
4. 运行评估并加 `--detail`（Step 3）

此时 `gate_scale` 会保持 0.1（旧 checkpoint 无此参数），但可对比不同 epoch 的 P/R/WF，选出最佳 checkpoint。
