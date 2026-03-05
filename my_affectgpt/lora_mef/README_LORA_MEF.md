# 方向二：多模态情绪特征融合的 LoRA (LoRA-MEF)

在方向一 LoRA-ESC 基础上，于 LoRA 输入层增加轻量级多模态情绪特征融合门控，使 LoRA 能根据音频声学特征与多模态融合特征的贡献度自适应调制 LLM 输入。

## 1. 新增文件

| 文件 | 说明 |
|------|------|
| `my_affectgpt/lora_mef/__init__.py` | 导出 MultimodalEmotionFusionGate |
| `my_affectgpt/lora_mef/multimodal_fusion_gate.py` | 2 层 MLP 门控网络 |
| `my_affectgpt/models/affectgpt_mef.py` | AffectGPT_MEF 模型（继承 AffectGPT，重写 forward） |

## 2. 推理时 MEF 门控

推理阶段需在 `conversation_video.py` 的 `Chat.answer_sample` 中，在 `cur_input_embeds` 送入 `llama_model.generate` 前添加：

```python
# 方向二 LoRA-MEF：施加门控残差（仅当 model 有 mef_gate 时）
if hasattr(self.model, 'mef_gate') and img_list.get('audio') is not None and img_list.get('multi') is not None:
    audio_feat = img_list['audio'].mean(dim=1)
    text_feat = img_list['multi'].mean(dim=1)
    gate_residual = self.model.mef_gate(audio_feat, text_feat).unsqueeze(1)
    cur_input_embeds = cur_input_embeds + 0.1 * gate_residual.to(cur_input_embeds.dtype)
```

## 3. 训练

```bash
cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT
python train.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2.yaml
```

输出目录：`output/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2/`

## 4. 推理

```bash
python inference_hybird.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2.yaml --dataset OVMERDPlus
```

结果保存到：`output/results-ovmerdplus/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2/`

## 5. 评估

```bash
python evaluation_ovmerd_precision_recall_wf.py \
  --model_dir emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_mercaptionplus_ovmerdplus2 \
  --save output/ovmerdplus_precision_recall_wf2.csv
```
