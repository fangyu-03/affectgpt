# -*- coding: utf-8 -*-
"""
方向二：多模态情绪特征融合的 LoRA (LoRA-MEF)。

在 AffectGPT 基础上，于 LoRA 输入前增加多模态情绪特征融合门控，
使 LoRA 能根据音频声学特征与多模态融合特征的贡献度自适应调制 LLM 输入。
继承 AffectGPT，仅重写 forward，不修改原 affectgpt.py。
"""

import copy
import torch
import torch.nn as nn
from my_affectgpt.common.registry import registry
from my_affectgpt.models.affectgpt import AffectGPT
from my_affectgpt.lora_mef import MultimodalEmotionFusionGate


@registry.register_model("affectgpt_mef")
class AffectGPT_MEF(AffectGPT):
    """
    AffectGPT + LoRA-MEF：在方向一基础上，于 inputs_embeds 送入 LLM 前施加门控调制。
    门控网络学习音频声学特征与多模态融合特征的权重，将融合后的残差加在 inputs_embeds 上。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hidden_dim = self.llama_model.config.hidden_size
        self.mef_gate = MultimodalEmotionFusionGate(hidden_dim=hidden_dim, gate_hidden=64)
        # 可学习残差系数：替代固定 0.1，让模型自适应调节门控强度（旧 checkpoint 无此参数时保持 0.1）
        self.gate_scale = nn.Parameter(torch.tensor(0.1))
        # 门控网络参与训练，LoRA 与主模型按原逻辑
        for p in self.mef_gate.parameters():
            p.requires_grad = True
        print("====== LoRA-MEF: 多模态情绪特征融合门控已加载（gate_scale 可学习）======")

    def forward(self, samples):
        """与 AffectGPT 相同，但在 inputs_embeds 送入 LLM 前施加 MEF 门控残差。"""
        self.face_or_frame = samples["face_or_frame"]
        frame_llms, face_llms, audio_llms, image_llms, multi_llms = None, None, None, None, None
        if "frames" in samples:
            frame_hiddens, frame_llms = self.encode_video_merge(samples["frames"], samples["raw_frames"])
        if "faces" in samples:
            face_hiddens, face_llms = self.encode_video_merge(samples["faces"], samples["raw_faces"])
        if "audios" in samples:
            audio_hiddens, audio_llms = self.encode_audio_merge(samples["audios"], samples["raw_audios"])
        if "images" in samples:
            image_hiddens, image_llms = self.encode_image_merge(samples["images"], samples["raw_images"])
        if (samples["input_ids"][0] == self.MULTI_PATCH_TOKEN_ID).sum() != 0:
            if self.face_or_frame.startswith("multiface"):
                multi_hiddens, multi_llms = self.encode_multi_merge(face_hiddens, audio_hiddens)
            if self.face_or_frame.startswith("multiframe"):
                multi_hiddens, multi_llms = self.encode_multi_merge(frame_hiddens, audio_hiddens)

        input_ids = samples["input_ids"]
        temp_input_ids = copy.deepcopy(input_ids)
        temp_input_ids[temp_input_ids == self.FRAME_PATCH_TOKEN_ID] = 0
        temp_input_ids[temp_input_ids == self.FACE_PATCH_TOKEN_ID]  = 0
        temp_input_ids[temp_input_ids == self.AUDIO_PATCH_TOKEN_ID] = 0
        temp_input_ids[temp_input_ids == self.MULTI_PATCH_TOKEN_ID] = 0
        temp_input_ids[temp_input_ids == self.IMAGE_PATCH_TOKEN_ID] = 0
        temp_input_embedding = self.llama_model.model.model.embed_tokens(temp_input_ids)

        cur_idx = 0
        new_input_embeds = []
        for cur_input_ids, cur_input_embeds in zip(input_ids, temp_input_embedding):
            for (patch_token_id, query_token_number, embeds) in [(self.FRAME_PATCH_TOKEN_ID, self.num_video_query_token, frame_llms),
                                                                (self.FACE_PATCH_TOKEN_ID,  self.num_video_query_token, face_llms),
                                                                (self.AUDIO_PATCH_TOKEN_ID, self.num_audio_query_token, audio_llms),
                                                                (self.MULTI_PATCH_TOKEN_ID, self.num_multi_query_token, multi_llms),
                                                                (self.IMAGE_PATCH_TOKEN_ID, self.num_image_query_token, image_llms),
                                                                ]:
                if (cur_input_ids == patch_token_id).sum() != 0:
                    assert embeds is not None, "Some input info is missing."
                    cur_features = embeds[cur_idx]
                    if (cur_input_ids == patch_token_id).sum() != query_token_number:
                        raise ValueError("The number of audio patch tokens should be the same as the number of audio patches.")
                    masked_indices = torch.where(cur_input_ids == patch_token_id)[0]
                    mask_index_start = masked_indices[0]
                    if (masked_indices != torch.arange(mask_index_start, mask_index_start+query_token_number, device=masked_indices.device, dtype=masked_indices.dtype)).any():
                        raise ValueError("The image patch tokens should be consecutive.")
                    cur_input_embeds = torch.cat((cur_input_embeds[:mask_index_start], 
                                                cur_features, 
                                                cur_input_embeds[mask_index_start+query_token_number:]), dim=0)
            
            new_input_embeds.append(cur_input_embeds)
            cur_idx += 1
        inputs_embeds = torch.stack(new_input_embeds, dim=0)

        # LoRA-MEF：在 inputs_embeds 送入 LLM 前施加门控残差（gate_scale 可学习）
        if audio_llms is not None and multi_llms is not None:
            audio_feat = audio_llms.mean(dim=1)   # [b, dim]
            text_feat = multi_llms.mean(dim=1)   # [b, dim] 多模态融合特征作为语义表示
            gate_residual = self.mef_gate(audio_feat, text_feat)  # [b, dim]
            gate_residual = gate_residual.unsqueeze(1)  # [b, 1, dim]
            scale = self.gate_scale.clamp(0.0, 1.0)  # 限制在 [0,1] 避免过大
            inputs_embeds = inputs_embeds + scale * gate_residual

        targets = samples["labels"]
        attention_mask = samples["attention_masks"]
        with self.maybe_autocast():
            outputs = self.llama_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                return_dict=True,
                labels=targets)
        loss = outputs.loss
        out = {"loss": loss}
        if multi_llms is not None:
            out["emotion_embeddings"] = multi_llms.mean(dim=1)
        return out
