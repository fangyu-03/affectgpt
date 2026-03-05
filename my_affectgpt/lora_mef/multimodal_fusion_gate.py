# -*- coding: utf-8 -*-
"""
方向二：多模态情绪特征融合的 LoRA (LoRA-MEF)。

在 LoRA 输入层增加轻量级门控网络，学习音频声学特征与文本语义特征的融合权重，
使 LoRA 能根据样本特性自适应调整模态贡献，提升情绪预测精准性。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultimodalEmotionFusionGate(nn.Module):
    """
    多模态情绪特征融合门控网络（2 层 MLP，参数量极少）。

    输入：音频声学特征 [b, dim] + 文本语义特征 [b, dim]
    输出：融合后的特征 [b, dim]，用于调制 LLM 输入（在 LoRA 前施加残差）
    """

    def __init__(self, hidden_dim: int, gate_hidden: int = 64):
        """
        Args:
            hidden_dim: 输入特征维度（与 LLM hidden 一致）
            gate_hidden: 门控 MLP 隐藏层维度
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        # 拼接 [audio; text] -> [b, 2*hidden_dim]
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, gate_hidden),
            nn.GELU(),
            nn.Linear(gate_hidden, 2),  # 输出 [w_audio, w_text]
        )
        # 将融合特征投影回 hidden_dim，作为残差加在 inputs_embeds 上
        self.fused_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        audio_feat: torch.Tensor,
        text_feat: torch.Tensor,
    ) -> torch.Tensor:
        """
        计算门控权重并输出融合特征。

        Args:
            audio_feat: [b, dim] 音频声学特征（如 audio_llms.mean(1)）
            text_feat: [b, dim] 文本语义特征（如 subtitle 嵌入或 multi_llms.mean(1)）

        Returns:
            fused: [b, dim] 加权融合后的特征，用于残差调制
        """
        orig_dtype = audio_feat.dtype
        # 推理时 encoder 输出多为 float16，而 nn.Linear 默认 float32，需统一 dtype 避免 mat1/mat2 报错
        concat = torch.cat([audio_feat, text_feat], dim=-1).float()  # [b, 2*dim]
        weights = self.mlp(concat)  # [b, 2]
        weights = F.softmax(weights, dim=-1)  # [b, 2], 和为 1
        w_a = weights[:, 0:1]  # [b, 1]
        w_t = weights[:, 1:2]  # [b, 1]
        fused = w_a * audio_feat.float() + w_t * text_feat.float()  # [b, dim]
        fused = self.fused_proj(fused)
        return fused.to(orig_dtype)
