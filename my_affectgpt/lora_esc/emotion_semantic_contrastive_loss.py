# -*- coding: utf-8 -*-
"""
方向一 (LoRA-ESC)：情绪语义对比损失。
在原有 CE 损失基础上加入：高相似度近义情绪特征在空间中尽可能远离，低相似度情绪特征尽可能靠近。
仅优化 LoRA 参数时由该损失与 CE 共同指导训练。
"""

from typing import Optional

import torch
import torch.nn.functional as F


def emotion_semantic_contrastive_loss(
    emotion_embeddings: torch.Tensor,
    label_indices: torch.Tensor,
    similarity_matrix: torch.Tensor,
    temperature: float = 0.07,
    high_sim_threshold: float = 0.5,
    low_sim_threshold: float = 0.3,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    情绪语义对比损失（LoRA-ESC）。

    - 高相似度（近义情绪，如「欣慰-狂喜」）：特征在空间中尽可能远离，强制模型区分细微差异。
    - 低相似度（差异大）：特征尽可能靠近，保证核心情绪分类准确。

    Args:
        emotion_embeddings: [B, D] 当前 batch 的情绪特征（如 multi 融合后的 mean embedding）
        label_indices: [B] 每个样本在情绪词表中的下标，与 similarity_matrix 行列对应
        similarity_matrix: [N, N] 情绪标签语义相似度矩阵，取值 [0,1]，与 label_indices 对应
        temperature: 对比损失温度
        high_sim_threshold: 高于此视为「近义」，施加 push-apart
        low_sim_threshold: 低于此视为「低相似」，施加 pull-together
        device: 若提供则确保矩阵在正确设备上

    Returns:
        scalar loss
    """
    if device is not None:
        similarity_matrix = similarity_matrix.to(device)
    sim_matrix = similarity_matrix.to(emotion_embeddings.device)
    B = emotion_embeddings.size(0)
    if B < 2:
        return emotion_embeddings.new_zeros(1).squeeze(0)

    # 归一化特征
    feat = F.normalize(emotion_embeddings, dim=1)  # [B, D]
    # 样本间余弦相似度 [B, B]
    cos_sim = torch.mm(feat, feat.t())

    # 标签相似度 [B, B]
    idx = label_indices.long().clamp(0, sim_matrix.size(0) - 1)
    S = sim_matrix[idx, :][:, idx]  # [B, B]

    loss = 0.0
    count = 0

    for i in range(B):
        for j in range(i + 1, B):
            s_ij = S[i, j].item()
            c_ij = cos_sim[i, j]

            if s_ij >= high_sim_threshold:
                # 近义情绪：希望特征远离 -> 最小化 (1 + cos_sim)
                loss = loss + (1.0 + c_ij) / temperature
                count += 1
            elif s_ij <= low_sim_threshold:
                # 低相似：希望特征靠近 -> 最小化 (1 - cos_sim)
                loss = loss + (1.0 - c_ij) / temperature
                count += 1

    if count == 0:
        return emotion_embeddings.new_zeros(1).squeeze(0)
    return loss / count
