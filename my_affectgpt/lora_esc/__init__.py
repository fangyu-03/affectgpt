# -*- coding: utf-8 -*-
"""
方向一：情绪标签感知的对比型 LoRA (LoRA-ESC)。
Emotion Semantic Contrastive LoRA — 仅在训练阶段加入情绪语义对比损失，不修改 LoRA 结构。
训练：mercaptionplus；评估：ovmerd。
"""

from .emotion_similarity_matrix import (
    load_emotion_similarity_matrix,
    build_placeholder_similarity_matrix,
    get_label_to_index,
)
from .emotion_semantic_contrastive_loss import emotion_semantic_contrastive_loss

__all__ = [
    "load_emotion_similarity_matrix",
    "build_placeholder_similarity_matrix",
    "get_label_to_index",
    "emotion_semantic_contrastive_loss",
]
