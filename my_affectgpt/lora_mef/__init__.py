# -*- coding: utf-8 -*-
"""
方向二：多模态情绪特征融合的 LoRA (LoRA-MEF)。

在通用 LoRA 输入层增加轻量级门控网络，学习音频+文本的融合权重，
使 LoRA 能根据样本特性自适应调整模态贡献。
"""

from .multimodal_fusion_gate import MultimodalEmotionFusionGate

__all__ = ["MultimodalEmotionFusionGate"]
