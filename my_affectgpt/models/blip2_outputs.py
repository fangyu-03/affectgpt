"""
BLIP/BLIP2 模型输出数据结构（改编自 salesforce@LAVIS）。
定义相似度、中间输出、总输出及特征输出等 dataclass，用于 ITC/ITM/LM 等 loss 与特征提取。

Adapted from salesforce@LAVIS. Below is the original copyright:
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

from dataclasses import dataclass
from typing import Optional

import torch
from transformers.modeling_outputs import (
    ModelOutput,
    BaseModelOutputWithPoolingAndCrossAttentions,
    CausalLMOutputWithCrossAttentions,
)


@dataclass
class BlipSimilarity(ModelOutput):
    """图像-文本相似度：图像到文本 / 文本到图像 的 logits，以及可选的动量编码相似度与 target。"""

    sim_i2t: torch.FloatTensor = None
    sim_t2i: torch.FloatTensor = None

    sim_i2t_m: Optional[torch.FloatTensor] = None
    sim_t2i_m: Optional[torch.FloatTensor] = None

    sim_i2t_targets: Optional[torch.FloatTensor] = None
    sim_t2i_targets: Optional[torch.FloatTensor] = None


@dataclass
class BlipIntermediateOutput(ModelOutput):
    """
    BLIP 中间输出：单模态 image/text 嵌入、动量编码嵌入、图文编码器/负样本编码器输出、ITM logits/labels、解码器输出与 caption 标签。
    """

    # 单模态特征
    image_embeds: torch.FloatTensor = None
    text_embeds: Optional[torch.FloatTensor] = None

    image_embeds_m: Optional[torch.FloatTensor] = None
    text_embeds_m: Optional[torch.FloatTensor] = None

    # 多模态编码器输出（正负样本）
    encoder_output: Optional[BaseModelOutputWithPoolingAndCrossAttentions] = None
    encoder_output_neg: Optional[BaseModelOutputWithPoolingAndCrossAttentions] = None

    itm_logits: Optional[torch.FloatTensor] = None
    itm_labels: Optional[torch.LongTensor] = None

    # 多模态解码器输出与 caption 标签
    decoder_output: Optional[CausalLMOutputWithCrossAttentions] = None
    decoder_labels: Optional[torch.LongTensor] = None


@dataclass
class BlipOutput(ModelOutput):
    """BLIP 模型一次前向的完整输出：相似度、中间输出、总 loss 及 ITC/ITM/LM 分项 loss。"""

    sims: Optional[BlipSimilarity] = None
    intermediate_output: BlipIntermediateOutput = None

    loss: Optional[torch.FloatTensor] = None
    loss_itc: Optional[torch.FloatTensor] = None
    loss_itm: Optional[torch.FloatTensor] = None
    loss_lm: Optional[torch.FloatTensor] = None


@dataclass
class BlipOutputFeatures(ModelOutput):
    """
    BlipFeatureExtractor 输出的特征：图像/文本的嵌入与投影特征，以及多模态嵌入。
    首 token 为 [CLS]；*_proj 为嵌入投影到归一化低维空间后的特征。
    """

    image_embeds: Optional[torch.FloatTensor] = None
    image_embeds_proj: Optional[torch.FloatTensor] = None

    text_embeds: Optional[torch.FloatTensor] = None
    text_embeds_proj: Optional[torch.FloatTensor] = None

    multimodal_embeds: Optional[torch.FloatTensor] = None
