"""
视觉与声学编码器（改编自 salesforce@LAVIS）。
提供多种视觉编码器：EVA_CLIP_G（ViT+Q-Former）、EVA_CLIP_G_NO_QFORMER、CLIP_VIT_LARGE、DINO2_LARGE、SigLIP_SO；
声学编码器：IMAGEBIND、DATA2VEC_BASE、WAVLM_LARGE、HUBERT_LARGE。均冻结参数，输入为视频帧或音频，输出为时序特征。

Adapted from salesforce@LAVIS. Below is the original copyright:
 Copyright (c) 2023, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

import torch
import torch.nn as nn
import torch.distributed as dist
import torch.nn.functional as F

import my_affectgpt.common.dist_utils as dist_utils
from my_affectgpt.common.dist_utils import download_cached_file
from my_affectgpt.common.utils import is_url
from my_affectgpt.common.logger import MetricLogger
from my_affectgpt.models.base_model import BaseModel
from my_affectgpt.models.Qformer import BertConfig, BertLMHeadModel
from my_affectgpt.models.eva_vit import create_eva_vit_g
from transformers import AutoTokenizer, AutoModel, AutoFeatureExtractor, AutoImageProcessor, Wav2Vec2FeatureExtractor
import config
from my_affectgpt.models.blip2 import Blip2Base, disabled_train
import einops

import cv2
import numpy as np
from PIL import Image
from my_affectgpt.common.registry import registry
from my_affectgpt.models.ImageBind.models.imagebind_model import ImageBindModel, ModalityType
from my_affectgpt.models.ImageBind.models import imagebind_model

def func_VideoReader_to_Image(frames):
    """将帧张量列表 [(b t) h w c] 转为 PIL Image 列表，用于需要 raw 图像的编码器。"""
    outputs = []
    for frame in frames:
        pil_image = Image.fromarray(frame.cpu().numpy().astype(np.uint8))
        outputs.append(pil_image)
    return outputs


@registry.register_visual_encoder("EVA_CLIP_G")
class EVA_CLIP_G(Blip2Base):
    """EVA-CLIP-G 视觉编码器 + Q-Former：输入 [b c t h w]，输出 [b t q h]（q=32, h=768）。ViT 与 Q-Former 均冻结。"""

    def __init__(self):
        super(EVA_CLIP_G, self).__init__()

        self.use_grad_checkpoint = False
        self.vit_precision = "fp16"
        self.img_size = 224
        self.drop_path_rate = 0
        self.num_query_token = 32

        print("====== Loading VIT ======")
        self.visual_encoder, self.ln_vision = self.init_vision_encoder(
            config.PATH_TO_VISUAL["EVA_CLIP_G"],
            self.img_size, self.drop_path_rate,
            self.use_grad_checkpoint, self.vit_precision,
        )

        for name, param in self.visual_encoder.named_parameters():
            param.requires_grad = False
        self.visual_encoder = self.visual_encoder.eval()

        for name, param in self.ln_vision.named_parameters():
            param.requires_grad = False
        self.ln_vision = self.ln_vision.eval()

        self.visual_encoder.train = disabled_train
        self.ln_vision.train = disabled_train

        print("====== Loading VIT Q-Former ======")
        self.Qformer, self.query_tokens = self.init_Qformer(
            self.num_query_token, self.visual_encoder.num_features
        )
        self.Qformer.cls = None
        self.Qformer.bert.embeddings.word_embeddings = None
        self.Qformer.bert.embeddings.position_embeddings = None
        for layer in self.Qformer.bert.encoder.layer:
            layer.output = None
            layer.intermediate = None
        self.load_from_pretrained(url_or_filename=config.PATH_TO_VISUAL["VIT_QFORMER"])
        for name, param in self.Qformer.named_parameters():
            param.requires_grad = False
        self.Qformer = self.Qformer.eval()
        self.Qformer.train = disabled_train
        self.query_tokens.requires_grad = False

        self.hidden_size = self.Qformer.config.hidden_size
        print("====== All these parameters are fixed during training!! ======")

    def forward(self, image, raw_image):
        """输入 [b c t h w]，输出 [b t q h]（q=num_query_token）。"""
        device = image.device
        batch_size, _, time_length, _, _ = image.size()
        image = einops.rearrange(image, "b c t h w -> (b t) c h w")

        image_embeds = self.ln_vision(self.visual_encoder(image))

        image_atts = torch.ones(image_embeds.size()[:-1], dtype=torch.long).to(device)
        query_tokens = self.query_tokens.expand(image_embeds.shape[0], -1, -1)
        query_output = self.Qformer.bert(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_atts,
            return_dict=True,
        )
        q_hidden_state = query_output.last_hidden_state

        frame_hidden_state = einops.rearrange(
            q_hidden_state, "(b t) q h -> b t q h", b=batch_size, t=time_length
        )
        return frame_hidden_state


@registry.register_visual_encoder("EVA_CLIP_G_NO_QFORMER")
class EVA_CLIP_G_NO_QFORMER(Blip2Base):
    """EVA-CLIP-G 仅 ViT（无 Q-Former）：输入 [b c t h w]，输出 [b t h]（h=1408），对 patch 维做 mean。"""

    def __init__(self):
        super(EVA_CLIP_G_NO_QFORMER, self).__init__()

        self.use_grad_checkpoint = False
        self.vit_precision = "fp16"
        self.img_size = 224
        self.drop_path_rate = 0
        self.num_query_token = 32

        print("====== Loading VIT ======")
        self.visual_encoder, self.ln_vision = self.init_vision_encoder(
            config.PATH_TO_VISUAL["EVA_CLIP_G"],
            self.img_size, self.drop_path_rate,
            self.use_grad_checkpoint, self.vit_precision,
        )

        for name, param in self.visual_encoder.named_parameters():
            param.requires_grad = False
        self.visual_encoder = self.visual_encoder.eval()

        for name, param in self.ln_vision.named_parameters():
            param.requires_grad = False
        self.ln_vision = self.ln_vision.eval()

        self.visual_encoder.train = disabled_train
        self.ln_vision.train = disabled_train

        self.hidden_size = self.visual_encoder.num_features
        print("====== All these parameters are fixed during training!! ======")

    def forward(self, image, raw_image):
        """输入 [b c t h w]，输出 [b t h]（对每帧 patch 维取 mean）。"""
        device = image.device
        batch_size, _, time_length, _, _ = image.size()
        image = einops.rearrange(image, "b c t h w -> (b t) c h w")

        image_embeds = self.ln_vision(self.visual_encoder(image))
        image_embeds = torch.mean(image_embeds, axis=1)
        image_embeds = einops.rearrange(
            image_embeds, "(b t) h -> b t h", b=batch_size, t=time_length
        )

        return image_embeds 


@registry.register_visual_encoder("CLIP_VIT_LARGE")
class CLIP_VIT_LARGE(Blip2Base):
    """CLIP ViT-Large：使用 raw 图像输入，get_image_features 得到 [b t h]（h=768）。"""

    def __init__(self):
        super(CLIP_VIT_LARGE, self).__init__()

        print("====== Loading CLIP_VIT_LARGE ======")
        model_dir = config.PATH_TO_VISUAL["CLIP_VIT_LARGE"]
        self.model = AutoModel.from_pretrained(
            model_dir, use_safetensors=True, local_files_only=True
        )
        self.processor = AutoFeatureExtractor.from_pretrained(model_dir)

        for name, param in self.model.named_parameters():
            param.requires_grad = False
        self.model = self.model.eval()

        self.hidden_size = self.model.config.projection_dim
        print("====== All these parameters are fixed during training!! ======")

    def forward(self, image, raw_image):
        """输入 raw_image [b c t h w]，输出 [b t h]。"""
        device = raw_image.device
        batch_size, _, time_length, _, _ = raw_image.size()
        raw_image = einops.rearrange(raw_image, "b c t h w -> (b t) h w c")

        raw_image = func_VideoReader_to_Image(raw_image)
        inputs = self.processor(images=raw_image, return_tensors="pt")["pixel_values"]
        inputs = inputs.to(device)
        embeddings = self.model.get_image_features(inputs)

        embeddings = einops.rearrange(
            embeddings, "(b t) h -> b t h", b=batch_size, t=time_length
        )
        return embeddings


@registry.register_visual_encoder("DINO2_LARGE")
class DINO2_LARGE(Blip2Base):
    """DINO2-Large：raw 图像输入，取最后一层 hidden_states 对 patch 维 mean，输出 [b t h]（h=1024）。"""

    def __init__(self):
        super(DINO2_LARGE, self).__init__()

        print("====== Loading DINO2_LARGE ======")
        model_dir = config.PATH_TO_VISUAL["DINO2_LARGE"]

        self.model = AutoModel.from_pretrained(model_dir)
        self.processor = AutoImageProcessor.from_pretrained(model_dir)

        for name, param in self.model.named_parameters():
            param.requires_grad = False
        self.model = self.model.eval()

        self.hidden_size = self.model.config.hidden_size
        print("====== All these parameters are fixed during training!! ======")

    def forward(self, image, raw_image):
        """输入 raw_image [b c t h w]，输出 [b t h]。"""
        device = raw_image.device
        batch_size, _, time_length, _, _ = raw_image.size()
        raw_image = einops.rearrange(raw_image, "b c t h w -> (b t) h w c")

        raw_image = func_VideoReader_to_Image(raw_image)
        inputs = self.processor(images=raw_image, return_tensors="pt")["pixel_values"]
        inputs = inputs.to(device)
        embeddings = self.model(inputs, output_hidden_states=True).hidden_states
        embeddings = torch.stack(embeddings)[-1].mean(dim=1)

        embeddings = einops.rearrange(
            embeddings, "(b t) h -> b t h", b=batch_size, t=time_length
        )
        return embeddings
    

@registry.register_visual_encoder("SigLIP_SO")
class SigLIP_SO(Blip2Base):
    """SigLIP-SO：raw 图像输入，vision_model 最后一层 hidden_states 对 patch 维 mean，输出 [b t h]（h=1152）。"""

    def __init__(self):
        super(SigLIP_SO, self).__init__()

        print("====== Loading SigLIP_SO ======")
        model_dir = config.PATH_TO_VISUAL["SigLIP_SO"]
        self.model = AutoModel.from_pretrained(model_dir)
        self.processor = AutoImageProcessor.from_pretrained(model_dir)

        for name, param in self.model.named_parameters():
            param.requires_grad = False
        self.model = self.model.eval()

        self.hidden_size = self.model.config.vision_config.hidden_size
        print("====== All these parameters are fixed during training!! ======")

    def forward(self, image, raw_image):
        """输入 raw_image [b c t h w]，输出 [b t h]。"""
        device = raw_image.device
        batch_size, _, time_length, _, _ = raw_image.size()
        raw_image = einops.rearrange(raw_image, "b c t h w -> (b t) h w c")

        raw_image = func_VideoReader_to_Image(raw_image)
        inputs = self.processor(images=raw_image, return_tensors="pt")["pixel_values"]
        inputs = inputs.to(device)
        embeddings = self.model.vision_model(
            inputs, output_hidden_states=True
        ).hidden_states
        embeddings = torch.stack(embeddings)[-1].mean(dim=1)

        embeddings = einops.rearrange(
            embeddings, "(b t) h -> b t h", b=batch_size, t=time_length
        )
        return embeddings


@registry.register_acoustic_encoder("IMAGEBIND")
class IMAGEBIND(Blip2Base):
    """ImageBind 声学编码器：输入 mel 谱 audio [b t 1 128 204]，get_audio_feature 输出 [b t h]。"""

    def __init__(self):
        super(IMAGEBIND, self).__init__()

        print("====== Loading IMAGEBIND ======")
        model_dir = config.PATH_TO_AUDIO["IMAGEBIND"]

        self.audio_encoder, self.hidden_size = imagebind_model.imagebind_huge()
        self.audio_encoder.load_state_dict(torch.load(model_dir, weights_only=True))

        for name, param in self.audio_encoder.named_parameters():
            param.requires_grad = False
        self.audio_encoder.eval()

        print("====== All these parameters are fixed during training!! ======")

    def forward(self, audio, raw_audio):
        """audio: [b t 1 128 204] mel 谱；raw_audio: [b t 1 32000] 采样点。返回 [b t h]。"""
        device = audio.device
        _, embeddings = self.audio_encoder.get_audio_feature(
            audio, modality_type=ModalityType.AUDIO
        )
        return embeddings


@registry.register_acoustic_encoder("DATA2VEC_BASE")
class DATA2VEC_BASE(Blip2Base):
    """Data2Vec 声学编码器：raw 波形输入，取最后 4 层 hidden_states 平均后对时间维 mean，输出 [b t h]。"""

    def __init__(self):
        super(DATA2VEC_BASE, self).__init__()

        print("====== Loading DATA2VEC_BASE ======")
        model_dir = config.PATH_TO_AUDIO["DATA2VEC_BASE"]

        self.model = AutoModel.from_pretrained(model_dir)
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)

        for name, param in self.model.named_parameters():
            param.requires_grad = False
        self.model.eval()

        self.hidden_size = self.model.config.hidden_size

        print("====== All these parameters are fixed during training!! ======")

    def forward(self, audio, raw_audio):
        """audio: [b t 1 128 204] mel；raw_audio: [b t 1 32000] 采样点。使用 raw 波形，输出 [b t h]。"""
        device = raw_audio.device
        raw_audio = raw_audio[:, :, 0, :]
        batch_size, time_length, _ = raw_audio.size()
        raw_audio = einops.rearrange(raw_audio, "b t s -> (b t) s")

        layer_ids = [-4, -3, -2, -1]
        input_values = self.feature_extractor(
            raw_audio, sampling_rate=16000, return_tensors="pt"
        ).input_values
        input_values = input_values.to(device)
        hidden_states = self.model(
            input_values[0], output_hidden_states=True
        ).hidden_states
        feature = torch.stack(hidden_states)[layer_ids].mean(dim=0)
        feature = feature.mean(dim=1)
        embeddings = einops.rearrange(
            feature, "(b t) h -> b t h", b=batch_size, t=time_length
        )

        return embeddings


@registry.register_acoustic_encoder("WAVLM_LARGE")
class WAVLM_LARGE(Blip2Base):
    """WavLM-Large 声学编码器：raw 波形，取最后 4 层 hidden_states 平均后对时间维 mean，输出 [b t h]。"""

    def __init__(self):
        super(WAVLM_LARGE, self).__init__()

        print("====== Loading WAVLM_LARGE ======")
        model_dir = config.PATH_TO_AUDIO["WAVLM_LARGE"]

        self.model = AutoModel.from_pretrained(model_dir)
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)

        for name, param in self.model.named_parameters():
            param.requires_grad = False
        self.model.eval()

        self.hidden_size = self.model.config.hidden_size

        print("====== All these parameters are fixed during training!! ======")

    def forward(self, audio, raw_audio):
        """audio: [b t 1 128 204] mel；raw_audio: [b t 1 32000] 采样点。使用 raw 波形，输出 [b t h]。"""
        device = raw_audio.device
        raw_audio = raw_audio[:, :, 0, :]
        batch_size, time_length, _ = raw_audio.size()
        raw_audio = einops.rearrange(raw_audio, "b t s -> (b t) s")

        layer_ids = [-4, -3, -2, -1]
        input_values = self.feature_extractor(
            raw_audio, sampling_rate=16000, return_tensors="pt"
        ).input_values
        input_values = input_values.to(device)
        hidden_states = self.model(
            input_values[0], output_hidden_states=True
        ).hidden_states
        feature = torch.stack(hidden_states)[layer_ids].mean(dim=0)
        feature = feature.mean(dim=1)
        embeddings = einops.rearrange(
            feature, "(b t) h -> b t h", b=batch_size, t=time_length
        )

        return embeddings


@registry.register_acoustic_encoder("HUBERT_LARGE")
class HUBERT_LARGE(Blip2Base):
    """HuBERT-Large 声学编码器：raw 波形，取最后 4 层 hidden_states 平均后对时间维 mean，输出 [b t h]。"""

    def __init__(self):
        super(HUBERT_LARGE, self).__init__()

        print("====== Loading HUBERT_LARGE ======")
        model_dir = config.PATH_TO_AUDIO["HUBERT_LARGE"]

        self.model = AutoModel.from_pretrained(model_dir)
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)

        for name, param in self.model.named_parameters():
            param.requires_grad = False
        self.model.eval()

        self.hidden_size = self.model.config.hidden_size

        print("====== All these parameters are fixed during training!! ======")

    def forward(self, audio, raw_audio):
        """audio: [b t 1 128 204] mel；raw_audio: [b t 1 32000] 采样点。使用 raw 波形，输出 [b t h]。"""
        device = raw_audio.device
        raw_audio = raw_audio[:, :, 0, :]
        batch_size, time_length, _ = raw_audio.size()
        raw_audio = einops.rearrange(raw_audio, "b t s -> (b t) s")

        layer_ids = [-4, -3, -2, -1]
        input_values = self.feature_extractor(
            raw_audio, sampling_rate=16000, return_tensors="pt"
        ).input_values
        input_values = input_values.to(device)
        hidden_states = self.model(
            input_values[0], output_hidden_states=True
        ).hidden_states
        feature = torch.stack(hidden_states)[layer_ids].mean(dim=0)
        feature = feature.mean(dim=1)
        embeddings = einops.rearrange(
            feature, "(b t) h -> b t h", b=batch_size, t=time_length
        )

        return embeddings


