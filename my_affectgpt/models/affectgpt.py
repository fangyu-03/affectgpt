"""
AffectGPT 多模态情感理解模型（my_affectgpt.models）。

基于 Blip2Base：视觉/声学编码器 + Video/Audio/Image/Multi Q-Former（或 mean/attention 融合）+ LoRA 微调 LLaMA，
支持 frame/face/audio/image/multi 多模态输入；forward 中将占位 token 替换为对应模态 embedding 后送入 LLM 计算 loss。
"""

import copy
import einops
import torch
import torch.nn as nn
from torch.cuda.amp import autocast as autocast
from transformers import BertConfig
from my_affectgpt.common.registry import registry
from my_affectgpt.models.blip2 import Blip2Base, disabled_train
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from my_affectgpt.models.Qformer import BertConfig, BertLMHeadModel
from my_affectgpt.models.tokenizer import load_tokenizer_from_LLM
from my_affectgpt.models.encoder import *
import config


@registry.register_model("affectgpt")
class AffectGPT(Blip2Base):
    """多模态情感模型：视觉/声学编码器、Video/Audio/Image/Multi 各路 Q-Former 或 mean/attention、LoRA 微调 LLaMA；forward 按 samples 编码各模态并替换占位符后算 loss。"""

    PRETRAINED_MODEL_CONFIG_DICT = {
        "pretrain_vicuna": "configs/models/affectgpt.yaml",
    }

    @classmethod
    def init_video_Qformer(cls, num_query_token, vision_width, num_hidden_layers=2):
        """初始化 Q-Former 与 query_tokens：基于 BERT 配置，加入跨注意力，返回 (Qformer, query_tokens)。"""
        encoder_config = BertConfig.from_pretrained("models/bert-base-uncased")
        encoder_config.num_hidden_layers = num_hidden_layers
        encoder_config.encoder_width = vision_width
        encoder_config.add_cross_attention = True
        encoder_config.cross_attention_freq = 1
        encoder_config.query_length = num_query_token
        Qformer = BertLMHeadModel(config=encoder_config)
        query_tokens = nn.Parameter(
            torch.zeros(1, num_query_token, encoder_config.hidden_size)
        )
        query_tokens.data.normal_(mean=0.0, std=encoder_config.initializer_range)
        return Qformer, query_tokens

    def __init__(
        self,
        visual_encoder_name,
        acoustic_encoder_name,
        llama_model_name,
        frozen_video_proj,
        frozen_video_Qformer,
        frozen_audio_Qformer,
        frozen_audio_proj,
        frozen_llm,
        lora_r,
        use_hierarchical_lora,
        lora_select_ratio,
        num_video_query_token,
        num_audio_query_token,
        num_multi_query_token,
        num_image_query_token,
        frozen_multi_Qformer,
        frozen_multi_llama_proj,
        multi_fusion_type,
        video_fusion_type,
        audio_fusion_type,
        image_fusion_type,
    ):
        super().__init__()

        print("====== Loading LLM ======")
        self.llama_model_name = llama_model_name    
        self.llama_tokenizer = load_tokenizer_from_LLM(llama_model_name)
        DEFAULT_IMAGE_PATCH_TOKEN = config.DEFAULT_IMAGE_PATCH_TOKEN
        DEFAULT_AUDIO_PATCH_TOKEN = config.DEFAULT_AUDIO_PATCH_TOKEN
        DEFAULT_FRAME_PATCH_TOKEN = config.DEFAULT_FRAME_PATCH_TOKEN
        DEFAULT_FACE_PATCH_TOKEN  = config.DEFAULT_FACE_PATCH_TOKEN
        DEFAULT_MULTI_PATCH_TOKEN = config.DEFAULT_MULTI_PATCH_TOKEN
        self.IMAGE_PATCH_TOKEN_ID = self.llama_tokenizer.get_vocab()[DEFAULT_IMAGE_PATCH_TOKEN]
        self.AUDIO_PATCH_TOKEN_ID = self.llama_tokenizer.get_vocab()[DEFAULT_AUDIO_PATCH_TOKEN]
        self.FRAME_PATCH_TOKEN_ID = self.llama_tokenizer.get_vocab()[DEFAULT_FRAME_PATCH_TOKEN]
        self.FACE_PATCH_TOKEN_ID  = self.llama_tokenizer.get_vocab()[DEFAULT_FACE_PATCH_TOKEN]
        self.MULTI_PATCH_TOKEN_ID = self.llama_tokenizer.get_vocab()[DEFAULT_MULTI_PATCH_TOKEN]

        if llama_model_name in ["Baichuan2"]:
            self.llama_model = AutoModelForCausalLM.from_pretrained(
                config.PATH_TO_LLM[llama_model_name],
                torch_dtype=torch.float16,
                trust_remote_code=True
            )
        else:
            self.llama_model = AutoModelForCausalLM.from_pretrained(
                config.PATH_TO_LLM[llama_model_name],
                torch_dtype=torch.float16
            )

        for name, param in self.llama_model.named_parameters():
            param.requires_grad = False


        print("====== Using LoRA on LLM ======")
        from peft import get_peft_model, LoraConfig, TaskType

        for param in self.llama_model.parameters():
            param.requires_grad = False
        
        layer_num = len(self.llama_model.model.layers)
        lora_module_names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                            "mlp.gate_proj", "mlp.down_proj", "mlp.up_proj"]
        if use_hierarchical_lora:
            select_start = int(layer_num * (1 - lora_select_ratio))
            select_layers = list(range(max(0, select_start), layer_num))
            target_modules = ['model.layers.' + str(i) + '.' + k for i in select_layers for k in lora_module_names]
            print(f"  分层 LoRA: 后 {len(select_layers)}/{layer_num} 层 (ratio={lora_select_ratio})")
        else:
            target_modules = ["model.layers." + str(i) + "." + k for i in range(layer_num) for k in lora_module_names]
            print("  全局 LoRA: 全层")
        peft_config = LoraConfig(task_type=TaskType.CAUSAL_LM, 
                                    inference_mode=False, 
                                    r=lora_r, lora_alpha=32, 
                                    lora_dropout=0.05, 
                                    target_modules=target_modules)
        self.llama_model = get_peft_model(self.llama_model, peft_config)
        
        if frozen_llm:
            for param in self.llama_model.parameters():
                param.requires_grad = False
            print("freeze: LLAMA Model")
        else:
            print("trainable: LLAMA Model")
        self.llama_model.print_trainable_parameters()
        
        
        print("====== Loading Image Encoder ======")
        self.image_fusion_type = image_fusion_type
        self.num_image_query_token = num_image_query_token
        self.visual_encoder = registry.get_visual_encoder_class(visual_encoder_name)()
        self.image_llama_proj = nn.Linear(self.visual_encoder.hidden_size, 
                                        self.llama_model.config.hidden_size)
        
        print("====== Loading Video Q-Former ======")
        self.video_fusion_type = video_fusion_type
        self.num_video_query_token = num_video_query_token

        if self.video_fusion_type == "qformer":
            self.video_frame_position_embedding = nn.Embedding(32, self.visual_encoder.hidden_size)
            self.video_Qformer, self.video_query_tokens = self.init_video_Qformer(num_query_token=num_video_query_token,
                                                                                vision_width=self.visual_encoder.hidden_size, 
                                                                                num_hidden_layers=2)
            self.video_Qformer.cls = None
            self.video_Qformer.bert.embeddings.word_embeddings = None
            self.video_Qformer.bert.embeddings.position_embeddings = None
            for layer in self.video_Qformer.bert.encoder.layer:
                layer.output = None
                layer.intermediate = None

            if frozen_video_Qformer:
                for name, param in self.video_Qformer.named_parameters():
                    param.requires_grad = False
                for name, param in self.video_frame_position_embedding.named_parameters():
                    param.requires_grad = False
                self.video_query_tokens.requires_grad = False
                print("freeze: video_Qformer")
            else:
                for name, param in self.video_Qformer.named_parameters():
                    param.requires_grad = True
                for name, param in self.video_frame_position_embedding.named_parameters():
                    param.requires_grad = True
                self.video_query_tokens.requires_grad = True
                print("trainable: video_Qformer")
            video_hidden_size = self.video_Qformer.config.hidden_size
        elif self.video_fusion_type == "mean":
            video_hidden_size = self.visual_encoder.hidden_size
        elif self.video_fusion_type == "attention":
            self.video_attention_mlp = nn.Linear(self.visual_encoder.hidden_size, 1)
            video_hidden_size = self.visual_encoder.hidden_size


        print("====== Loading Video LLAMA proj ======")
        self.affectgpt_proj = nn.Linear(video_hidden_size, self.llama_model.config.hidden_size)
        if frozen_video_proj:
            for name, param in self.affectgpt_proj.named_parameters():
                param.requires_grad = False
            print("freeze: Video Q-Former LLaMA proj")
        else:
            for name, param in self.affectgpt_proj.named_parameters():
                param.requires_grad = True
            print("trainable: Video Q-Former LLaMA proj")

        print("====== Loading Audio Encoder ======")
        self.acoustic_encoder = registry.get_acoustic_encoder_class(acoustic_encoder_name)()

        print("====== Loading Audio Q-Former: ======")
        self.audio_fusion_type = audio_fusion_type
        self.num_audio_query_token = num_audio_query_token

        if self.audio_fusion_type == "qformer":
            self.audio_position_embedding = nn.Embedding(8, self.acoustic_encoder.hidden_size)
            self.audio_Qformer, self.audio_query_tokens = self.init_video_Qformer(num_query_token=self.num_audio_query_token,
                                                                                vision_width=self.acoustic_encoder.hidden_size, 
                                                                                num_hidden_layers=2)
            self.audio_Qformer.cls = None
            self.audio_Qformer.bert.embeddings.word_embeddings = None
            self.audio_Qformer.bert.embeddings.position_embeddings = None
            for layer in self.audio_Qformer.bert.encoder.layer:
                layer.output = None
                layer.intermediate = None
            if frozen_audio_Qformer:
                for name, param in self.audio_Qformer.named_parameters():
                    param.requires_grad = False
                self.audio_query_tokens.requires_grad = False
                for name, param in self.audio_position_embedding.named_parameters():
                    param.requires_grad = False
                print("freeze: audio_Qformer")
            else:
                for name, param in self.audio_Qformer.named_parameters():
                    param.requires_grad = True
                self.audio_query_tokens.requires_grad = True
                for name, param in self.audio_position_embedding.named_parameters():
                    param.requires_grad = True
                print("trainable: audio_Qformer")
            audio_hidden_size = self.audio_Qformer.config.hidden_size
        elif self.audio_fusion_type == "mean":
            audio_hidden_size = self.acoustic_encoder.hidden_size
        elif self.audio_fusion_type == "attention":
            self.audio_attention_mlp = nn.Linear(self.acoustic_encoder.hidden_size, 1)
            audio_hidden_size = self.acoustic_encoder.hidden_size

        print("====== Loading audio_llama_proj: ======")
        self.audio_llama_proj = nn.Linear(audio_hidden_size, self.llama_model.config.hidden_size)
        if frozen_audio_proj:
            for name, param in self.audio_llama_proj.named_parameters():
                param.requires_grad = False
            print("freeze: Audio Q-Former LLaMA proj")
        else:
            for name, param in self.audio_llama_proj.named_parameters():
                param.requires_grad = True
            print("trainable: Audio Q-Former LLaMA proj")

        print("====== Loading Multi Q-Former (pre-fusion: this part is put in front of LLMs): ======")
        self.num_multi_query_token = num_multi_query_token
        self.multi_fusion_type = multi_fusion_type
        self.max_hidden_size = max(self.acoustic_encoder.hidden_size, self.visual_encoder.hidden_size)
        self.multi_audio_embs = nn.Linear(self.acoustic_encoder.hidden_size, self.max_hidden_size)
        self.multi_video_embs = nn.Linear(self.visual_encoder.hidden_size,   self.max_hidden_size)

        if self.multi_fusion_type == "qformer":
            encoder_config = BertConfig.from_pretrained("models/bert-base-uncased")
            self.multi_position_embedding = nn.Embedding(264, self.max_hidden_size)
            self.multi_Qformer, self.multi_query_tokens = self.init_video_Qformer(num_query_token=self.num_multi_query_token,
                                                                                vision_width=self.max_hidden_size, 
                                                                                num_hidden_layers=2)
            self.multi_Qformer.cls = None
            self.multi_Qformer.bert.embeddings.word_embeddings = None
            self.multi_Qformer.bert.embeddings.position_embeddings = None
            for layer in self.multi_Qformer.bert.encoder.layer:
                layer.output = None
                layer.intermediate = None
            if frozen_multi_Qformer:
                for name, param in self.multi_Qformer.named_parameters():
                    param.requires_grad = False
                self.multi_query_tokens.requires_grad = False
                for name, param in self.multi_position_embedding.named_parameters():
                    param.requires_grad = False
                print("freeze: multi_Qformer")
            else:
                for name, param in self.multi_Qformer.named_parameters():
                    param.requires_grad = True
                self.multi_query_tokens.requires_grad = True
                for name, param in self.multi_position_embedding.named_parameters():
                    param.requires_grad = True
                print("trainable: multi_Qformer")
            multi_hidden_size = self.multi_Qformer.config.hidden_size
        elif self.multi_fusion_type == "attention":
            self.attention_mlp = nn.Linear(self.max_hidden_size * 2, self.max_hidden_size)
            self.fc_att = nn.Linear(self.max_hidden_size, 2)
            multi_hidden_size = self.max_hidden_size

        print("====== Loading multi_llama_proj: ======")
        self.multi_llama_proj = nn.Linear(multi_hidden_size, self.llama_model.config.hidden_size)
        if frozen_multi_llama_proj:
            for name, param in self.multi_llama_proj.named_parameters():
                param.requires_grad = False
            print("freeze: Multi Q-Former LLaMA proj")
        else:
            for name, param in self.multi_llama_proj.named_parameters():
                param.requires_grad = True
            print("trainable: Multi Q-Former LLaMA proj")

    def encode_image_token(self, image, raw_image):
        """图像编码为多 token：visual_encoder 输出后按 [b,t,q,h] 或 [b,t,h] 处理，再 image_llama_proj；返回 (image_hidden, inputs_llama)。"""
        device = image.device
        with self.maybe_autocast():
            frame_hidden_state = self.visual_encoder(image, raw_image).to(device)
            batch_size, time_length = frame_hidden_state.size()[:2]
            if len(frame_hidden_state.size()) == 4:
                frame_hidden_state = einops.rearrange(frame_hidden_state, "b t q h -> b (t q) h", b=batch_size, t=time_length)
            elif len(frame_hidden_state.size()) == 3:
                frame_hidden_state = frame_hidden_state.expand(-1, self.num_image_query_token, -1)
            image_hidden = frame_hidden_state
            inputs_llama = self.image_llama_proj(image_hidden)
        return image_hidden, inputs_llama

    def encode_image_mean(self, image, raw_image):
        """图像编码为单 token：visual_encoder 后对时间/空间维做 mean，再扩展为 num_image_query_token 个 token；返回 (None, inputs_llama)。"""
        device = image.device
        with self.maybe_autocast():
            hidden_state = self.visual_encoder(image, raw_image).to(device)
            if len(hidden_state.size()) == 4:
                hidden_state = hidden_state.squeeze(axis=1)
                hidden_state = torch.mean(hidden_state, axis=1)
            elif len(hidden_state.size()) == 3:
                hidden_state = hidden_state.squeeze(axis=1)
            inputs_llama = self.image_llama_proj(hidden_state)
            inputs_llama = torch.unsqueeze(inputs_llama, 1).expand(-1, self.num_image_query_token, -1)
        return None, inputs_llama

    def encode_image_merge(self, image, raw_image):
        """按 image_fusion_type 调用 encode_image_token 或 encode_image_mean。"""
        if self.image_fusion_type == "token":
            image_hiddens, image_llms = self.encode_image_token(image, raw_image)
        elif self.image_fusion_type == "mean":
            image_hiddens, image_llms = self.encode_image_mean(image, raw_image) 
        return image_hiddens, image_llms

    def encode_video_qformer(self, video, raw_video):
        """视频经 visual_encoder + 位置编码 + video Q-Former 压缩为 num_video_query_token 个 token；返回 (store_hidden_state, inputs_llama)。"""
        device = video.device
        with self.maybe_autocast():
            frame_hidden_state = self.visual_encoder(video, raw_video).to(device)
            batch_size, time_length = frame_hidden_state.size()[:2]

            store_hidden_state = ""
            if len(frame_hidden_state.size()) == 4:
                store_hidden_state = einops.rearrange(frame_hidden_state, 'b t q h -> b (t q) h', b=batch_size, t=time_length)
            elif len(frame_hidden_state.size()) == 3:
                store_hidden_state = frame_hidden_state

            if len(frame_hidden_state.size()) == 4:
                position_ids = torch.arange(time_length, dtype=torch.long, device=device)
                position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
                frame_position_embeddings = self.video_frame_position_embedding(position_ids)
                frame_position_embeddings = frame_position_embeddings.unsqueeze(-2)
                frame_hidden_state = frame_position_embeddings + frame_hidden_state
                frame_hidden_state = einops.rearrange(frame_hidden_state, "b t q h -> b (t q) h", b=batch_size, t=time_length)
            elif len(frame_hidden_state.size()) == 3:
                position_ids = torch.arange(time_length, dtype=torch.long, device=device)
                position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
                frame_position_embeddings = self.video_frame_position_embedding(position_ids) # [b, t, 768]
                frame_hidden_state = frame_hidden_state + frame_position_embeddings

            frame_atts = torch.ones(frame_hidden_state.size()[:-1], dtype=torch.long).to(device)
            video_query_tokens = self.video_query_tokens.expand(frame_hidden_state.shape[0], -1, -1)
            video_query_output = self.video_Qformer.bert(
                query_embeds=video_query_tokens,
                encoder_hidden_states=frame_hidden_state,
                encoder_attention_mask=frame_atts,
                return_dict=True,
                )
            video_hidden = video_query_output.last_hidden_state
            inputs_llama = self.affectgpt_proj(video_hidden)
        return store_hidden_state, inputs_llama

    def encode_video_mean(self, video, raw_video):
        """视频经 visual_encoder 后对时间/空间维做 mean，再投影并扩展为 num_video_query_token 个 token；返回 (store_hidden_state, inputs_llama)。"""
        device = video.device
        with self.maybe_autocast():
            hidden_state = self.visual_encoder(video, raw_video).to(device)
            batch_size, time_length = hidden_state.size()[:2]
            store_hidden_state = ""
            if len(hidden_state.size()) == 4:
                store_hidden_state = einops.rearrange(hidden_state, "b t q h -> b (t q) h", b=batch_size, t=time_length)
            elif len(hidden_state.size()) == 3:
                store_hidden_state = hidden_state
            if len(hidden_state.size()) == 4:
                hidden_state = torch.mean(hidden_state, axis=2)
                hidden_state = torch.mean(hidden_state, axis=1)
            elif len(hidden_state.size()) == 3:
                hidden_state = torch.mean(hidden_state, axis=1)
            inputs_llama = self.affectgpt_proj(hidden_state)
            inputs_llama = torch.unsqueeze(inputs_llama, 1).expand(-1, self.num_video_query_token, -1)
        return store_hidden_state, inputs_llama

    def encode_video_attention(self, video, raw_video):
        """视频经 visual_encoder + attention 加权融合为单向量，再投影并扩展为 num_video_query_token 个 token；返回 (store_hidden_state, inputs_llama)。"""
        device = video.device
        with self.maybe_autocast():
            hidden_state = self.visual_encoder(video, raw_video).to(device)
            batch_size, time_length = hidden_state.size()[:2]
            store_hidden_state = ""
            if len(hidden_state.size()) == 4:
                store_hidden_state = einops.rearrange(hidden_state, "b t q h -> b (t q) h", b=batch_size, t=time_length)
            elif len(hidden_state.size()) == 3:
                store_hidden_state = hidden_state
            if len(hidden_state.size()) == 4:
                hidden_state = torch.mean(hidden_state, axis=2)
            attention = self.video_attention_mlp(hidden_state)
            hidden_state = einops.rearrange(hidden_state, "b t h -> b h t", b=batch_size, t=time_length)
            fused_feat = torch.matmul(hidden_state, attention)
            fused_feat = fused_feat.squeeze(axis=2)
            inputs_llama = self.affectgpt_proj(fused_feat)
            inputs_llama = torch.unsqueeze(inputs_llama, 1).expand(-1, self.num_video_query_token, -1)
        return store_hidden_state, inputs_llama

    def encode_video_merge(self, video, raw_video):
        """按 video_fusion_type 调用 encode_video_qformer / encode_video_mean / encode_video_attention。"""
        if self.video_fusion_type == "qformer":
            frame_hiddens, frame_llms = self.encode_video_qformer(video, raw_video)
        elif self.video_fusion_type == "attention":
            frame_hiddens, frame_llms = self.encode_video_attention(video, raw_video)
        elif self.video_fusion_type == "mean":
            frame_hiddens, frame_llms = self.encode_video_mean(video, raw_video)
        return frame_hiddens, frame_llms

        """音频经 acoustic_encoder + 位置编码 + audio Q-Former，得到 num_audio_query_token 个 token；返回 (store_hidden_state, inputs_llama)。"""
        device = audio.device
        with self.maybe_autocast():
            audio_hidden_state = self.acoustic_encoder(audio, raw_audio).to(device)
            batch_size, time_length = audio_hidden_state.size()[:2]
            store_hidden_state = audio_hidden_state

            position_ids = torch.arange(time_length, dtype=torch.long, device=device)
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
            audio_position_embeddings = self.audio_position_embedding(position_ids) # [b, t, 1024]
            audio_hidden_state = audio_hidden_state + audio_position_embeddings

            frame_atts = torch.ones(audio_hidden_state.size()[:-1], dtype=torch.long).to(device)
            audio_query_tokens = self.audio_query_tokens.expand(audio_hidden_state.shape[0], -1, -1)
            audio_query_output = self.audio_Qformer.bert(
                query_embeds=audio_query_tokens,
                encoder_hidden_states=audio_hidden_state,
                encoder_attention_mask=frame_atts,
                return_dict=True,
            )
            audio_hidden = audio_query_output.last_hidden_state
            inputs_llama = self.audio_llama_proj(audio_hidden)
        return store_hidden_state, inputs_llama

    def encode_audio_mean(self, audio, raw_audio):
        """音频经 acoustic_encoder 后对时间维 mean，再投影并扩展为 num_audio_query_token 个 token；返回 (store_hidden_state, inputs_llama)。"""
        device = audio.device
        with self.maybe_autocast():
            hidden_state = self.acoustic_encoder(audio, raw_audio).to(device)
            store_hidden_state = hidden_state
            hidden_state = torch.mean(hidden_state, axis=1)
            inputs_llama = self.audio_llama_proj(hidden_state)
            inputs_llama = torch.unsqueeze(inputs_llama, 1).expand(-1, self.num_audio_query_token, -1)
        return store_hidden_state, inputs_llama

    def encode_audio_attention(self, audio, raw_audio):
        """音频经 acoustic_encoder + attention 加权融合为单向量，再投影并扩展为 num_audio_query_token 个 token；返回 (store_hidden_state, inputs_llama)。"""
        device = audio.device
        with self.maybe_autocast():
            hidden_state = self.acoustic_encoder(audio, raw_audio).to(device)
            batch_size, time_length = hidden_state.size()[:2]
            store_hidden_state = hidden_state
            attention = self.audio_attention_mlp(hidden_state)
            hidden_state = einops.rearrange(hidden_state, "b t h -> b h t", b=batch_size, t=time_length)
            fused_feat = torch.matmul(hidden_state, attention)
            fused_feat = fused_feat.squeeze(axis=2)
            inputs_llama = self.audio_llama_proj(fused_feat)
            inputs_llama = torch.unsqueeze(inputs_llama, 1).expand(-1, self.num_audio_query_token, -1)
        return store_hidden_state, inputs_llama

    def encode_audio_merge(self, audio, raw_audio):
        """按 audio_fusion_type 调用 encode_audio_qformer / encode_audio_mean / encode_audio_attention。"""
        if self.audio_fusion_type == "qformer":
            audio_hiddens, audio_llms = self.encode_audio_qformer(audio, raw_audio)
        elif self.audio_fusion_type == "attention":
            audio_hiddens, audio_llms = self.encode_audio_attention(audio, raw_audio)
        elif self.audio_fusion_type == "mean":
            audio_hiddens, audio_llms = self.encode_audio_mean(audio, raw_audio)
        return audio_hiddens, audio_llms

    def encode_multi_qformer(self, video_hidden_state, audio_hidden_state):
        """将 video/audio 的 hidden_state 对齐维度后拼接，加位置编码再经 multi Q-Former，得到 num_multi_query_token 个 token；返回 (multi_hidden, inputs_llama)。"""
        device = video_hidden_state.device
        with self.maybe_autocast():
            video_hidden_state = self.multi_video_embs(video_hidden_state)
            audio_hidden_state = self.multi_audio_embs(audio_hidden_state)
            multi_hidden_state = torch.concat([video_hidden_state, audio_hidden_state], axis=1)
            batch_size, time_length = multi_hidden_state.size()[:2]

            position_ids = torch.arange(time_length, dtype=torch.long, device=device)
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
            multi_position_embeddings = self.multi_position_embedding(position_ids) # [b, ta+tv, maxdim]
            multi_hidden_state = multi_hidden_state + multi_position_embeddings

            frame_atts = torch.ones(multi_hidden_state.size()[:-1], dtype=torch.long).to(device)
            multi_query_tokens = self.multi_query_tokens.expand(multi_hidden_state.shape[0], -1, -1)
            multi_query_output = self.multi_Qformer.bert(
                query_embeds=multi_query_tokens,
                encoder_hidden_states=multi_hidden_state,
                encoder_attention_mask=frame_atts,
                return_dict=True,
            )
            multi_hidden = multi_query_output.last_hidden_state

            # + multi_llama_proj
            inputs_llama = self.multi_llama_proj(multi_hidden)
    
        return multi_hidden, inputs_llama

    def encode_multi_attention(self, video_hidden_state, audio_hidden_state):
        """多模态融合（attention）：video/audio 先 time mean，对齐维度后拼接，经 attention_mlp+fc_att 做加权融合，再 multi_llama_proj；返回 (multi_hidden, inputs_llama)。"""
        device = video_hidden_state.device
        with self.maybe_autocast():
            video_hidden_state = torch.mean(video_hidden_state, axis=1)
            audio_hidden_state = torch.mean(audio_hidden_state, axis=1) # [b, featdim2]
            video_hidden_state = self.multi_video_embs(video_hidden_state) # [b, maxdim]
            audio_hidden_state = self.multi_audio_embs(audio_hidden_state) # [b, maxdim]

            multi_hidden_state = torch.concat([video_hidden_state, audio_hidden_state], axis=1) # [b, maxdim * 2]
            attention = self.attention_mlp(multi_hidden_state) # [b, maxdim]
            attention = self.fc_att(attention)  # [b, 2]
            attention = torch.unsqueeze(attention, 2) # [b, 2, 1]

            multi_hidden2 = torch.stack([video_hidden_state, audio_hidden_state], dim=2) # [b, maxdim, 2]
            fused_feat = torch.matmul(multi_hidden2, attention)  # [b, maxdim, 1]
            multi_hidden  = fused_feat.squeeze(axis=2) # [b, maxdim]

            # + multi_llama_proj
            inputs_llama = self.multi_llama_proj(multi_hidden) # [b, llmdim]
            inputs_llama = torch.unsqueeze(inputs_llama, 1).expand(-1, self.num_multi_query_token, -1) # [b, 16, llmdim]
    
        return multi_hidden, inputs_llama
    
    def encode_multi_merge(self, video_hidden_state, audio_hidden_state):
        """按 multi_fusion_type 调用 encode_multi_qformer 或 encode_multi_attention，返回 (multi_hiddens, multi_llms)。"""
        if self.multi_fusion_type == "qformer":
            multi_hiddens, multi_llms = self.encode_multi_qformer(video_hidden_state, audio_hidden_state)
        elif self.multi_fusion_type == "attention":
            multi_hiddens, multi_llms = self.encode_multi_attention(video_hidden_state, audio_hidden_state)
        return multi_hiddens, multi_llms

    def forward(self, samples):
        """编码 samples 中的 frames/faces/audios/images，按 input_ids 占位符替换为对应 embedding，送入 LLM 计算 loss；若含 MULTI 占位则做 multi 融合。"""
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
        # 方向一 LoRA-ESC：返回多模态融合后的情绪特征（multi 路 mean），供对比损失使用
        if multi_llms is not None:
            out["emotion_embeddings"] = multi_llms.mean(dim=1)
        return out

    @classmethod
    def from_config(cls, cfg):
        """从配置构建 AffectGPT；支持 ckpt/ckpt_2/ckpt_3 依次加载预训练权重（后者覆盖前者）。"""
        visual_encoder_name = cfg.get("visual_encoder", "xxx")
        acoustic_encoder_name = cfg.get("acoustic_encoder", "xxx")
        llama_model_name = cfg.get("llama_model", "xxx")
        multi_fusion_type = cfg.get("multi_fusion_type", "attention")
        video_fusion_type = cfg.get("video_fusion_type", "qformer")
        audio_fusion_type = cfg.get("audio_fusion_type", "qformer")
        image_fusion_type = cfg.get("image_fusion_type", "token")

        frozen_video_Qformer = cfg.get("frozen_video_Qformer", False)
        frozen_video_proj = cfg.get("frozen_video_proj", False)
        frozen_audio_Qformer    = cfg.get("frozen_audio_Qformer", False)
        frozen_audio_proj = cfg.get("frozen_audio_proj", False)
        frozen_multi_Qformer    = cfg.get("frozen_multi_Qformer", False)
        frozen_multi_llama_proj = cfg.get("frozen_multi_llama_proj", False)
        frozen_llm = cfg.get("frozen_llm", False)
        lora_r = cfg.get("lora_r", 16)
        use_hierarchical_lora = cfg.get("use_hierarchical_lora", False)
        lora_select_ratio = cfg.get("lora_select_ratio", 0.33)

        num_audio_query_token = cfg.get("num_audio_query_token", "xxx")
        num_video_query_token = cfg.get("num_video_query_token", "xxx")
        num_multi_query_token = cfg.get("num_multi_query_token", "xxx")
        num_image_query_token = cfg.get("num_image_query_token", "xxx")

        model = cls(
            visual_encoder_name=visual_encoder_name,
            acoustic_encoder_name=acoustic_encoder_name,
            llama_model_name=llama_model_name,
            frozen_video_proj=frozen_video_proj,
            frozen_audio_proj=frozen_audio_proj,
            frozen_multi_llama_proj=frozen_multi_llama_proj,
            frozen_video_Qformer=frozen_video_Qformer,
            frozen_audio_Qformer=frozen_audio_Qformer,
            frozen_multi_Qformer=frozen_multi_Qformer,
            frozen_llm=frozen_llm,
            lora_r=lora_r,
            use_hierarchical_lora=use_hierarchical_lora,
            lora_select_ratio=lora_select_ratio,
            num_video_query_token=num_video_query_token,
            num_audio_query_token=num_audio_query_token,
            num_multi_query_token=num_multi_query_token,
            num_image_query_token=num_image_query_token,
            multi_fusion_type=multi_fusion_type,
            video_fusion_type=video_fusion_type,
            audio_fusion_type=audio_fusion_type,
            image_fusion_type=image_fusion_type,
        )

        ckpt_path = cfg.get("ckpt", "")
        if ckpt_path:
            print("Load first Checkpoint: {}".format(ckpt_path))
            # ckpt = torch.load(ckpt_path, map_location="cpu")
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt['model'], strict=False)
            
        ckpt_path_2 = cfg.get("ckpt_2", "")
        if ckpt_path_2:
            print("Load second Checkpoint: {}".format(ckpt_path_2))
            # ckpt = torch.load(ckpt_path_2, map_location="cpu")
            ckpt = torch.load(ckpt_path_2, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt['model'], strict=False)

        ckpt_path_3 = cfg.get("ckpt_3", "")
        if ckpt_path_3:
            print("Load third Checkpoint: {}".format(ckpt_path_3))
            # ckpt = torch.load(ckpt_path_3, map_location="cpu")
            ckpt = torch.load(ckpt_path_3, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt['model'], strict=False)
        
        return model

    