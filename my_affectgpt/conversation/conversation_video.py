"""
视频/多模态对话与推理（my_affectgpt.conversation）。

提供：对话分隔风格（SeparatorStyle）、对话历史与 prompt 拼接（Conversation）、
自定义停止词（StoppingCriteriaSub）、默认对话模板（default_conversation）、
以及推理用 Chat 类（多模态占位符替换、embed 注入、generate、回复解析）。
"""

import re
import copy
import dataclasses
from enum import auto, Enum
from typing import List, Tuple, Any
from PIL import Image
import numpy as np

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaTokenizer
from transformers import StoppingCriteria, StoppingCriteriaList
from my_affectgpt.common.registry import registry
from my_affectgpt.processors import Blip2ImageEvalProcessor
from my_affectgpt.processors.video_processor import ToTHWC, ToUint8, load_video, load_face
from my_affectgpt.models.ImageBind.data import load_audio, transform_audio
from my_affectgpt.datasets.builders.image_text_pair_builder import *
import config


class SeparatorStyle(Enum):
    """对话轮次分隔风格：SINGLE 用单一 sep，TWO 用 sep 与 sep2 交替。"""
    SINGLE = auto()
    TWO = auto()


@dataclasses.dataclass
class Conversation:
    """维护完整对话历史（system、roles、messages），提供 get_prompt 拼接、append_message、copy、dict。"""
    system: str
    roles: List[str]
    messages: List[List[str]]
    offset: int
    sep_style: SeparatorStyle = SeparatorStyle.SINGLE
    sep: str = "###"
    sep2: str = None

    skip_next: bool = False
    conv_id: Any = None

    def get_prompt(self):
        """按 sep_style 将 system + 各轮 role: message 用 sep（及 sep2）拼成完整 prompt 字符串。"""
        if self.sep_style == SeparatorStyle.SINGLE:
            ret = self.system + self.sep
            for role, message in self.messages:
                if message:
                    ret += role + ": " + message + self.sep
                else:
                    ret += role + ":"
            return ret
        elif self.sep_style == SeparatorStyle.TWO:
            seps = [self.sep, self.sep2]
            ret = self.system + seps[0]
            for i, (role, message) in enumerate(self.messages):
                if message:
                    ret += role + ": " + message + seps[i % 2]
                else:
                    ret += role + ":"
            return ret
        else:
            raise ValueError(f"Invalid style: {self.sep_style}")

    def append_message(self, role, message):
        """追加一轮 (role, message)。"""
        self.messages.append([role, message])

    def copy(self):
        """深拷贝一份 Conversation（messages 为新列表）。"""
        return Conversation(
            system=self.system,
            roles=self.roles,
            messages=[[x, y] for x, y in self.messages],
            offset=self.offset,
            sep_style=self.sep_style,
            sep=self.sep,
            sep2=self.sep2,
            conv_id=self.conv_id)

    def dict(self):
        """转为包含 system、roles、messages、offset、sep、sep2、conv_id 的 dict。"""
        return {
            "system": self.system,
            "roles": self.roles,
            "messages": self.messages,
            "offset": self.offset,
            "sep": self.sep,
            "sep2": self.sep2,
            "conv_id": self.conv_id,
        }


class StoppingCriteriaSub(StoppingCriteria):
    """当 input_ids 末尾与任一 stop 序列完全匹配时返回 True，用于生成时提前停止。"""

    def __init__(self, stops=[], encounters=1):
        super().__init__()
        self.stops = stops

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor):
        for stop in self.stops:
            if torch.all((stop == input_ids[0][-len(stop):])).item():
                return True
        return False


default_conversation = Conversation(
    system="",
    roles=("Human", "Assistant"),
    messages=[],
    offset=0,
    sep_style=SeparatorStyle.SINGLE,
    sep="###",
)


class Chat:
    """推理用对话封装：将 prompt 中多模态占位符替换为对应 token 数、embed 注入后 generate，并解析出 Assistant 回复。"""

    def __init__(self, model, model_cfg, device='cuda:0'):
        self.device = device
        self.model = model
        self.tokenizer = model.llama_tokenizer

        id_tre_jin = self.tokenizer('###', add_special_tokens=False)['input_ids'][0]
        id_two_jin = self.tokenizer('a##', add_special_tokens=False)['input_ids'][1]
        id_one_jin = self.tokenizer('a#', add_special_tokens=False)['input_ids'][1]
        stop_words_ids = [
            torch.tensor([self.tokenizer.eos_token_id]).to(self.device),
            torch.tensor([id_tre_jin]).to(self.device),
            torch.tensor([id_two_jin, id_one_jin]).to(self.device),
            torch.tensor([id_one_jin, id_two_jin]).to(self.device),
        ]
        self.stopping_criteria = StoppingCriteriaList([StoppingCriteriaSub(stops=stop_words_ids)])
        self.num_video_query_token = model_cfg.num_video_query_token
        self.num_audio_query_token = model_cfg.num_audio_query_token
        self.num_multi_query_token = model_cfg.num_multi_query_token
        self.num_image_query_token = model_cfg.num_image_query_token

    def to_token_ids(self, text, max_length):
        """将文本 tokenize 为 input_ids，padding=longest，截断到 max_length。"""
        input_ids = self.tokenizer(text,
                                   return_tensors="pt",
                                   padding="longest",
                                   max_length=max_length,
                                   truncation=True,
                                   add_special_tokens=False).input_ids[0]
        return input_ids

    def replace_token_for_multimodal(self, prompt):
        """将 prompt 中各类 PATCH_TOKEN 占位符按对应 query token 数量重复替换。"""
        replace_token = config.DEFAULT_FRAME_PATCH_TOKEN * self.num_video_query_token
        prompt = prompt.replace(config.DEFAULT_FRAME_PATCH_TOKEN, replace_token)
        replace_token = config.DEFAULT_FACE_PATCH_TOKEN * self.num_video_query_token
        prompt = prompt.replace(config.DEFAULT_FACE_PATCH_TOKEN, replace_token)
        replace_token = config.DEFAULT_AUDIO_PATCH_TOKEN * self.num_audio_query_token
        prompt = prompt.replace(config.DEFAULT_AUDIO_PATCH_TOKEN, replace_token)
        replace_token = config.DEFAULT_MULTI_PATCH_TOKEN * self.num_multi_query_token
        prompt = prompt.replace(config.DEFAULT_MULTI_PATCH_TOKEN, replace_token)
        replace_token = config.DEFAULT_IMAGE_PATCH_TOKEN * self.num_image_query_token
        prompt = prompt.replace(config.DEFAULT_IMAGE_PATCH_TOKEN, replace_token)
        return prompt

    def postprocess_audio(self, sample_data):
        """将 sample 中 audio/raw_audio 送入 model.encode_audio_merge，返回 (audio_hiddens, audio_llms)；无音频则 (None, None)。"""
        if sample_data['audio'] is None:
            return None, None
        
        audio = sample_data['audio'].unsqueeze(0).to(self.device)
        raw_audio = sample_data['raw_audio'].unsqueeze(0).to(self.device)
        audio_hiddens, audio_llms = self.model.encode_audio_merge(audio, raw_audio)
        return audio_hiddens, audio_llms

    def postprocess_face(self, sample_data):
        """将 face/raw_face 送入 encode_video_merge，返回 (face_hiddens, face_llms)；无则 (None, None)。"""
        if sample_data['face'] is None:
            return None, None
        
        face = sample_data['face'].unsqueeze(0).to(self.device)
        raw_face = sample_data['raw_face'].unsqueeze(0).to(self.device)
        face_hiddens, face_llms = self.model.encode_video_merge(face, raw_face)
        return face_hiddens, face_llms

    def postprocess_frame(self, sample_data):
        """将 frame/raw_frame 送入 encode_video_merge，返回 (frame_hiddens, frame_llms)；无则 (None, None)。"""
        if sample_data['frame'] is None:
            return None, None
        
        video = sample_data['frame'].unsqueeze(0).to(self.device)
        raw_video = sample_data['raw_frame'].unsqueeze(0).to(self.device)
        frame_hiddens, frame_llms = self.model.encode_video_merge(video, raw_video)
        return frame_hiddens, frame_llms

    def postprocess_image(self, sample_data):
        """将 image/raw_image 送入 encode_image_merge，返回 (image_hiddens, image_llms)；无则 (None, None)。"""
        if sample_data['image'] is None:
            return None, None
        
        image = sample_data['image'].unsqueeze(0).to(self.device)
        raw_image = sample_data['raw_image'].unsqueeze(0).to(self.device)
        image_hiddens, image_llms = self.model.encode_image_merge(image, raw_image)
        return image_hiddens, image_llms

    def postprocess_multi(self, video_hiddens, audio_hiddens):
        """将视频与音频 hiddens 送入 encode_multi_merge，返回 (multi_hiddens, multi_llms)；任一方为 None 则 (None, None)。"""
        if video_hiddens is None or audio_hiddens is None:
            return None, None

        multi_hiddens, multi_llms = self.model.encode_multi_merge(video_hiddens, audio_hiddens)
        return multi_hiddens, multi_llms

    def answer_sample(self, prompt, img_list, num_beams=1, temperature=1.0, do_sample=True, top_p=0.9,
                      max_new_tokens=1000, min_length=1, max_length=2000, repetition_penalty=1.0, length_penalty=1.0):
        """
        单样本推理：替换多模态占位符 -> tokenize -> 将占位符位置替换为 img_list 中的 embed -> llama generate -> 解码并截取 Assistant 回复（去 bos/eos/###）。
        """
        IMAGE_PATCH_TOKEN_ID = self.tokenizer.get_vocab()[config.DEFAULT_IMAGE_PATCH_TOKEN]
        AUDIO_PATCH_TOKEN_ID = self.tokenizer.get_vocab()[config.DEFAULT_AUDIO_PATCH_TOKEN]
        FRAME_PATCH_TOKEN_ID = self.tokenizer.get_vocab()[config.DEFAULT_FRAME_PATCH_TOKEN]
        FACE_PATCH_TOKEN_ID  = self.tokenizer.get_vocab()[config.DEFAULT_FACE_PATCH_TOKEN]
        MULTI_PATCH_TOKEN_ID = self.tokenizer.get_vocab()[config.DEFAULT_MULTI_PATCH_TOKEN]

        prompt = self.replace_token_for_multimodal(prompt)
        input_id = self.to_token_ids(prompt, max_length)
        print (prompt)

        current_max_len = len(input_id) + max_new_tokens
        if current_max_len - max_length > 0:
            print('Warning: The number of tokens in current conversation exceeds the max length. '
                'The model will not see the contexts outside the range.')
        begin_idx = max(0, current_max_len - max_length)
        input_id = input_id[begin_idx:]
        attention_mask = input_id.ne(self.tokenizer.pad_token_id).to(self.device)

        temp_input_id = copy.deepcopy(input_id).to(self.device)
        temp_input_id[temp_input_id == FRAME_PATCH_TOKEN_ID] = 0
        temp_input_id[temp_input_id == FACE_PATCH_TOKEN_ID]  = 0
        temp_input_id[temp_input_id == AUDIO_PATCH_TOKEN_ID] = 0
        temp_input_id[temp_input_id == MULTI_PATCH_TOKEN_ID] = 0
        temp_input_id[temp_input_id == IMAGE_PATCH_TOKEN_ID] = 0
        cur_input_embeds = self.model.llama_model.model.model.embed_tokens(temp_input_id)
        cur_input_ids = input_id

        cur_idx = 0
        for (patch_token_id, query_token_number, embeds) in [(FRAME_PATCH_TOKEN_ID, self.num_video_query_token, img_list['frame']),
                                                            (FACE_PATCH_TOKEN_ID,  self.num_video_query_token, img_list['face']),
                                                            (AUDIO_PATCH_TOKEN_ID, self.num_audio_query_token, img_list['audio']),
                                                            (MULTI_PATCH_TOKEN_ID, self.num_multi_query_token, img_list['multi']),
                                                            (IMAGE_PATCH_TOKEN_ID, self.num_image_query_token, img_list['image']),
                                                            ]:
            if (cur_input_ids == patch_token_id).sum() != 0:
                assert embeds is not None, f'Some input info is missing.'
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

        cur_input_embeds = cur_input_embeds.unsqueeze(0)
        attention_mask = attention_mask.unsqueeze(0)
        # 方向二 LoRA-MEF：施加门控残差（仅当 model 有 mef_gate 时，gate_scale 可学习）
        if hasattr(self.model, 'mef_gate') and img_list.get('audio') is not None and img_list.get('multi') is not None:
            audio_feat = img_list['audio'].mean(dim=1)
            text_feat = img_list['multi'].mean(dim=1)
            gate_residual = self.model.mef_gate(audio_feat, text_feat).unsqueeze(1)
            scale = self.model.gate_scale.clamp(0.0, 1.0)
            cur_input_embeds = cur_input_embeds + scale * gate_residual.to(cur_input_embeds.dtype)
        outputs = self.model.llama_model.generate(
            inputs_embeds=cur_input_embeds,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            stopping_criteria=self.stopping_criteria,
            num_beams=num_beams,
            do_sample=do_sample,
            min_length=min_length,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            length_penalty=length_penalty,
            temperature=temperature,
        )

        response = self.tokenizer.decode(outputs[0], add_special_tokens=False)
        if response.find(self.tokenizer.bos_token) != -1:
            response = response.split(self.tokenizer.bos_token)[1]
        if response.find(self.tokenizer.eos_token) != -1:
            response = response.split(self.tokenizer.eos_token)[0]
        response = response.rsplit('###', 1)[0]
        response = response.split('Assistant:')[-1].strip()
        return response
