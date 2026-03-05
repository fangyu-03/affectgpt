"""
Qwen2.5-Omni 多模态（音频/视频/文本）推理封装（EmoPrefer.utils）。

基于 HuggingFace 的 Qwen2_5OmniForConditionalGeneration 与 Qwen2_5OmniProcessor：根据 input_type
组装 system+user 的 message（audio/video/audiovideo/text 等），经 process_mm_info 与 processor 编码后
批量 generate，解码时只取新 token。支持 use_audio_in_video 与 temperature 消融（case1/2/3）。
依赖：transformers、qwen_omni_utils、utils.common（split_list_into_batch）。
"""

import os
import time
import math
import glob
import torch
import random
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score
import soundfile as sf

from transformers import Qwen2_5OmniForConditionalGeneration, Qwen2_5OmniProcessor
from qwen_omni_utils import process_mm_info

from utils.common import *


class QWEN25OMNI:
    """Qwen2.5-Omni 多模态模型封装，支持音频/视频/纯文本等多种 input_type 的批量推理。"""

    def __init__(self, model_root):
        """从 model_root 加载 Omni 模型与 processor，torch_dtype='auto'，device_map='cuda'，flash_attention_2。"""
        print ('initial qwen25omni model')

        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            model_root,
            torch_dtype="auto",
            device_map="cuda",
            attn_implementation="flash_attention_2",
        )
        processor = Qwen2_5OmniProcessor.from_pretrained(model_root)

        self.model = model
        self.processor = processor

    # 下方为按 input_type 拆分的另一种 message 构建方式（已注释，当前使用 generate_message 实现）
    # def generate_message(self, audio_path, video_path, prompt, input_type):
        
    #     assert input_type in ['audio', 'video', 'audiovideo']

    #     if input_type == 'audio':
    #         message = [
    #             {
    #                 "role": "system",
    #                 "content": [
    #                     {"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}
    #                 ],
    #             },
    #             {
    #                 "role": "user",
    #                 "content": [
    #                     {"type": "audio", "audio": audio_path},
    #                     {"type": "text",  "text": prompt},
    #                 ],
    #             }
    #         ]
    #         self.USE_AUDIO_IN_VIDEO = True

    #     elif input_type == 'video':
    #         message = [
    #             {
    #                 "role": "system",
    #                 "content": [
    #                     {"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}
    #                 ],
    #             },
    #             {
    #                 "role": "user",
    #                 "content": [
    #                     {"type": "video", "video": video_path},
    #                     {"type": "text", "text": prompt},
    #                 ],
    #             }
    #         ]
    #         self.USE_AUDIO_IN_VIDEO = False
            
    #     elif input_type == 'audiovideo':
    #         message = [
    #             {
    #                 "role": "system",
    #                 "content": [
    #                     {"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}
    #                 ],
    #             },
    #             {
    #                 "role": "user",
    #                 "content": [
    #                     {"type": "video", "video": video_path},
    #                     {"type": "text", "text": prompt},
    #                 ],
    #             }
    #         ]
    #         self.USE_AUDIO_IN_VIDEO = True

    #     return message

    def generate_message(self, audio_path, video_path, prompt, input_type):
        """
        根据 input_type 组装 [system, user] 的 message 列表，并设置 self.USE_AUDIO_IN_VIDEO。

        - audio/audiotext：user 含 type=audio(audio_path) + text(prompt)，USE_AUDIO_IN_VIDEO=True。
        - video/videotext：user 含 type=video(video_path) + text(prompt)，USE_AUDIO_IN_VIDEO=False。
        - audiovideo/audiovideotext：user 仅含 video + text（当前实现未单独传 audio_path），USE_AUDIO_IN_VIDEO=True。
        - text：user 仅含 text(prompt)，USE_AUDIO_IN_VIDEO=False。
        """
        if input_type in ['audio', 'audiotext']:
            message = [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "audio", "audio": audio_path},
                        {"type": "text",  "text": prompt},
                    ],
                }
            ]
            self.USE_AUDIO_IN_VIDEO = True

        elif input_type in ['video', 'videotext']:
            message = [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": video_path},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            self.USE_AUDIO_IN_VIDEO = False
            
        elif input_type in ['audiovideo', 'audiovideotext']:
            message = [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": video_path},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            self.USE_AUDIO_IN_VIDEO = True
        
        elif input_type in ['text']:
            message = [
                {
                    "role": "system",
                    "content": [
                        {"type": "text", "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."}
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            self.USE_AUDIO_IN_VIDEO = False

        return message

    def func_calling(self, whole_messages, temperature=None):
        """
        批量推理：将 whole_messages 按 batchsize=4 分批，每批 apply_chat_template + process_mm_info 后
        processor 编码，model.generate（可选 temperature 消融），只解码新 token 并拼接返回。

        temperature 为 None 或 case1/case2/case3 时对应不同采样温度（rebuttal 消融用）。
        """
        whole_responses = []

        batches_messages = split_list_into_batch(whole_messages, batchsize=4)
        for batch_messages in batches_messages:
            for message in batch_messages:
                print (message[0])
            text = self.processor.apply_chat_template(batch_messages, add_generation_prompt=True, tokenize=False)
            audios, images, videos = process_mm_info(batch_messages, use_audio_in_video=self.USE_AUDIO_IN_VIDEO)
            inputs = self.processor(text=text, audio=audios, images=images, videos=videos, return_tensors="pt", padding=True, use_audio_in_video=self.USE_AUDIO_IN_VIDEO)
            inputs = inputs.to(self.model.device).to(self.model.dtype)
            # 消融：不同 temperature 对应不同生成参数
            if temperature is None:
                generated_ids = self.model.generate(**inputs, use_audio_in_video=self.USE_AUDIO_IN_VIDEO, return_audio=False)
            elif temperature == 'case1':
                generated_ids = self.model.generate(**inputs, use_audio_in_video=self.USE_AUDIO_IN_VIDEO, return_audio=False, temperature=0.7)
            elif temperature == 'case2':
                generated_ids = self.model.generate(**inputs, use_audio_in_video=self.USE_AUDIO_IN_VIDEO, return_audio=False, temperature=1.0)
            elif temperature == 'case3':
                generated_ids = self.model.generate(**inputs, use_audio_in_video=self.USE_AUDIO_IN_VIDEO, return_audio=False, temperature=1.3)
            # 只保留新生成部分，去掉输入 prompt 对应 token
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            batch_responses = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            whole_responses.extend(batch_responses)

            print (text[0], batch_responses[0])
        return whole_responses

