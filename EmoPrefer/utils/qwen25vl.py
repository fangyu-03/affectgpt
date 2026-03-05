"""
Qwen2.5-VL 视频/图像理解 backbone 封装（EmoPrefer.utils）。

基于 HuggingFace 的 Qwen2_5_VLForConditionalGeneration 与 AutoProcessor：视频/图像经 process_vision_info
与 processor 编码，与文本 prompt 一起批量 generate，解码时只取新 token。视频参数为 max_pixels=360*420、fps=1.0。
依赖：transformers、qwen_vl_utils、utils.common（split_list_into_batch）。
"""

import os
import math
import time
import glob
import tqdm
import random
import torch
import argparse
import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import f1_score, accuracy_score
from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info

from utils.common import *


class QWEN25VL:
    """Qwen2.5-VL 视觉语言模型封装，支持视频/图像+文本的批量推理。"""

    def __init__(self, model_root):
        """从 model_root 加载 VL 模型与 processor，bfloat16、flash_attention_2、device_map='auto'；tokenizer padding_side='left' 以支持批量。"""
        print (f'initialize {model_root}')

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_root,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto",
        )
        processor = AutoProcessor.from_pretrained(model_root)
        processor.tokenizer.padding_side = "left"

        self.model = model
        self.processor = processor

    def generate_message(self, audio_path, video_path, prompt, input_type):
        """
        组装单条 [user] message：content 为 type=video（video_path，max_pixels=360*420，fps=1.0）+ type=text(prompt)。

        audio_path、input_type 未使用，仅为接口统一保留。
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": video_path,
                        "max_pixels": 360 * 420,
                        "fps": 1.0,
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return messages

    def func_calling(self, whole_messages):
        """
        批量推理：将 whole_messages 按 batchsize=8 分批，每批 apply_chat_template + process_vision_info 后
        processor 编码，model.generate(max_new_tokens=512)，只解码新 token 并拼接返回。
        """
        whole_responses = []
        batches_messages = split_list_into_batch(whole_messages, batchsize=8)
        for batch_messages in tqdm.tqdm(batches_messages):
            texts = [
                self.processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                for msg in batch_messages
            ]
            image_inputs, video_inputs = process_vision_info(batch_messages)
            inputs = self.processor(
                text=texts,
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda")

            generated_ids = self.model.generate(**inputs, max_new_tokens=512)
            # 只保留新生成部分
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            batch_responses = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            whole_responses.extend(batch_responses)
            print (texts[0], batch_responses[0])
        return whole_responses

