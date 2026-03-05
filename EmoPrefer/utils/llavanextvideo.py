"""
LLaVA-NeXT-Video 视频理解 backbone 封装（EmoPrefer.utils）。

基于 HuggingFace transformers 的 LlavaNextVideoForConditionalGeneration 与 LlavaNextVideoProcessor：
视频由 processor 按 apply_chat_template 处理（如 num_frames=8），与文本 prompt 一起送入 model.generate，
解码时只取新生成部分（跳过 input_ids 长度）得到回复文本。
与其它 backbone 统一使用 func_calling_sample(audio_path, video_path, prompt, input_type) 接口。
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

from utils.common import *

import sys
sys.path.append('../')

import av
import torch
import numpy as np
from huggingface_hub import hf_hub_download
from transformers import LlavaNextVideoProcessor, LlavaNextVideoForConditionalGeneration


class LLAVANEXTVIDEO:
    """LLaVA-NeXT-Video 视频+文本条件生成模型封装，支持单样本推理。"""

    def __init__(self, model_root):
        """从 `model_root` 加载预训练模型与 processor，float16、low_cpu_mem_usage 并移至 cuda。"""
        print ('initial LLaVA-NeXT-Video model')

        model = LlavaNextVideoForConditionalGeneration.from_pretrained(
            model_root,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            # use_flash_attention_2=True,
        ).to('cuda')

        processor = LlavaNextVideoProcessor.from_pretrained(model_root)

        self.model = model
        self.processor = processor

    def func_calling_sample(self, audio_path, video_path, prompt, input_type):
        """
        单样本推理：将 video_path 与 prompt 组成 chat messages，经 processor 编码后生成并只解码新 token。

        audio_path、input_type 未使用，仅为接口统一保留。视频由 processor 内部抽帧（如 num_frames=8）。
        返回解码后的字符串（仅模型生成部分，不含输入 prompt）。
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "video", "path": video_path},
                    {"type": "text", "text": prompt},
                ],
            },
        ]

        inputs = self.processor.apply_chat_template(messages, num_frames=8, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        inputs = inputs.to('cuda')
        output = self.model.generate(**inputs, max_new_tokens=512)
        # 只解码新生成部分，去掉输入 prompt 对应的 token
        output = self.processor.decode(output[0][len(inputs.input_ids[0]):], skip_special_tokens=True)
        print (output)

        return output







