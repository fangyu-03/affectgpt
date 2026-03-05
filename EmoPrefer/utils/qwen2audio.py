"""
Qwen2-Audio 音频理解 backbone 封装（EmoPrefer.utils）。

基于 HuggingFace 的 Qwen2AudioForConditionalGeneration 与 AutoProcessor：音频由 func_read_audio 读入，
与文本 prompt 组成 conversation，经 apply_chat_template 与 processor(text, audios) 编码后生成，
解码时只取新 token（去掉 input_ids 长度）得到回复。
与其它 backbone 统一使用 func_calling_sample(audio_path, video_path, prompt, input_type) 接口；
本实现使用 audio_path，video_path、input_type 未使用。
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

from io import BytesIO
from urllib.request import urlopen
import librosa
from transformers import Qwen2AudioForConditionalGeneration, AutoProcessor

from utils.common import *


class QWEN2AUDIO:
    """Qwen2-Audio 音频+文本条件生成模型封装，支持单样本推理。"""

    def __init__(self, model_path):
        """从 model_path 加载 AutoProcessor 与 Qwen2AudioForConditionalGeneration，device_map='cuda'。"""
        print ('initial qwen2audio model')
        processor = AutoProcessor.from_pretrained(model_path)
        model = Qwen2AudioForConditionalGeneration.from_pretrained(model_path, device_map="cuda")

        self.model = model
        self.processor = processor

    def func_read_audio(self, audio_path):
        """将本地音频文件读入为 BytesIO，供 processor / librosa 使用；若为 URL 可改为 urlopen 读入。"""
        with open(audio_path, 'rb') as f:
            audio_data = BytesIO(f.read())
        return audio_data

    def func_calling_sample(self, audio_path, video_path, prompt, input_type):
        """
        单样本推理：将 audio_path 与 prompt 组成 conversation，经 processor 编码后生成并只解码新 token。

        video_path、input_type 未使用。音频按 processor 的 sampling_rate 用 librosa 加载为波形列表。
        """
        conversation = [
            {"role": "user", "content": [
                {"type": "audio", "audio_url": audio_path},
                {"type": "text", "text": prompt},
            ]},
        ]

        text = self.processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False)
        # 从 conversation 中取出 type=="audio" 的条目，按 processor 采样率用 librosa 加载为波形
        audios = []
        for message in conversation:
            if isinstance(message["content"], list):
                for ele in message["content"]:
                    if ele["type"] == "audio":
                        audios.append(
                            librosa.load(
                                self.func_read_audio(ele['audio_url']),
                                sr=self.processor.feature_extractor.sampling_rate)[0]
                        )

        inputs = self.processor(text=text, audios=audios, return_tensors="pt", padding=True)
        inputs = inputs.to("cuda")

        generate_ids = self.model.generate(**inputs, max_new_tokens=512)
        # 只解码新生成部分
        generate_ids = generate_ids[:, inputs.input_ids.size(1):]
        response = self.processor.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        response = response.replace('\n', ' ').replace('\t', ' ').strip()
        print (response)
        return response


        