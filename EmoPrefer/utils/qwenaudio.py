"""
Qwen-Audio-Chat 音频理解 backbone 封装（EmoPrefer.utils）。

基于 Qwen-main/qwen-audio-chat 的 AutoModelForCausalLM（trust_remote_code）：音频路径与文本 prompt
经 tokenizer.from_list_format([audio, text]) 组成 query，再通过 model.chat 得到回复。
与其它 backbone 统一使用 func_calling_sample(audio_path, video_path, prompt, input_type) 接口；
本实现使用 audio_path 与 prompt，video_path、input_type 未使用。模型路径在 __init__ 内写死。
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

from transformers import AutoModelForCausalLM, AutoTokenizer


class QWENAUDIO:
    """Qwen-Audio-Chat 音频+文本对话模型封装，支持单样本推理（model.chat）。"""

    def __init__(self, ):
        """加载固定 ckpt（qwen-audio-chat），trust_remote_code=True，device_map='cuda'，eval 模式。"""
        print ('initial qwenaudio model')

        model_root = 'Qwen-main/qwen-audio-chat'
        tokenizer = AutoTokenizer.from_pretrained(model_root, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(model_root, device_map="cuda", trust_remote_code=True).eval()

        self.tokenizer = tokenizer
        self.model = model

    def func_calling_sample(self, audio_path, video_path, prompt, input_type):
        """
        单样本推理：用 tokenizer.from_list_format 将 audio_path 与 prompt 组成 query，调用 model.chat 得到回复。

        video_path、input_type 未使用。audio_path 可为本地路径或 URL。
        """
        query = self.tokenizer.from_list_format([
            {'audio': audio_path},
            {'text': prompt},
        ])

        response, history = self.model.chat(self.tokenizer, query=query, history=None)
        response = response.replace('\n', ' ').replace('\t', ' ').strip()
        print (response)
        return response
