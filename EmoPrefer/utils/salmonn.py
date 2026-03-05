"""
SALMONN 音频理解 backbone 封装（EmoPrefer.utils）。

基于 SALMONN 的 SALMONN 模型（Whisper + BEATs + Vicuna）：仅支持音频输入，经 model.generate(audio_path, prompt, max_length=300)
在 float16 autocast 下生成回复。不支持很长 prompt，长 prompt 时可能异常。与其它 backbone 统一使用
func_calling_sample(audio_path, video_path, prompt, input_type)；video_path、input_type 未使用。模型路径在 __init__ 内写死。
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

from SALMONN.model import SALMONN


class SALMONNLZ:
    """SALMONN 音频+文本生成模型封装，支持单样本推理；仅使用音频，不支持视频。"""

    def __init__(self, ):
        """加载固定路径的 whisper、BEATs、salmonn_7b、vicuna，low_resource=False，移至 cuda 并 eval。"""
        print ('initial salmonn model')

        whisper_path = 'SALMONN/models/whisper-large-v2'
        beats_path = 'SALMONN/models/BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt'
        ckpt_path = 'SALMONN/models/salmonn_7b.pth'
        vicuna_path = 'SALMONN/models/vicuna-7b-v1.5'

        model = SALMONN(
            ckpt=ckpt_path,
            whisper_path=whisper_path,
            beats_path=beats_path,
            vicuna_path=vicuna_path,
            low_resource=False
        )
        model.to('cuda')
        model.eval()

        self.model = model

    def func_calling_sample(self, audio_path, video_path, prompt, input_type):
        """
        单样本推理：对 audio_path 与 prompt 调用 model.generate（max_length=300），float16 autocast，取返回列表首元素为回复。

        video_path、input_type 未使用。SALMONN 不支持很长 prompt，异常时返回空字符串。
        """
        try:
            with torch.amp.autocast('cuda', dtype=torch.float16):
                response = self.model.generate(audio_path, max_length=300,
                        prompt=prompt,
                        device='cuda')[0]
                response = response.replace('\n', ' ').replace('\t', ' ').strip()
        except Exception:
            response = ""

        print (response)
        return response
