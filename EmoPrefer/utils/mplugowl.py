"""
mPLUG-Owl 视频理解 backbone 封装（EmoPrefer.utils）。

基于 mplug_owl_video 的 MplugOwlForConditionalGeneration：视频与带 <|video|> 占位的 prompt
经 MplugOwlProcessor(text, videos, num_frames=4) 编码后送入 model.generate，解码得到回复。
与其它 backbone 统一使用 func_calling_sample(audio_path, video_path, prompt, input_type) 接口。
依赖：mplug_owl_video、transformers；模型路径在 __init__ 内写死。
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

from transformers import AutoTokenizer
from mplug_owl_video.modeling_mplug_owl import MplugOwlForConditionalGeneration
from mplug_owl_video.processing_mplug_owl import MplugOwlImageProcessor, MplugOwlProcessor


class MPLUGOWL:
    """mPLUG-Owl 视频+文本条件生成模型封装，支持单样本推理。"""

    def __init__(self, ):
        """加载固定 ckpt（mplug-owl-llama-7b-video），bfloat16，组装 processor 后 model 移至 cuda。"""
        print ('initial mplug-owl model')

        pretrained_ckpt = 'mPLUG-Owl/mplug-owl-llama-7b-video'
        model = MplugOwlForConditionalGeneration.from_pretrained(
            pretrained_ckpt,
            torch_dtype=torch.bfloat16,
        )
        image_processor = MplugOwlImageProcessor.from_pretrained(pretrained_ckpt)
        tokenizer = AutoTokenizer.from_pretrained(pretrained_ckpt)
        processor = MplugOwlProcessor(image_processor, tokenizer)
        model = model.cuda()

        self.model = model
        self.processor = processor
        self.tokenizer = tokenizer

    def func_calling_sample(self, audio_path, video_path, prompt, input_type):
        """
        单样本推理：将 video_path 与 prompt 组成对话模板（含 <|video|> 占位），processor 编码后生成并解码。

        audio_path、input_type 未使用，仅为接口统一保留。视频由 processor 内部抽帧（num_frames=4）。
        生成失败（如视频字幕过长导致异常）时返回空字符串。
        """
        video_list = [video_path]
        prompts = [
        f'''The following is a conversation between a curious human and AI assistant. The assistant gives helpful, detailed, and polite answers to the user's questions.
        Human: <|video|>
        Human: {prompt}
        AI: ''']
        generate_kwargs = {
            'do_sample': True,
            'top_k': 5,
            'max_length': 1024
        }
        inputs = self.processor(text=prompts, videos=video_list, num_frames=4, return_tensors='pt')
        inputs = {k: v.bfloat16() if v.dtype == torch.float else v for k, v in inputs.items()}
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        try:
            with torch.no_grad():
                res = self.model.generate(**inputs, **generate_kwargs)
            response = self.tokenizer.decode(res.tolist()[0], skip_special_tokens=True)
            response = response.replace('\n', ' ').replace('\t', ' ').strip()
        except Exception:
            # 少数样本会因视频字幕过长等导致生成报错，统一返回空串
            response = ""
        print (response)

        return response
