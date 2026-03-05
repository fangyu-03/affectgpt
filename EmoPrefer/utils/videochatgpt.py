"""
Video-ChatGPT 视频理解 backbone 封装（EmoPrefer.utils）。

基于 video_chatgpt 的 LLaVA-7B-Lightening + CLIP-ViT + 投影层：initialize_model 加载模型与 video_token_len，
用 DEFAULT_VID_* 拼成 replace_token 替换 prompt 中的 <video>，Chat 负责 upload_video 与 answer。视频经 upload_image（实际调 upload_video）
进入 state 与 img_list，add_text 截断并拼接 <video> 后由 chat.answer 生成。与其它 backbone 统一使用
func_calling_sample(audio_path, video_path, prompt, input_type)；本实现使用 video_path 与 prompt，audio_path、input_type 未使用。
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

from video_chatgpt.video_conversation import (default_conversation)
from video_chatgpt.utils import (build_logger, violates_moderation, moderation_msg)
from video_chatgpt.utils import disable_torch_init
from video_chatgpt.demo.chat import Chat
from video_chatgpt.eval.model_utils import initialize_model
from video_chatgpt.constants import *


class VideoChatGPT:
    """Video-ChatGPT 视频+文本对话模型封装，通过 Chat 的 upload_video / add_text / answer 完成单样本推理。"""

    def __init__(self, ):
        """按固定路径加载 LLaVA、CLIP、投影权重，构建 replace_token（替换 <video>）与 Chat。"""
        print ('initial videochatgpt model')
        self.conv_mode = 'video-chatgpt_v1'
        self.model_name = 'tools/transformers/LLaVA-7B-Lightening-v1-1'
        self.mm_vision_tower = 'tools/transformers/clip-vit-large-patch14'
        self.projection_path = 'Video-ChatGPT-main/models/video_chatgpt-7B.bin'

        self.temperature = 0.2
        self.max_output_tokens = 512

        model, vision_tower, tokenizer, image_processor, video_token_len = initialize_model(model_name=self.model_name,
                                                                                            mm_vision_tower=self.mm_vision_tower,
                                                                                            projection_path=self.projection_path)
        replace_token = DEFAULT_VIDEO_PATCH_TOKEN * video_token_len
        replace_token = DEFAULT_VID_START_TOKEN + replace_token + DEFAULT_VID_END_TOKEN

        self.chat = Chat(self.model_name, self.conv_mode, tokenizer, image_processor, vision_tower, model, replace_token)
        print('Initialization Finished')

    def add_text(self, state, text, image, first_run):
        """
        将用户文本与（首轮时）视频拼入 state：文本截断 1536（首轮 1200），首轮若无 <video> 则追加换行与 <video>，首轮时 text 变为 (text, image)。
        """
        text = text[:1536]
        if first_run:
            text = text[:1200]
            if '<video>' not in text:
                text = text + '\n<video>'
            text = (text, image)
            state = default_conversation.copy()
        state.append_message(state.roles[0], text)
        state.append_message(state.roles[1], None)
        state.skip_next = False
        return state

    def upload_image(self, image, state):
        """
        实际传入为视频路径：用 default_conversation.copy() 初始化 state，chat.upload_video 将视频写入 img_list，返回 first_run=True。
        """
        state = default_conversation.copy()
        img_list = []
        first_run = True
        self.chat.upload_video(image, img_list)
        return state, img_list, first_run

    def func_calling_sample(self, audio_path, video_path, prompt, input_type):
        """
        单样本推理：upload_image(video_path) -> add_text(prompt) -> chat.answer。

        audio_path、input_type 未使用。使用 self.temperature、self.max_output_tokens。
        """
        state = []
        img_list = []

        print (prompt)
        state, img_list, first_run = self.upload_image(video_path, state)
        state = self.add_text(state, prompt, video_path, first_run)
        response = self.chat.answer(state, img_list, self.temperature, self.max_output_tokens, first_run)
        response = response.replace('\n', ' ').replace('\t', ' ').strip()
        print (response)
        return response
