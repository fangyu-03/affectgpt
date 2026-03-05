"""
VideoChat 视频理解 backbone 封装（EmoPrefer.utils）。

基于 VideoChat 的 VideoChat 模型（EVA-ViT + Q-Former + Vicuna）：从 config_7b.json 读配置并覆盖各模型路径，
视频经 Chat.upload_video（num_segments 分段）进入 chat_state 与 img_list，再通过 ask/answer 完成单样本推理。
与其它 backbone 统一使用 func_calling_sample(audio_path, video_path, text_input, input_type)；本实现使用 video_path 与 text_input，audio_path、input_type 未使用。
"""

import sys
sys.path.append('../')
from utils.common import *

import os
import glob
import argparse
import numpy as np
from VideoChat.conversation import Chat

import torch
from VideoChat.utils.config import Config
from VideoChat.utils.easydict import EasyDict
from VideoChat.models.videochat import VideoChat


class VIDEOCHAT:
    """VideoChat 视频+文本对话模型封装，通过 Chat 的 upload_video / ask / answer 完成单样本推理。"""

    def __init__(self, ):
        """从 config_7b.json 加载配置并覆盖 ViT、Q-Former、LLaMA、VideoChat 权重路径，构建 VideoChat 与 Chat 并移至 cfg.device。"""
        print ('initial videochat model')

        config_file = "VideoChat/configs/config_7b.json"
        cfg = Config.from_file(config_file)
        cfg.model.vit_model_path = 'AffectGPT-master/models/eva_vit_g.pth'
        cfg.model.q_former_model_path = 'AffectGPT-master/models/blip2_pretrained_flant5xxl.pth'
        cfg.model.llama_model_path = 'AffectGPT-master/models/vicuna-7b-v0'
        cfg.model.videochat_model_path = 'video_chat/pretrained_models/videochat_7b.pth'

        model = VideoChat(config=cfg.model)
        model.llama_model = model.llama_model.float()
        model = model.to(torch.device(cfg.device))
        model = model.eval()
        chat = Chat(model, device=cfg.device)

        self.chat = chat

    def upload_img(self, gr_video, chat_state, num_segments):
        """用 EasyDict 初始化或沿用 chat_state，调用 chat.upload_video 将视频按 num_segments 分段并更新 img_list。"""
        chat_state = EasyDict({
            "system": "",
            "roles": ("Human", "Assistant"),
            "messages": [],
            "sep": "###"
        })
        img_list = []
        _, img_list, chat_state = self.chat.upload_video(gr_video, chat_state, img_list, num_segments)
        return chat_state, img_list

    def gradio_ask(self, user_message, chat_state):
        """将用户问题填入对话状态（chat.ask）。"""
        chat_state = self.chat.ask(user_message, chat_state)
        return chat_state

    def gradio_answer(self, chat_state, img_list, num_beams, temperature):
        """根据 chat_state 与 img_list 生成回复（max_new_tokens=1000），去掉首部 <s> 后返回。"""
        llm_message, llm_message_token, chat_state = self.chat.answer(conv=chat_state, img_list=img_list, max_new_tokens=1000, num_beams=num_beams, temperature=temperature)
        llm_message = llm_message.replace("<s>", "")
        return llm_message

    def func_calling_sample(self, audio_path, video_path, text_input, input_type):
        """
        单样本推理：上传视频（num_segments=8）-> 填入 text_input -> 生成回复。

        audio_path、input_type 未使用。使用 num_beams=1、temperature=1.0。
        """
        num_beams = 1
        temperature = 1.0
        num_segments = 8
        up_video = video_path

        img_list = []
        chat_state = []
        chat_state, img_list = self.upload_img(up_video, chat_state, num_segments)
        chat_state = self.gradio_ask(text_input, chat_state)
        response = self.gradio_answer(chat_state, img_list, num_beams, temperature)
        response = response.replace('\n', ' ').replace('\t', ' ').strip()
        print (response)

        return response
