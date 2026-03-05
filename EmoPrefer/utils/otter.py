"""
Otter 视频理解 backbone 封装（EmoPrefer.utils）。

基于 Otter-Video-LLaMA7B（MIMIC-IT DC 训练）：视频经 OpenCV 均匀抽帧为 PIL 图像列表，
与带 <image> 占位的 prompt（格式 <image>User: ... GPT:<answer>）经 CLIP 预处理后送入 model.generate，
回复从 <answer> 到 <|endofchunk|> 之间解析得到。
与其它 backbone 统一使用 func_calling_sample(audio_path, video_path, prompt, input_type) 接口。
依赖：Otter、transformers、opencv-python；模型路径在 __init__ 内写死。
"""

import os
import cv2
import sys
import glob
import numpy as np

import mimetypes
import requests
import torch
import argparse
import transformers
from PIL import Image
from typing import Union

import sys
sys.path.append('../')

from Otter.otter.modeling_otter import OtterForConditionalGeneration

from utils.common import *

# Disable warnings
requests.packages.urllib3.disable_warnings()


class OTTER:
    """Otter 视频+文本条件生成模型封装，支持均匀抽帧与单样本推理。"""

    def __init__(self, ):
        """加载 OTTER-Video-LLaMA7B-DenseCaption，精度由 load_bit（fp32/fp16/bf16）决定，device_map='auto'，tokenizer padding_side='left'。"""
        print ('initial otter model')

        load_bit = "fp32"
        if load_bit == "fp16":
            precision = {"torch_dtype": torch.float16}
        elif load_bit == "bf16":
            precision = {"torch_dtype": torch.bfloat16}
        elif load_bit == "fp32":
            precision = {"torch_dtype": torch.float32}

        # 该版本在 MIMIC-IT DC 数据集上训练
        model = OtterForConditionalGeneration.from_pretrained('Otter-main/OTTER-Video-LLaMA7B-DenseCaption', device_map="auto", **precision)
        tensor_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[load_bit]
        model.text_tokenizer.padding_side = "left"
        tokenizer = model.text_tokenizer
        image_processor = transformers.CLIPImageProcessor()
        model.eval()

        self.tensor_dtype = tensor_dtype
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.model = model

    def get_content_type(self, file_path):
        """根据文件路径推测 MIME 类型（mimetypes.guess_type）。"""
        content_type, _ = mimetypes.guess_type(file_path)
        return content_type

    def extract_frames(self, video_path, num_frames=16):
        """
        从视频中均匀抽取 num_frames 帧，返回 RGB PIL Image 列表。

        帧索引为 0, frame_step, 2*frame_step, ...，其中 frame_step = total_frames // num_frames。
        """
        video = cv2.VideoCapture(video_path)
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        frame_step = total_frames // num_frames
        frames = []

        for i in range(num_frames):
            video.set(cv2.CAP_PROP_POS_FRAMES, i * frame_step)
            ret, frame = video.read()
            if ret:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame = Image.fromarray(frame).convert("RGB")
                frames.append(frame)

        video.release()
        return frames

    def get_image(self, url: str) -> Union[Image.Image, list]:
        """传入实际为视频路径，调用 extract_frames 默认抽 16 帧，返回 PIL 图像列表。"""
        video_path = url
        frames = self.extract_frames(video_path)
        return frames

    def get_formatted_prompt(self, prompt: str) -> str:
        """拼成 Otter 对话格式：<image>User: {prompt} GPT:<answer>。"""
        return f"<image>User: {prompt} GPT:<answer>"

    def get_response(self, input_data, prompt: str, model=None, image_processor=None, tensor_dtype=None) -> str:
        """
        将输入（单张 PIL 图或视频帧列表）与 prompt 编码后生成，并从输出中解析 <answer> 到 <|endofchunk|> 的文本。

        单图与多帧的 vision_x 维度处理不同；生成时使用 bad_words_ids 避免重复模板词。
        """
        if isinstance(input_data, Image.Image):
            vision_x = image_processor.preprocess([input_data], return_tensors="pt")["pixel_values"].unsqueeze(1).unsqueeze(0)
        elif isinstance(input_data, list):
            # 视频多帧：preprocess 后 unsqueeze 成 (1, 1, n_frames, C, H, W) 等
            vision_x = image_processor.preprocess(input_data, return_tensors="pt")["pixel_values"].unsqueeze(0).unsqueeze(0)
        else:
            raise ValueError("Invalid input data. Expected PIL Image or list of video frames.")

        lang_x = model.text_tokenizer(
            [
                self.get_formatted_prompt(prompt),
            ],
            return_tensors="pt",
        )

        # 禁止生成中再次输出这些模板词，避免重复
        bad_words_id = model.text_tokenizer(["User:", "GPT1:", "GFT:", "GPT:"], add_special_tokens=False).input_ids
        generated_text = model.generate(
            vision_x=vision_x.to(model.device, dtype=tensor_dtype),
            lang_x=lang_x["input_ids"].to(model.device),
            attention_mask=lang_x["attention_mask"].to(model.device),
            max_new_tokens=512,
            num_beams=3,
            no_repeat_ngram_size=3,
            bad_words_ids=bad_words_id,
        )
        # 只取 <answer> 之后、<|endofchunk|> 之前的内容，并去掉首尾空白与引号
        parsed_output = (
            model.text_tokenizer.decode(generated_text[0])
            .split("<answer>")[-1]
            .lstrip()
            .rstrip()
            .split("<|endofchunk|>")[0]
            .lstrip()
            .rstrip()
            .lstrip('"')
            .rstrip('"')
        )
        return parsed_output

    def func_calling_sample(self, audio_path, video_path, prompt, input_type):
        """
        单样本推理：对 video_path 抽 16 帧，与 prompt 送入 get_response 生成并解析回复。

        audio_path、input_type 未使用，仅为接口统一保留。
        """
        frames_list = self.get_image(video_path)
        response = self.get_response(frames_list, prompt, self.model, self.image_processor, self.tensor_dtype)
        response = response.replace('\n', ' ').replace('\t', ' ').strip()
        print (response)

        return response
