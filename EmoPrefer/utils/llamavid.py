"""
LLaMA-VID 视频/图像理解 backbone 封装（EmoPrefer.utils）。

基于 LLaMA-VID 与 LLaVA 工具链：加载预训练视觉语言模型，支持视频（decord 抽帧）或单图输入，
与 prompt 拼接后经 image_processor 得到 pixel_values，再调用 model.generate 得到文本回复。
与其它 backbone 统一使用 func_calling_sample(audio_path, video_path, inp, input_type) 接口。
依赖：llamavid、llava、decord、transformers；模型路径在 __init__ 内写死。
"""

import sys
sys.path.append('../')

from llamavid.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llamavid.conversation import conv_templates, SeparatorStyle
from llamavid.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria

from PIL import Image
from decord import VideoReader, cpu
import torch

import os
import numpy as np
import requests
from PIL import Image
from io import BytesIO
from transformers import TextStreamer

from utils.common import *


class LLAMAVID:
    """LLaMA-VID 视觉语言模型封装，支持视频或图像 + 文本的单轮推理。"""

    def __init__(self, ):
        """加载固定路径的 LLaMA-VID 预训练模型（7B-full-224-video-fps-1），不量化；保存 tokenizer/model/image_processor/context_len。"""
        print ('initial llamavid model')

        disable_torch_init()
        model_path = 'LLaMA-VID-main/model_zoo/llama-vid-7b-full-224-video-fps-1'
        model_base = None
        load_8bit = False
        load_4bit = False
        model_name = get_model_name_from_path(model_path) # model_name='llama-vid-7b-full-224-video-fps-1'
        tokenizer, model, image_processor, context_len = load_pretrained_model(model_path, model_base, model_name, load_8bit, load_4bit)

        self.model_name = model_name
        self.tokenizer = tokenizer
        self.model = model
        self.image_processor = image_processor
        self.context_len = context_len
        self.conv_mode = None

    def load_image(self, image_file):
        """支持 URL 或本地路径，返回 RGB PIL Image。"""
        if image_file.startswith('http') or image_file.startswith('https'):
            response = requests.get(image_file)
            image = Image.open(BytesIO(response.content)).convert('RGB')
        else:
            image = Image.open(image_file).convert('RGB')
        return image

    def load_video(self, video_path, fps=1):
        """
        用 decord 读视频并按间隔抽帧，默认约每秒 1 帧。

        fps 控制采样间隔：实际步长 = round(视频原fps / fps)，在 [0, len(vr), step] 取帧。
        返回 numpy 数组，形状 (n_frames, H, W, C)。
        """
        vr = VideoReader(video_path, ctx=cpu(0))
        fps = round(vr.get_avg_fps()/fps)
        frame_idx = [i for i in range(0, len(vr), fps)]
        spare_frames = vr.get_batch(frame_idx).asnumpy()
        return spare_frames

    def func_calling_sample(self, audio_path, video_path, inp, input_type):
        """
        单样本推理：根据 model_name 推断对话模板，将视频/图像转为 tensor，拼接 <image> 占位与 inp 后生成回复。

        - 若 video_path 为视频格式（.mp4/.avi/.mkv）则 load_video 抽帧并 preprocess；否则按单图 load_image。
        - audio_path / input_type 在本实现中未使用，仅为接口统一保留。
        - 返回解码后的纯文本（已 strip、去换行与 </s>）。
        """
        # 根据 model_name 推断对话模板类型
        if 'llama-2' in self.model_name.lower():
            conv_mode = "llava_llama_2"
        elif "v1" in self.model_name.lower() or "vid" in self.model_name.lower():
            conv_mode = "llava_v1"
        elif "mpt" in self.model_name.lower():
            conv_mode = "mpt"
        else:
            conv_mode = "llava_v0"

        if self.conv_mode is not None and conv_mode != self.conv_mode:
            # 注：此处若未定义 args 会报 NameError，通常 conv_mode 由上方推断即可
            print('[WARNING] the auto inferred conversation mode is {}, while `--conv-mode` is {}, using {}'.format(conv_mode, args.conv_mode, args.conv_mode))
        else:
            self.conv_mode = conv_mode

        conv = conv_templates[self.conv_mode].copy()
        if "mpt" in self.model_name.lower():
            roles = ('user', 'assistant')
        else:
            roles = conv.roles

        if video_path is not None:
            if '.mp4' in video_path or '.avi' in video_path or '.mkv' in video_path:
                image = self.load_video(video_path)
                # 多帧时 shape [nframe, 3, 224, 224]，传入 generate 时需包成 list
                image_tensor = self.image_processor.preprocess(image, return_tensors='pt')['pixel_values'].half().cuda() # [nframe, 3, 224, 224]
                image_tensor = [image_tensor]
            else:
                image = self.load_image(video_path)
                image_tensor = self.image_processor.preprocess(image, return_tensors='pt')['pixel_values'].half().cuda()
        else:
            image_tensor = None

        self.model.update_prompt([[inp]])

        if video_path is not None:
            # first message
            if self.model.config.mm_use_im_start_end:
                inp = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + inp
            else:
                inp = DEFAULT_IMAGE_TOKEN + '\n' + inp
            conv.append_message(conv.roles[0], inp)
            image = None
        else:
            # later messages
            conv.append_message(conv.roles[0], inp)
        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()
        # prompt 示例：USER: <image>\nPlease describe the video in detail. ASSISTANT:

        input_ids = tokenizer_image_token(prompt, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
        # input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0) 
        stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
        keywords = [stop_str]
        stopping_criteria = KeywordsStoppingCriteria(keywords, self.tokenizer, input_ids)
        streamer = TextStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)

        with torch.inference_mode():
            output_ids = self.model.generate(input_ids,
                images=image_tensor,
                do_sample=True,
                temperature=0.5,
                top_p=0.7,
                max_new_tokens=512,
                streamer=streamer,
                use_cache=True,
                stopping_criteria=[stopping_criteria])

        outputs = self.tokenizer.decode(output_ids[0, input_ids.shape[1]:]).strip()
        conv.messages[-1][-1] = outputs
        conv.messages[-2][-1] = conv.messages[-2][-1].replace(DEFAULT_IMAGE_TOKEN+'\n','')
        outputs = outputs.replace('\n', ' ').replace('\t', ' ').strip()
        # 去掉结尾 </s>
        if outputs.endswith('</s>'): outputs = outputs[:-len('</s>')]

        print (outputs)

        return outputs
