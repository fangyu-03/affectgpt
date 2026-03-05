"""
PLLaVA 视频理解 backbone 封装（EmoPrefer.utils）。

基于 pllava 的 load_pllava 与 ChatPllava：视频经 upload_video 进入对话状态与 img_list，
再通过 ask 填入用户 prompt、answer 生成回复。可选 LoRA、多 GPU；对话模板为 plain。
与其它 backbone 统一使用 func_calling_sample(audio_path, video_path, prompt, input_type) 接口。
依赖：pllava；模型路径由调用方传入 __init__(model_path)。
"""

import sys
sys.path.append('../')

from argparse import ArgumentParser
import copy

from pllava.utils.easydict import EasyDict
from pllava.tasks.eval.model_utils import load_pllava
from pllava.tasks.eval.eval_utils import (
    ChatPllava,
    conv_plain_v1,
    Conversation,
    conv_templates
)
from pllava.tasks.eval.demo import pllava_theme

# 系统提示：视频理解助手角色与指令
SYSTEM="""You are a powerful Video Magic ChatBot, a large vision-language assistant. 
You are able to understand the video content that the user provides and assist the user in a video-language related task.
The user might provide you with the video and maybe some extra noisy information to help you out or ask you a question. Make use of the information in a proper way to be competent for the job.
### INSTRUCTIONS:
1. Follow the user's instruction.
2. Be critical yet believe in yourself.
"""

INIT_CONVERSATION: Conversation = conv_plain_v1.copy()
INIT_CONVERSATION = conv_templates['plain']


class PLLAVA:
    """PLLaVA 视频+文本对话模型封装，通过 ChatPllava 的 upload_video / ask / answer 完成单样本推理。"""

    def __init__(self, model_path):
        """从 model_path 加载 PLLaVA（load_pllava），num_frames=16，可选 LoRA；封装为 ChatPllava 并移至 cuda。"""
        print ('initial pllava model')

        self.num_frames = 16
        self.lora_alpha = 4
        self.use_lora = True
        self.use_multi_gpus = False

        model, processor = load_pllava(
            model_path,
            self.num_frames, 
            use_lora=self.use_lora, 
            weight_dir=model_path, 
            lora_alpha=self.lora_alpha, 
            use_multi_gpus=self.use_multi_gpus)
        if not self.use_multi_gpus:
            model = model.to('cuda')
        chat = ChatPllava(model, processor)

        self.chat = chat

    def upload_img(self, gr_video, chat_state=None, img_list=None):
        """将视频上传到对话：用 INIT_CONVERSATION 初始化或沿用已有 chat_state，调用 chat.upload_video 更新 img_list 与 chat_state。"""
        chat_state = INIT_CONVERSATION.copy() if chat_state is None else chat_state
        img_list = [] if img_list is None else img_list

        msg, img_list, chat_state = self.chat.upload_video(gr_video, chat_state, img_list, None)
        return (
            chat_state,
            img_list,
        )

    def gradio_ask(self, user_message, chat_state, system):
        """将用户问题与 system 提示填入对话状态（chat.ask）。"""
        chat_state = self.chat.ask(user_message, chat_state, system)
        return chat_state

    def gradio_answer(self, chat_state, img_list, num_beams, temperature):
        """根据当前 chat_state 与 img_list 生成回复（max_new_tokens=200），去掉首尾 <s> 后返回。"""
        llm_message, llm_message_token, chat_state = self.chat.answer(conv=chat_state, img_list=img_list, max_new_tokens=200, num_beams=num_beams, temperature=temperature)
        llm_message = llm_message.replace("<s>", "").strip()
        print(llm_message)
        return llm_message

    def func_calling_sample(self, audio_path, video_path, prompt, input_type):
        """
        单样本推理：上传视频 -> 填入 prompt 与 system -> 生成回复。

        audio_path、input_type 未使用，仅为接口统一保留。使用 num_beams=1、temperature=1.0。
        """
        num_beams = 1
        temperature = 1.0
        system_string = SYSTEM

        chat_state = None
        img_list = None

        chat_state, img_list = self.upload_img(video_path, chat_state)
        chat_state = self.gradio_ask(prompt, chat_state, system_string)
        response = self.gradio_answer(chat_state, img_list, num_beams, temperature)

        print(response)
        return response

