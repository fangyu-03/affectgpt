"""
Qwen3 纯文本 LLM 推理封装（EmoPrefer.utils）。

基于 vLLM 的 LLM 与 HuggingFace AutoTokenizer：无视觉/音频输入，仅对文本 prompt 做批量生成。
使用 apply_chat_template(..., enable_thinking=True)，生成结果取 </think> 之后内容并经 func_postprocess_qwen 去前缀与换行。
与其它 backbone 的 func_calling_sample 接口不同，本模块主要提供 get_completion_qwen_bacth 批量接口。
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
from transformers import AutoTokenizer

from utils.common import *

from vllm import LLM, SamplingParams


class QWEN3:
    """Qwen3 纯文本大模型封装，基于 vLLM 做批量推理，支持 thinking 模式与统一后处理。"""

    def __init__(self, model_path):
        """从 model_path 加载 vLLM LLM 与 AutoTokenizer，并设置 SamplingParams（temperature/top_p/top_k/max_tokens）。"""
        print (f'initial qwen3 model: {model_path}')

        llm = LLM(model=model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        sampling_params = SamplingParams(temperature=0.6, top_p=0.95, top_k=20, max_tokens=32768)

        self.llm = llm
        self.tokenizer = tokenizer
        self.sampling_params = sampling_params

    def func_postprocess_qwen(self, response):
        """
        对模型输出做清洗：去掉首尾空白、若干固定前缀（输入/输出/翻译/Output 等）及中英文冒号，并去掉换行。
        """
        response = response.strip()
        if response.startswith("输入"):   response = response[len("输入"):]
        if response.startswith("输出"):   response = response[len("输出"):]
        if response.startswith("翻译"):   response = response[len("翻译"):]
        if response.startswith("让我们来翻译一下："): response = response[len("让我们来翻译一下："):]
        if response.startswith("output"): response = response[len("output"):]
        if response.startswith("Output"): response = response[len("Output"):]
        if response.startswith("input"): response = response[len("input"):]
        if response.startswith("Input"): response = response[len("Input"):]
        response = response.strip()
        if response.startswith(":"):  response = response[len(":"):]
        if response.startswith("："): response = response[len("："):]
        response = response.strip()
        response = response.replace('\n', '')
        response = response.strip()
        return response

    def get_completion_qwen_bacth(self, prompt_list):
        """
        批量生成：将 prompt_list 中每个 prompt 转为 [user, content]，apply_chat_template 后 vLLM 批量 generate。

        enable_thinking=True 表示启用 Qwen3 的 thinking 模式。输出取 </think> 之后内容并经 func_postprocess_qwen 清洗。
        返回与 prompt_list 等长的回复列表。（注：方法名为原始拼写 bacth。）
        """
        assert isinstance(prompt_list, list)

        message_batch = []
        for prompt in prompt_list:
            message_batch.append([{"role": "user", "content": prompt}])

        text_batch = self.tokenizer.apply_chat_template(
            message_batch,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )

        outputs = self.llm.generate(text_batch, self.sampling_params)

        batch_responses = []
        for output in outputs:
            prompt = output.prompt
            response = output.outputs[0].text
            # 取 </think> 之后的有效回复部分
            response = response.split('</think>')[-1]
            response = self.func_postprocess_qwen(response)
            batch_responses.append(response)
            print(f"Prompt: {prompt} \n Response: {response}")
        return batch_responses

