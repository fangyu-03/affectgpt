"""
Qwen2.5 纯文本 LLM 推理封装（EmoPrefer.utils）。

基于 vLLM 的 LLM 与 HuggingFace AutoTokenizer，仅对文本 prompt 做批量生成（无视觉/音频）。
支持通过 temperature 参数切换采样配置（None / case1 / case2 / case3）用于消融实验。
生成结果经 func_postprocess_qwen 去掉固定前缀与换行后返回。主要接口为 get_completion_qwen_bacth。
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


class QWEN25:
    """Qwen2.5 纯文本大模型封装，基于 vLLM 做批量推理，支持多组 temperature 消融配置。"""

    def __init__(self, model_path, temperature=None):
        """从 model_path 加载 vLLM LLM 与 AutoTokenizer。temperature 为 None 或 case1/case2/case3 时选用不同 SamplingParams（消融用）。"""
        print ('initial qwen25 model')

        llm = LLM(model=model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)

        # 消融实验：不同 temperature 对应不同采样参数
        if temperature is None:
            sampling_params = SamplingParams(temperature=0.7, top_p=0.8, repetition_penalty=1.05, max_tokens=512)
        elif temperature == 'case1':
            sampling_params = SamplingParams(temperature=0.7, top_p=0.8, repetition_penalty=1.05, max_tokens=512)
        elif temperature == 'case2':
            sampling_params = SamplingParams(temperature=1.0, top_p=0.8, repetition_penalty=1.05, max_tokens=512)
        elif temperature == 'case3':
            sampling_params = SamplingParams(temperature=1.3, top_p=0.8, repetition_penalty=1.05, max_tokens=512)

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

        输出经 func_postprocess_qwen 清洗后返回，与 prompt_list 等长。（注：方法名为原始拼写 bacth。）
        """
        assert isinstance(prompt_list, list)

        message_batch = []
        for prompt in prompt_list:
            message_batch.append([{"role": "user", "content": prompt}])

        text_batch = self.tokenizer.apply_chat_template(
            message_batch,
            tokenize=False,
            add_generation_prompt=True,
        )

        outputs = self.llm.generate(text_batch, self.sampling_params)

        batch_responses = []
        for output in outputs:
            prompt = output.prompt
            response = output.outputs[0].text
            response = self.func_postprocess_qwen(response)
            batch_responses.append(response)
            print(f"Prompt: {prompt} \n Response: {response}")
        return batch_responses

