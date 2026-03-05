"""
Gemini API 推理封装（EmoPrefer.utils）。

该文件将 Google Gemini 多模态 API 封装为统一接口类 `GEMINI`，用于：
- 以视频（bytes）+ 文本 prompt 调用 `generate_content`
- 与其它模型封装（如 Chat-UniVi、VideoLLaMA）保持一致的调用签名（func_calling_sample），便于在 EmoPrefer 中切换 backbone

注意：
- API Key 在代码中写死，仅适合本地/实验环境；生产环境建议从环境变量或配置读取。
- 官方对单次请求视频有大小限制（如 <20MB），此处仅添加注释，不改动逻辑。
"""

from utils.common import *
import base64
import os
import time
from google import genai
from google.genai import types


class GEMINI:
    """Gemini 多模态 API 客户端封装，支持视频+文本单样本推理。"""

    def __init__(self, model_name):
        """使用给定 `model_name` 初始化客户端；API Key 在代码内写死。"""
        print (f'initialize Gemini: {model_name}')
        client = genai.Client(api_key="AIzaSyDNAlEkXSCzSURQxocqL7_KSwfoXONOTIM")
        self.client = client
        self.model_name = model_name


    # sample-wise calling
    def func_calling_sample(self, audio_path, video_path, prompt, input_type):
        """
        单样本推理：上传视频与 prompt，返回模型生成文本。

        参数：
        - `audio_path`: 预留，当前未使用（与其它模型接口统一）
        - `video_path`: 视频文件路径（建议 <20MB，否则可能超 API 限制）
        - `prompt`: 用户问题/指令
        - `input_type`: 预留，当前未使用

        实现要点：
        - 调用前 sleep(4) 用于缓解 API 限流
        - 视频以 inline_data + video/mp4 传入，并指定 fps=1 的元数据
        - 返回 response.text（原始字符串）
        """
        time.sleep(4)

        # Only for videos of size <20Mb
        video_bytes = open(video_path, 'rb').read()

        response = self.client.models.generate_content( # 测试不同版本下的模型结果
            model = self.model_name,
            contents=types.Content(
                parts=[
                    types.Part(
                        inline_data=types.Blob(data=video_bytes, mime_type='video/mp4'),
                        video_metadata=types.VideoMetadata(fps=1)
                    ),
                    types.Part(text=prompt)
                ]
            )
        )
        print(response.text)

        return response.text

