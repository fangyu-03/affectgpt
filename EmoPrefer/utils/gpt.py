"""
GPT / OpenAI 多模态推理封装（EmoPrefer.utils）。

通过 OpenAI API 支持：
- 视频：按帧采样为 JPEG 后以 base64 图片序列传入（responses.create，input_image）
- 音频：WAV 读入为 base64 后传入（chat.completions.create，modalities text+audio）

与其它 backbone 统一使用 func_calling_sample(audio_path, video_path, prompt, input_type) 接口。
依赖：opencv-python、openai；使用前需配置 OpenAI API Key（见 __init__ 内注释）。
"""

import os
import cv2  # We're using OpenCV to read video, to install !pip install opencv-python
import time
import base64
import requests
from openai import OpenAI


class GPT:
    """OpenAI 多模态客户端封装，支持视频（抽帧）与音频的单样本推理。"""

    def __init__(self, model_name):
        """仅保存 `model_name`。若需实际调用 API，请取消注释下方 client 初始化并配置 OPENAI_API_KEY。"""
        print (f'initialize GPT {model_name}')
        ###########################################
        # self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "<your OpenAI API key if not set as env var>"))
        ###########################################
        self.model_name = model_name

    def extract_base64_frames(self, video_path, max_frames=3):
        """
        从视频中均匀采样若干帧，编码为 JPEG 的 base64 字符串列表。

        - 若视频时长（秒）<= max_frames：每秒取一帧。
        - 若时长 > max_frames：在整段视频上均匀取 max_frames 帧。
        返回 list[str]，每个元素为 data:image/jpeg;base64,... 中逗号后的 base64 部分。
        """
        video = cv2.VideoCapture(video_path)
        fps = video.get(cv2.CAP_PROP_FPS)
        total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps

        # 确定要抽取的帧索引
        if duration <= max_frames:
            # 小于等于max_frames秒的视频：每秒一帧
            frame_indices = [int(i * fps) for i in range(int(duration))]
        else:
            # 大于max_frames秒的视频：均匀采样max_frames帧
            frame_indices = [int(i * total_frames / max_frames) for i in range(max_frames)]

        base64Frames = []
        current_frame = 0
        next_index = 0

        while video.isOpened() and next_index < len(frame_indices):
            success, frame = video.read()
            if not success:
                break

            if current_frame == frame_indices[next_index]:
                _, buffer = cv2.imencode(".jpg", frame)
                base64Frames.append(base64.b64encode(buffer).decode("utf-8"))
                next_index += 1

            current_frame += 1

        video.release()
        print(f"==> {len(base64Frames)} frames extracted from {video_path} (duration={duration}, fps={fps}, total_frames={total_frames}).")
        return base64Frames
    
    def extract_base64_audio(self, audio_path):
        """将音频文件（WAV）整段读入并转为 base64 字符串，供 API input_audio 使用。"""
        with open(audio_path, "rb") as audio_file:
            wav_data = audio_file.read()
        encoded_string = base64.b64encode(wav_data).decode('utf-8')
        return encoded_string


    def func_calling_sample(self, audio_path, video_path, prompt, input_type, max_frames=3):
        """
        单样本推理，按 input_type 分支：视频走多图 input_image，音频走 chat completions + modalities。

        - video：抽帧得到 base64 列表，用 client.responses.create + input_image 与 prompt 一起请求，返回 output_text。
        - audio：用 extract_base64_audio 读 WAV，client.chat.completions.create(modalities=["text","audio"])，返回 message。
        """
        if input_type == 'video':
            base64Frames = self.extract_base64_frames(video_path, max_frames=max_frames)
            
            response = self.client.responses.create(
                # model="gpt-4.1-mini",
                model=self.model_name,
                input=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "input_text",
                                "text": prompt
                            },
                            *[
                                {
                                    "type": "input_image",
                                    "image_url": f"data:image/jpeg;base64,{frame}"
                                }
                                for frame in base64Frames
                            ]
                        ]
                    }
                ],
            )
            print(response.output_text)
            return response.output_text

        elif input_type == 'audio':
            encoded_string = self.extract_base64_audio(audio_path)
    
            completion = self.client.chat.completions.create(
                # model="gpt-4o-audio-preview",
                model = self.model_name,
                modalities=["text", "audio"],
                audio={"voice": "alloy", "format": "wav"},
                messages=[
                    {
                        "role": "user",
                        "content": [
                            { 
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "input_audio",
                                "input_audio": {
                                    "data": encoded_string,
                                    "format": "wav"
                                }
                            }
                        ]
                    },
                ]
            )

        print(completion.choices[0].message)
        return completion.choices[0].message
