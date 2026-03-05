"""
MER2025 开放词汇多模态情感数据集（my_affectgpt.datasets.datasets）。

基于 config 路径加载字幕（name2subtitle），不在此处构建 annotation（由子类或外部按需构建）。
测试集样本名来自 DATA_DIR / track_all_candidates.csv，共 20000 条。人脸特征路径为 face_root / {name} / {name}.npy。
"""

import os
import tqdm
import copy
import json
import random
import pathlib
import numpy as np
import pandas as pd
from PIL import Image
from typing import Dict, Optional, Sequence

import decord
from decord import VideoReader

import torch

import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM, LlamaTokenizer

from my_affectgpt.processors import transforms_video, AlproVideoTrainProcessor
from my_affectgpt.conversation.conversation_video import Conversation, SeparatorStyle
from my_affectgpt.datasets.datasets.base_dataset import BaseDataset
from my_affectgpt.processors.video_processor import ToTHWC, ToUint8, load_video, load_face
from my_affectgpt.models.ImageBind.data import load_audio, transform_audio
from toolkit.utils.functions import string_to_list
import config

from toolkit.utils.read_files import *


class MER2025OV_Dataset(BaseDataset):
    """MER2025 开放词汇数据集：仅初始化 name2subtitle 与路径；测试集名列表从 track_all_candidates.csv 读取（20000 条）。"""

    def __init__(self, vis_processor=None, txt_processor=None, img_processor=None,
                 dataset_cfg=None, model_cfg=None):

        self.dataset = "MER2025OV"
        if dataset_cfg is not None:
            self.label_type = dataset_cfg.label_type
            self.face_or_frame = dataset_cfg.face_or_frame
            print(f"Read data type: ######{self.label_type}######")
            print(f"Read data type: ######{self.face_or_frame}######")
            self.needed_data = self.get_needed_data(self.face_or_frame)
            print(self.needed_data)

        name2subtitle = {}
        subtitle_csv = config.PATH_TO_TRANSCRIPTIONS[self.dataset]
        df = pd.read_csv(subtitle_csv)
        for _, row in df.iterrows():
            name = row["name"]
            subtitle = row["english"]
            if pd.isna(subtitle):
                subtitle = ""
            name2subtitle[name] = subtitle
        self.name2subtitle = name2subtitle

        vis_root = config.PATH_TO_RAW_VIDEO[self.dataset]
        wav_root = config.PATH_TO_RAW_AUDIO[self.dataset]
        face_root = config.PATH_TO_RAW_FACE[self.dataset]

        super().__init__(vis_processor=vis_processor,
                         txt_processor=txt_processor,
                         img_processor=img_processor,
                         vis_root=vis_root,
                         face_root=face_root,
                         wav_root=wav_root,
                         model_cfg=model_cfg,
                         dataset_cfg=dataset_cfg)

    def _get_video_path(self, sample):
        """返回样本视频路径：vis_root / {name}.mp4。"""
        return os.path.join(self.vis_root, sample["name"] + ".mp4")

    def _get_audio_path(self, sample):
        """返回样本对应音频路径：wav_root / {name}.wav。"""
        return os.path.join(self.wav_root, sample["name"] + ".wav")

    def _get_face_path(self, sample):
        """返回样本对应人脸特征路径：face_root / {name} / {name}.npy。"""
        return os.path.join(self.face_root, sample["name"], sample["name"] + ".npy")

    def read_test_names(self):
        """从 DATA_DIR / track_all_candidates.csv 读取 name 列，返回测试集样本名列表（长度 20000）。"""
        label_csv = os.path.join(config.DATA_DIR[self.dataset], "track_all_candidates.csv")
        test_names = func_read_key_from_csv(label_csv, "name")
        assert len(test_names) == 20000
        return test_names
