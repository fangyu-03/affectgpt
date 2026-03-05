"""
OVMERD+ 开放词汇多模态情感数据集（my_affectgpt.datasets.datasets）。

从 PATH_TO_TRANSCRIPTIONS（字幕，列 sentence）、DATA_DIR / ovlabel.csv（开放集标签 openset）构建 name2subtitle 与 name2openset。
测试集样本名从字幕 CSV 的 name 列读取，共 532 条。人脸特征路径为 face_root / {name}.npy（无子目录）。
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


class OVMERDPlus_Dataset(BaseDataset):
    """OVMERD+ 数据集（532 条）：字幕取 sentence 列，开放集标签来自 ovlabel.csv；人脸为 face_root / {name}.npy。"""

    def __init__(self, vis_processor=None, txt_processor=None, img_processor=None,
                 dataset_cfg=None, model_cfg=None):

        self.dataset = "OVMERDPlus"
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
            subtitle = row["sentence"]
            if pd.isna(subtitle):
                subtitle = ""
            name2subtitle[name] = subtitle
        self.name2subtitle = name2subtitle

        ov_path = os.path.join(config.DATA_DIR[self.dataset], "ovlabel.csv")
        name2openset = {}
        df = pd.read_csv(ov_path)
        for _, row in df.iterrows():
            name = row["name"]
            openset = string_to_list(row["openset"])
            if len(openset) == 0:
                openset = ["neutral"]
            name2openset[name] = ", ".join(openset)
        self.name2openset = name2openset

        # 训练用 annotation：所有在 name2openset 中的样本（与字幕表对齐）
        self.annotation = [
            {"name": name, "subtitle": name2subtitle.get(name, ""), "ovlabel": name2openset[name]}
            for name in name2openset if name in name2subtitle
        ]
        self.label_type_candidates = ["description", "ovlabel"]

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
        """返回样本对应人脸特征路径：face_root / {name}.npy（当前数据无 name 子目录）。"""
        return os.path.join(self.face_root, sample["name"] + ".npy")

    def read_test_names(self):
        """从 PATH_TO_TRANSCRIPTIONS 对应 CSV 的 name 列读取测试集样本名列表（长度 532）。"""
        subtitle_csv = config.PATH_TO_TRANSCRIPTIONS[self.dataset]
        test_names = func_read_key_from_csv(subtitle_csv, "name")
        assert len(test_names) == 532
        return test_names

    def get_test_name2gt(self):
        """返回 name -> 开放集标签字符串（ovlabel）的映射，用于推理评估。"""
        return self.name2openset

    def func_get_qa_description(self, sample, question_only=False):
        """返回描述类 QA：推理情感状态并给出理由（OVMERDPlus 无 description，用 ovlabel 作为描述）。"""
        question = "Please infer the person's emotional state and provide your reasoning process."
        if question_only:
            return question
        # OVMERDPlus 没有 description 字段，用 ovlabel 作为描述
        ovlabel = sample.get('ovlabel', 'neutral')
        return {"question": question, "answer": f"The character's emotional state is {ovlabel}."}
    
    def func_get_qa_ovlabel(self, sample, question_only=False):
        """返回开放词汇情感标签 QA，与 MERCaptionPlus 一致，供推理时 get_user_message 使用。"""
        question = "Please recognize all possible emotional states of the character."
        if question_only:
            return question
        return {"question": question, "answer": f"The character's emotional state is {sample.get('ovlabel', 'neutral')}."}