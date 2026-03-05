"""
MER2024 多模态情感数据集（my_affectgpt.datasets.datasets）。

基于 config 路径加载 train_corpus、test1_corpus 与字幕（中文列 chinese），构建 annotation（name、subtitle、onehot）。
情感类别由训练集统计得到，共 6 类；label_type_candidates 为 ['onehot_w_candidates', 'onehot_wo_candidates']。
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

import config
from toolkit.utils.functions import *


class MER2024_Dataset(BaseDataset):
    """MER2024 数据集：训练集来自 train_corpus，测试集来自 test1_corpus；字幕取 chinese 列；每条含 name、subtitle、onehot。"""

    def __init__(self, vis_processor=None, txt_processor=None, img_processor=None,
                 dataset_cfg=None, model_cfg=None):

        self.dataset = "MER2024"
        if dataset_cfg is not None:
            self.label_type = dataset_cfg.label_type
            self.face_or_frame = dataset_cfg.face_or_frame
            print(f"Read data type: ######{self.label_type}######")
            print(f"Read data type: ######{self.face_or_frame}######")
            self.needed_data = self.get_needed_data(self.face_or_frame)
            print(self.needed_data)

        label_path = config.PATH_TO_LABEL[self.dataset]
        corpus = np.load(label_path, allow_pickle=True)["train_corpus"].tolist()
        train_names = [name for name in corpus]
        train_emos = [corpus[name]["emo"] for name in corpus]
        self.train_names = train_names
        self.train_emos = train_emos

        name2subtitle = {}
        subtitle_csv = config.PATH_TO_TRANSCRIPTIONS[self.dataset]
        df = pd.read_csv(subtitle_csv)
        for _, row in df.iterrows():
            name = row["name"]
            subtitle = row["chinese"]
            if pd.isna(subtitle):
                subtitle = ""
            name2subtitle[name] = subtitle
        self.name2subtitle = name2subtitle

        self.annotation = []
        for ii, name in enumerate(train_names):
            emotion = train_emos[ii]
            subtitle = name2subtitle[name]
            self.annotation.append({"name": name, "subtitle": subtitle, "onehot": emotion})
        self.label_type_candidates = ["onehot_w_candidates", "onehot_wo_candidates"]

        vis_root = config.PATH_TO_RAW_VIDEO[self.dataset]
        wav_root = config.PATH_TO_RAW_AUDIO[self.dataset]
        face_root = config.PATH_TO_RAW_FACE[self.dataset]

        self.candidate_labels = ",".join(set(train_emos))

        super().__init__(vis_processor=vis_processor,
                         txt_processor=txt_processor,
                         img_processor=img_processor,
                         vis_root=vis_root,
                         face_root=face_root,
                         wav_root=wav_root,
                         model_cfg=model_cfg,
                         dataset_cfg=dataset_cfg)

    def _get_video_path(self, sample):
        """返回样本视频路径：优先 vis_root / {name}.mp4，不存在则 vis_root / {name}.avi。"""
        full_video_fp_1 = os.path.join(self.vis_root, sample["name"] + ".mp4")
        full_video_fp_2 = os.path.join(self.vis_root, sample["name"] + ".avi")
        if os.path.exists(full_video_fp_1):
            return full_video_fp_1
        elif os.path.exists(full_video_fp_2):
            return full_video_fp_2

    def _get_audio_path(self, sample):
        """返回样本对应音频路径：wav_root / {name}.wav。"""
        return os.path.join(self.wav_root, sample["name"] + ".wav")

    def _get_face_path(self, sample):
        """返回样本对应人脸特征路径：face_root / {name}.npy。"""
        return os.path.join(self.face_root, sample["name"] + ".npy")

    def _get_image_path(self, sample):
        """推理仅需图像时使用：从视频中随机取一帧转为 PIL.Image。"""
        full_video_fp = self._get_video_path(sample)
        vr = VideoReader(uri=full_video_fp, height=224, width=224)
        vlen = len(vr)
        index = random.randint(0, vlen - 1)
        frame = vr[index]
        return Image.fromarray(frame.numpy())

    def read_test_names(self):
        """从 config 读取 test1_corpus，返回测试集样本名列表（长度 1169）。"""
        label_path = config.PATH_TO_LABEL[self.dataset]
        test_corpus = np.load(label_path, allow_pickle=True)["test1_corpus"].tolist()
        test_names = [name for name in test_corpus]
        assert len(test_names) == 1169
        return test_names

    def get_test_name2gt(self):
        """返回测试集 name -> 情感标签（emo）的映射，用于推理评估。"""
        label_path = config.PATH_TO_LABEL[self.dataset]
        test_corpus = np.load(label_path, allow_pickle=True)["test1_corpus"].tolist()
        name2gt = {name: test_corpus[name]["emo"] for name in test_corpus}
        return name2gt

    def get_emo2idx_idx2emo(self):
        """根据 self.candidate_labels 解析为列表（共 6 类），返回情感名与下标的双向映射。"""
        candidate_labels = string_to_list(self.candidate_labels)
        assert len(candidate_labels) == 6
        emo2idx, idx2emo = {}, {}
        for ii, emo in enumerate(candidate_labels):
            emo2idx[emo] = ii
            idx2emo[ii] = emo
        return emo2idx, idx2emo