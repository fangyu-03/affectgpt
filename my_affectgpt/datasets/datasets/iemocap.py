"""
IEMOCAP 四分类情感数据集（my_affectgpt.datasets.datasets）。

按 Session 划分：前 4 个 Session 为训练集、第 5 个 Session 为测试集。标签为四类 onehot：happy/sad/neutral/anger；
label_type_candidates 为 ['onehot_w_candidates', 'onehot_wo_candidates']。路径与字幕来自 config。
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

from toolkit.utils.functions import func_discrte_label_distribution


emos = ["happy", "sad", "neutral", "anger"]
emo2idx, idx2emo = {}, {}
for ii, emo in enumerate(emos):
    emo2idx[emo] = ii
    idx2emo[ii] = emo


class IEMOCAPFour_Dataset(BaseDataset):
    """IEMOCAP 四分类数据集：whole_corpus 按 Session 0～3 训练、Session 4 测试；每条样本含 name、subtitle、onehot。"""

    def __init__(self, vis_processor=None, txt_processor=None, img_processor=None,
                 dataset_cfg=None, model_cfg=None):

        self.dataset = "IEMOCAPFour"
        if dataset_cfg is not None:
            self.label_type = dataset_cfg.label_type
            self.face_or_frame = dataset_cfg.face_or_frame
            print(f"Read data type: ######{self.label_type}######")
            print(f"Read data type: ######{self.face_or_frame}######")
            self.needed_data = self.get_needed_data(self.face_or_frame)
            print(self.needed_data)

        label_path = config.PATH_TO_LABEL[self.dataset]
        corpus = np.load(label_path, allow_pickle=True)["whole_corpus"].tolist()
        self.names = [name for name in corpus]
        self.emos = [idx2emo[corpus[name]["emo"]] for name in corpus]

        train_idxs, test_idxs = self.split_indexes_using_session()
        train_names = [self.names[idx] for idx in train_idxs]
        train_emos = [self.emos[idx] for idx in train_idxs]
        self.test_names = [self.names[idx] for idx in test_idxs]
        self.test_emos = [self.emos[idx] for idx in test_idxs]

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

    def split_indexes_using_session(self):
        """按 IEMOCAP Session（vid[4]）划分：Session 4 为测试集，其余为训练集；返回 (train_idxs, test_idxs)。"""
        self.num_folder = 5
        session_to_idx = {}
        for idx, vid in enumerate(self.names):
            session = int(vid[4]) - 1
            if session not in session_to_idx:
                session_to_idx[session] = []
            session_to_idx[session].append(idx)
        assert len(session_to_idx) == self.num_folder, "Must split into five folder"

        ii = 4
        test_idxs = session_to_idx[ii]
        train_idxs = []
        for jj in range(self.num_folder):
            if jj != ii:
                train_idxs.extend(session_to_idx[jj])

        return train_idxs, test_idxs

    def _get_video_path(self, sample):
        """返回样本对应视频路径：vis_root / {name}.avi。"""
        return os.path.join(self.vis_root, sample["name"] + ".avi")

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
        """返回测试集样本名列表（长度 1241）。"""
        assert len(self.test_names) == 1241
        return self.test_names

    def get_test_name2gt(self):
        """返回测试集 name -> 情感标签 的映射，用于推理评估。"""
        return dict(zip(self.test_names, self.test_emos))

    def get_emo2idx_idx2emo(self):
        """返回全局情感名与下标的双向映射。"""
        return emo2idx, idx2emo
