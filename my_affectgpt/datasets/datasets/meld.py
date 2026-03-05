"""
MELD 多模态情感数据集（my_affectgpt.datasets.datasets）。

基于 config 路径加载 train_corpus / test_corpus 与字幕，构建 annotation（name、subtitle、onehot）。
七类情感：anger, joy, sadness, neutral, disgust, fear, surprise；
label_type_candidates 为 ['onehot_w_candidates', 'onehot_wo_candidates']。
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

emos = ["anger", "joy", "sadness", "neutral", "disgust", "fear", "surprise"]
emo2idx, idx2emo = {}, {}
for ii, emo in enumerate(emos):
    emo2idx[emo] = ii
    idx2emo[ii] = emo


class MELD_Dataset(BaseDataset):
    """MELD 数据集：训练集来自 train_corpus，每条含 name、subtitle、onehot；路径与 QA 由 config 与 dataset_cfg 决定。"""

    def __init__(self, vis_processor=None, txt_processor=None, img_processor=None,
                 dataset_cfg=None, model_cfg=None):

        self.dataset = "MELD"
        if dataset_cfg is not None:
            self.label_type = dataset_cfg.label_type
            self.face_or_frame = dataset_cfg.face_or_frame
            print(f"Read data type: ######{self.label_type}######")
            print(f"Read data type: ######{self.face_or_frame}######")
            self.needed_data = self.get_needed_data(self.face_or_frame)
            print(self.needed_data)
        else:
            # 推理/评估时无 dataset_cfg，使用默认
            self.label_type = "onehot_wo_candidates"
            self.face_or_frame = "multiface_audio_face_text"
            self.needed_data = self.get_needed_data(self.face_or_frame)

        label_path = config.PATH_TO_LABEL[self.dataset]
        corpus = np.load(label_path, allow_pickle=True)["train_corpus"].tolist()
        train_names = [name for name in corpus]
        train_emos = [idx2emo[corpus[name]["emo"]] for name in corpus]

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

        # 只保留媒体文件实际存在的样本，避免 No such file or directory 导致训练崩溃
        def _path_exists(sample_name, root, ext):
            return os.path.isfile(os.path.join(root, sample_name + ext))

        needed = self.needed_data
        before = len(self.annotation)
        self.annotation = [
            ann for ann in self.annotation
            if _path_exists(ann["name"], vis_root, ".mp4")
            and (("audio" not in needed) or _path_exists(ann["name"], wav_root, ".wav"))
            and (("face" not in needed) or _path_exists(ann["name"], face_root, ".npy"))
        ]
        after = len(self.annotation)
        if after == 0:
            raise RuntimeError(
                "MELD: 过滤后 0 条训练样本（subvideo/subaudio/openface_face 中找不到与 label.npz 同名的文件）。\n"
                "请先：1) 解压 MELD.Raw 下的 train.tar.gz → train/、dev.tar.gz → dev/、test.tar.gz → test/；\n"
                "      2) 在项目根目录运行：python -c \"from toolkit.preprocess.meld import normalize_dataset_format; "
                "normalize_dataset_format('dataset/dataset/meld-process/MELD.Raw', 'dataset/dataset/meld-process')\""
            )
        if after < before:
            print(f"[MELD] filtered samples: {before} -> {after} (only use samples with existing media files)")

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
        """返回样本对应视频路径：vis_root / {name}.mp4。"""
        return os.path.join(self.vis_root, sample["name"] + ".mp4")

    def _get_audio_path(self, sample):
        """返回样本对应音频路径：wav_root / {name}.wav。"""
        return os.path.join(self.wav_root, sample["name"] + ".wav")

    def _get_face_path(self, sample):
        """返回样本对应人脸特征路径：face_root / {name}.npy。"""
        return os.path.join(self.face_root, sample["name"] + ".npy")

    def func_get_qa_onehot_w_candidates(self, sample, question_only=False):
        """从候选标签中选最符合情感的 onehot QA（get_qa_pairs 构建 candidates 时会调用，MELD 需提供）。"""
        question = f"Please select the label that can best describe the person's emotional state from the provided candidate labels: {self.candidate_labels}."
        if question_only:
            return question
        return {"question": question, "answer": f"The most likely label is {sample['onehot']}."}

    def _get_image_path(self, sample):
        """推理仅需图像时使用：从视频中随机取一帧转为 PIL.Image。"""
        full_video_fp = self._get_video_path(sample)
        vr = VideoReader(uri=full_video_fp, height=224, width=224)
        vlen = len(vr)
        index = random.randint(0, vlen - 1)
        frame = vr[index]
        return Image.fromarray(frame.numpy())

    def read_test_names(self):
        """从 config 读取 test_corpus，返回测试集样本名列表（长度 2610）。"""
        label_path = config.PATH_TO_LABEL[self.dataset]
        test_corpus = np.load(label_path, allow_pickle=True)["test_corpus"].tolist()
        test_names = [name for name in test_corpus]
        assert len(test_names) == 2610
        return test_names

    def get_test_name2gt(self):
        """返回测试集 name -> 情感类别下标（emo）的映射，用于推理评估。"""
        label_path = config.PATH_TO_LABEL[self.dataset]
        corpus = np.load(label_path, allow_pickle=True)["test_corpus"].tolist()
        name2gt = {name: corpus[name]["emo"] for name in corpus}
        return name2gt

    def get_emo2idx_idx2emo(self):
        """返回全局情感名与下标的双向映射。"""
        return emo2idx, idx2emo