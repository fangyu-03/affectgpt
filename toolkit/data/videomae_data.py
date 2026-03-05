"""
VideoMAE 预训练/测试数据集封装（端到端读取视频帧）。

该文件属于 `toolkit/` 体系，主要用于 `videomae_pretrain` 等对比/预训练测试模型的数据输入，
与 AffectGPT 主框架（`my_affectgpt/`）的多模态 Q-Former + LLM 生成流程是独立的管线。

实现要点：
- 仅支持 `VIDEOMAE_BASE` / `VIDEOMAE_LARGE`（通过 `args.e2e_name` 指定）
- 每条样本从预处理后的 `.npy` 视频帧中采样一个连续片段（16 帧）
- 使用 `load_e2e_pretrain_processor(model_name)` 得到 VideoMAE 对应的 processor，
  输出 `pixel_values` 作为模型输入（典型形状：`[T, 3, 224, 224]`）
- `collater` 将视频堆叠为 `batch["videos"]`，并返回 `(batch, emos, vals, names)`
"""

import numpy as np

import torch
import random
from torch.utils.data import Dataset

from toolkit.utils.functions import *
from toolkit.utils.e2e_utils import *
from toolkit.utils.read_data import *


# 如果预先全部加载，会出现内存爆炸的情况
class Data_VIDEOMAE(Dataset):
    """
    VideoMAE 专用 Dataset。

    输入：
    - `names`：样本名列表（用于定位对应 `.npy` 帧序列）
    - `labels`：标签字典列表/数组（需要包含 `emo` 与 `val` 字段）

    注意：本类强制 `args.e2e_name` 为 VideoMAE 的模型名，用于选择正确的 processor。
    """
    def __init__(self, args, names, labels):

        self.names = names
        self.labels = labels

        # gain path
        self.label_path = config.PATH_TO_LABEL[args.dataset]
        self.video_root = config.PATH_TO_RAW_VIDEO[args.dataset]
        self.trans_path = config.PATH_TO_TRANSCRIPTIONS[args.dataset]

        # gain (modality, model_name)
        if args.e2e_name in WHOLE_AUDIO:
            modality = 'audio'
        elif args.e2e_name in WHOLE_TEXT:
            modality = 'text'
        elif args.e2e_name in WHOLE_IMAGE:
            modality = 'video'
        self.modality = modality
        self.model_name = args.e2e_name
        # 该 Dataset 只服务 VideoMAE 预训练/测试分支
        assert args.e2e_name in [VIDEOMAE_BASE, VIDEOMAE_LARGE]
        print (f'{self.modality} with pretrained model => {self.model_name}')

        # gain processor
        # VideoMAE 的 processor 期望输入帧数组列表，返回 `pixel_values`
        self.processor = load_e2e_pretrain_processor(self.model_name)

        # debug
        if args.debug:
            instances = []
            for _ in range(32):
                index = random.randint(0, len(self.names)-1)
                instances.append(self.__getitem__(index))
            self.collater(instances)

    def __len__(self):
        return len(self.names)


    def __getitem__(self, index):
        """
        返回单条样本：
        - `video`: FloatTensor/ndarray，典型为 `[16, 3, 224, 224]`
        - 以及 `emo/val/name`

        采样策略：`continuous_polish` 表示从视频中采样一个连续片段（起点随机/可变），更贴近预训练设置。
        """
        name  = self.names[index]
        instance = dict(
            emo = self.labels[index]['emo'],
            val = self.labels[index]['val'],
            name = name,
        )

        # 相比于preload for accelate, 这种操作start是随机的
        frames = load_video_from_npy(name, n_frms=16, readtype='continuous_polish', return_raw=True) # [16, 224, 224, 3]
        instance['video'] = self.processor(list(frames))['pixel_values'][0] # [16, 3, 224, 224]
        return instance
        
    def collater(self, instances):
        """
        将样本列表堆叠成 batch。

        返回：
        - batch["videos"]: FloatTensor [B, 16, 3, 224, 224]
        - emos: LongTensor [B]
        - vals: FloatTensor [B]
        - names: List[str]
        """
        
        videos = np.array([instance['video'] for instance in instances])
        batch = dict(videos = torch.FloatTensor(videos)) # [B, 16, 3, 224, 224]
    
        emos  = torch.LongTensor([instance['emo']  for instance in instances])
        vals  = torch.FloatTensor([instance['val']  for instance in instances])
        names = [instance['name'] for instance in instances]

        return batch, emos, vals, names


    def get_featdim(self):
        """端到端输入不对应固定离线特征维度，这里返回占位 (-1, -1, -1)。"""
        return -1, -1, -1
