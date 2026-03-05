"""
离线特征（feature）输入数据集。

该 Dataset 属于 `toolkit/` 体系，主要用于传统多模态方法（`toolkit/models/*`）的训练/评估，
输入不是原始视频/音频/文本，而是已经离线抽取并保存成 `.npy` 的特征。

支持三种特征粒度（由 `args.feat_type` 控制）：
- `utt`：utterance-level（每模态每样本最终为 1 条向量）
- `frm_align`：frame-level 且跨模态“按文本时间步对齐”（先模态对齐再样本 padding）
- `frm_unalign`：frame-level 不做跨模态对齐，只做样本级 padding

额外能力：
- `args.feat_scale`：对时间维做预压缩（减少序列长度/加速训练）
- `args.snr`：用于读取“加噪/不同 SNR”版本的特征目录（通过命名拼接实现）
"""

import torch
import numpy as np
from torch.utils.data import Dataset
from toolkit.utils.read_data import *

class Data_Feat(Dataset):
    """
    读取三模态离线特征（audio/text/video），并在初始化阶段完成压缩/对齐/padding，
    使得 `__getitem__` 与 `collater` 仅做简单索引与堆叠，降低 DataLoader 开销。

    期望 `labels[index]` 至少包含：
    - `emo`：离散情感类别（int）
    - `val`：连续/回归值（float）
    """
    def __init__(self, args, names, labels):

        # analyze path
        self.names = names
        self.labels = labels
        feat_root  = config.PATH_TO_FEATURES[args.dataset]
        # 通过 snr 控制特征读取位置：若为 None，读取“干净特征”；否则读取“加噪 SNR 版本”的目录名
        # 目录命名约定来自数据预处理脚本（例如：`xxx-UTT` -> `xxx-{snr}-UTT`）
        if args.snr is None:
            audio_root = os.path.join(feat_root, args.audio_feature)
            text_root  = os.path.join(feat_root, args.text_feature )
            video_root = os.path.join(feat_root, args.video_feature)
        else:
            # data2vec-audio-base-960h-UTT -> data2vec-audio-base-960h-noisesnrmix-UTT
            # eGeMAPS_UTT -> eGeMAPS_noisesnrmix_UTT
            audio_root = os.path.join(feat_root, args.audio_feature[-4].join([args.audio_feature[:-4], args.snr, 'UTT']))
            text_root  = os.path.join(feat_root, args.text_feature[-4].join([args.text_feature[:-4], args.snr, 'UTT']))
            video_root = os.path.join(feat_root, args.video_feature[-4].join([args.video_feature[:-4], args.snr, 'UTT']))
        print (f'audio feature root: {audio_root}')

        # --------------- temporal test ---------------
        # for name in names: assert os.path.exists(os.path.join(audio_root, name+'.npy'))

        # analyze params
        self.feat_type = args.feat_type
        self.feat_scale = args.feat_scale # 特征预压缩
        assert self.feat_scale >= 1
        assert self.feat_type in ['utt', 'frm_align', 'frm_unalign']

        # 读取离线特征（多进程 I/O）；同时返回每个模态的特征维度 adim/tdim/vdim
        audios, self.adim = func_read_multiprocess(audio_root, self.names, read_type='feat')
        texts,  self.tdim = func_read_multiprocess(text_root,  self.names, read_type='feat')
        videos, self.vdim = func_read_multiprocess(video_root, self.names, read_type='feat')

        # 初始化阶段预处理：提前完成压缩/对齐/padding，减少 collater 的 runtime 开销
        # step1) 预压缩（通常沿时间维下采样/聚合）
        audios, texts, videos = feature_scale_compress(audios, texts, videos, self.feat_scale)
        # step2) 对齐/补齐（让 batch 内可直接堆叠成 ndarray/tensor）
        if self.feat_type == 'utt':
            # utterance-level：将每模态序列聚合成单个向量（每样本每模态 1 x D）
            audios, texts, videos = align_to_utt(audios, texts, videos)
        elif self.feat_type == 'frm_align':
            # frame-level 且跨模态对齐：先把 A/V 对齐到文本时间步，再做样本级 padding
            audios, texts, videos = align_to_text(audios, texts, videos)
            audios, texts, videos = pad_to_maxlen_pre_modality(audios, texts, videos)
        elif self.feat_type == 'frm_unalign':
            # frame-level 不做跨模态对齐：仅对每个模态分别做样本级 padding
            audios, texts, videos = pad_to_maxlen_pre_modality(audios, texts, videos)
        self.audios, self.texts, self.videos = audios, texts, videos

 
    def __len__(self):
        return len(self.names)


    def __getitem__(self, index):
        """返回单条样本：三模态特征 + 标签 + name。"""
        instance = dict(
            audio = self.audios[index],
            text  = self.texts[index],
            video = self.videos[index],
            emo   = self.labels[index]['emo'],
            val   = self.labels[index]['val'],
            name  = self.names[index],
        )
        return instance
    

    def collater(self, instances):
        """
        将样本列表堆叠成 batch。

        返回：
        - batch: dict，包含 `audios/texts/videos`（FloatTensor）
        - emos: LongTensor [B]
        - vals: FloatTensor [B]
        - names: List[str] 长度 B
        """
        audios = [instance['audio'] for instance in instances]
        texts  = [instance['text']  for instance in instances]
        videos = [instance['video'] for instance in instances]

        batch = dict(
            audios = torch.FloatTensor(np.array(audios)),
            texts  = torch.FloatTensor(np.array(texts)),
            videos = torch.FloatTensor(np.array(videos)),
        )
        
        emos  = torch.LongTensor([instance['emo']  for instance in instances])
        vals  = torch.FloatTensor([instance['val']  for instance in instances])
        names = [instance['name'] for instance in instances]

        return batch, emos, vals, names
    

    def get_featdim(self):
        """返回三模态离线特征维度（adim, tdim, vdim）。"""
        print (f'audio dimension: {self.adim}; text dimension: {self.tdim}; video dimension: {self.vdim}')
        return self.adim, self.tdim, self.vdim
    