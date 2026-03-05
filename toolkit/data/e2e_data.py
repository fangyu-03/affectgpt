"""
端到端（E2E）数据集封装：直接从原始模态读取并经预训练 processor 转成模型输入张量。

本文件属于 `toolkit/` 体系，主要服务于 `toolkit/models/*` 中的传统/对比实验模型，
与 `my_affectgpt/` 下的 AffectGPT 主框架（Q-Former + LLM 生成）是两条相对独立的管线。

核心特点：
- 通过 `args.e2e_name` 自动决定模态分支（audio/text/video）
- 使用 `load_e2e_pretrain_processor(model_name)` 统一加载对应预训练模型的 processor/tokenizer
- `__getitem__` 返回单条样本的输入张量（键名随模态不同而不同）
- `collater` 将不同模态的输入拼成 batch，并统一返回 `(batch, emos, vals, names)`
"""

import numpy as np

import torch
import random
from torch.utils.data import Dataset

from toolkit.utils.functions import *
from toolkit.utils.e2e_utils import *
from toolkit.utils.read_data import *

class Data_E2E(Dataset):
    """
    E2E Dataset：按 `args.e2e_name` 选择一种模态（audio/text/video）进行端到端输入构造。

    参数：
    - `args.dataset`：用于从 `config.PATH_TO_*` 读取数据根目录与标注路径
    - `args.e2e_name`：预训练模型名字（在 `toolkit.utils.e2e_utils` 中定义并分组到 WHOLE_*）
    - `names`：样本名列表（与 labels 对齐）
    - `labels`：标签字典列表/数组（期望包含 `emo` 与 `val` 字段）
    """
    def __init__(self, args, names, labels):

        self.names = names
        self.labels = labels

        # gain path
        self.label_path = config.PATH_TO_LABEL[args.dataset]
        self.audio_root = config.PATH_TO_RAW_AUDIO[args.dataset]
        self.video_root = config.PATH_TO_RAW_VIDEO[args.dataset]
        self.trans_path = config.PATH_TO_TRANSCRIPTIONS[args.dataset]

        # gain (modality, model_name)
        # e2e_name 被分到三类：WHOLE_AUDIO / WHOLE_TEXT / WHOLE_IMAGE（此处 image 实际代表视频帧输入）
        if args.e2e_name in WHOLE_AUDIO:
            modality = 'audio'
        elif args.e2e_name in WHOLE_TEXT:
            modality = 'text'
        elif args.e2e_name in WHOLE_IMAGE:
            modality = 'video'
        self.modality = modality
        self.model_name = args.e2e_name
        print (f'{self.modality} with pretrained model => {self.model_name}')

        # gain processor
        # processor/tokenizer 的具体返回类型依赖 model_name（例如 CLIP/VideoMAE/Wav2Vec2/Tokenizer）
        self.processor = load_e2e_pretrain_processor(self.model_name)

        # pre-load data: (reduce __getitem__ durations) => pre-load may cause OOM [remove this process]
        if self.modality == 'text':
            # 文本分支：可预加载 name->subtitle 映射，减少 __getitem__ 的 I/O
            self.name2trans = func_gain_name2trans(self.trans_path)
        
        # debug
        # debug 模式：随机抽取 32 条样本跑一遍 collate，用于提前暴露 shape/processor 问题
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
        返回单条样本。

        通用字段：
        - `emo`：离散情感类别（int）
        - `val`：连续/回归值（float）
        - `name`：样本名（用于定位原始文件）

        模态字段（只会出现其一）：
        - text: `input_ids`（1D LongTensor，未 pad）
        - video: `video`（通常是 [T, 3, 224, 224] 的 float/np array，由 processor 输出）
        - audio: `audio`（通常是 [chunks, samples]，由 processor 输出）
        """
        name  = self.names[index]
        instance = dict(
            emo = self.labels[index]['emo'],
            val = self.labels[index]['val'],
            name = name,
        )

        if self.modality == 'text':
            subtitle = self.name2trans[name]
            if subtitle == '': subtitle = '没有字幕信息。' # => 避免微调模型会出现nan问题
            # add_special_tokens=False：该管线通常希望自己控制 prompt/特殊符号，而不是让 tokenizer 自动加 BOS/EOS
            input_ids = self.processor(subtitle,
                                       return_tensors="pt",
                                       padding="longest",
                                       max_length=1000,
                                       truncation=True,
                                       add_special_tokens=False).input_ids[0]
            instance['input_ids'] = input_ids

        elif self.modality == 'video':
            if self.model_name in [CLIP_VIT_BASE, CLIP_VIT_LARGE]: # 这个我们之前测试的时候是采用全帧的，那么e2e也得用全帧的 [设置的大一点吧]
                # frames = load_video_from_npy(name, n_frms=16, readtype='uniform', return_raw=True) # [16, 224, 224, 3]
                # CLIP 分支：采样更多帧（这里设为 60）以覆盖更长时间信息；processor 期望输入 PIL.Image 列表
                frames = load_video_from_npy(name, n_frms=60, readtype='uniform', return_raw=True) # [60, 224, 224, 3]
                images = [func_decord_to_image(frame) for frame in frames]
                video = self.processor(images=images)['pixel_values'] # [16, 3, 224, 224]
            elif self.model_name in [VIDEOMAE_BASE, VIDEOMAE_LARGE]: # 之前测试的时候，我们也是这么采的，均匀16帧
                # VideoMAE 分支：按论文/常见设置均匀 16 帧；processor 期望输入帧数组列表
                frames = load_video_from_npy(name, n_frms=16, readtype='uniform', return_raw=True) # [16, 224, 224, 3]
                video = self.processor(list(frames))['pixel_values'][0] # [16, 3, 224, 224]
            instance['video'] = video

        elif self.modality == 'audio':
            audio_path = func_gain_audiopath(self.audio_root, name)
            # 统一音频格式：将整段音频切成若干 chunks（例如 8 段），每段长度约为 32000（2s@16kHz）
            waveform = load_and_transform_audio_data([audio_path], "cpu", sample_rate=16000, return_raw=True) # [1, 8, 32000] all audio convert into an unified format
            audio = self.processor(list(waveform[0]), sampling_rate=16000).input_values[0] # [8, 32000]
            instance['audio'] = audio

        return instance
    
    def collater(self, instances):
        """
        将 `__getitem__` 的样本列表拼成 batch。

        返回：
        - batch: dict（键随模态不同而不同）
          - text: `input_ids` + `attention_masks`
          - video: `videos`
          - audio: `audios`
        - emos: LongTensor [B]
        - vals: FloatTensor [B]
        - names: List[str] 长度 B
        """
        
        if self.modality == 'text':
            batch_input_ids = [instance['input_ids'] for instance in instances]
            batch_input_ids = torch.nn.utils.rnn.pad_sequence(batch_input_ids, 
                                                              batch_first=True, 
                                                              padding_value=self.processor.pad_token_id)
            batch = dict(
                input_ids=batch_input_ids, # [batch, seqlen]
                attention_masks=batch_input_ids.ne(self.processor.pad_token_id), # mask padded input
            )
        
        elif self.modality == 'video':
            # video 通常是 N * [T, 3, 224, 224]（T 可能是 60 或 16，取决于 model_name 分支）
            videos = np.array([instance['video'] for instance in instances])
            batch = dict(videos = torch.FloatTensor(videos))
    
        elif self.modality == 'audio':    
            # audio 通常是 N * [chunks, samples]，例如 [8, 32000]
            audios = np.array([instance['audio'] for instance in instances])
            batch = dict(audios = torch.FloatTensor(audios))
            
        emos  = torch.LongTensor([instance['emo']  for instance in instances])
        vals  = torch.FloatTensor([instance['val']  for instance in instances])
        names = [instance['name'] for instance in instances]

        return batch, emos, vals, names


    def get_featdim(self):
        """
        E2E 分支不返回固定的离线特征维度；此处占位返回 (-1, -1, -1)。
        具体下游若需要维度信息，应从模型/processor 的 config 中推断。
        """
        return -1, -1, -1
