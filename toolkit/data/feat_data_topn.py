"""
Top-N 特征输入数据集（离线特征版）。

这个 Dataset 用于“多特征融合/特征选择”实验：对每个模态（A/T/V）从一组候选特征中按性能排序，
选择排名靠前的 Top-N 个特征，并将它们作为并行输入喂给下游融合模型（例如 `attention_topn`）。

关键设计：
- `args.fusion_modality` 决定需要哪些模态（AVT/AV/AT/VT）
- 每次固定构造 **3 组**特征列表（即便是 AV/AT/VT，也用“重复某模态”凑满 3 组），从而保持后续模型输入结构一致
- 对每个特征的时序表示做 `mean` 聚合，得到 utterance-level 向量（与 `args.feat_type='utt'` 对齐）
- 返回的 batch 是一个 dict：`feat0..featK`（K = 3 * topn - 1），每个键对应一个特征源
"""

import torch
import numpy as np
from torch.utils.data import Dataset

from toolkit.globals import *
from toolkit.utils.read_data import *

## select top performed features for each modality
class Data_Feat_TOPN(Dataset):
    """
    从“按性能排序的候选特征列表”中取 Top-N，并读入对应离线特征。

    约束（由代码强制）：
    - `args.fusion_topn` 必须非空
    - `args.fusion_modality` 必须在 ['AVT','AV','AT','VT'] 中
    - 当前实现只支持 utterance-level 特征：`args.feat_type == 'utt'` 且 `args.feat_scale == 1`
    """
    def __init__(self, args, names, labels):

        # analyze path
        self.names = names
        self.labels = labels
        feat_root  = config.PATH_TO_FEATURES[args.dataset]
        assert args.fusion_topn is not None and args.fusion_modality in ['AVT','AV', 'AT', 'VT']
        if args.fusion_modality == 'AVT':
            RANK_LIST = [AUDIO_RANK_LOW2HIGH, TEXT_RANK_LOW2HIGH,  IMAGR_RANK_LOW2HIGH]
        elif args.fusion_modality == 'AT':
            # AT：A + T；为保持“3 组特征”的输入结构，这里第三组也复用 Text 排序表
            RANK_LIST = [AUDIO_RANK_LOW2HIGH, TEXT_RANK_LOW2HIGH,  TEXT_RANK_LOW2HIGH]
        elif args.fusion_modality == 'AV':
            # AV：A + V；第三组复用 Image/Video 排序表
            RANK_LIST = [AUDIO_RANK_LOW2HIGH, IMAGR_RANK_LOW2HIGH, IMAGR_RANK_LOW2HIGH]
        elif args.fusion_modality == 'VT':
            # VT：V + T；前两组复用 Text 排序表，第三组使用 Image/Video 排序表
            RANK_LIST = [TEXT_RANK_LOW2HIGH,  TEXT_RANK_LOW2HIGH,  IMAGR_RANK_LOW2HIGH]

        # gain all feature names
        featnames = []
        for RANK in RANK_LIST:
            # RANK 约定为 low->high；取最后 topn 个即“表现最好的 topn”
            featnames.extend(RANK[-args.fusion_topn:])
        assert len(featnames) == args.fusion_topn * 3
        featnames = [func_name_conversion(feature, suffix='UTT') for feature in featnames]
        featroots = [os.path.join(feat_root, feature) for feature in featnames]
        print (f'feature number: {len(featroots)}')

        # analyze params
        self.feat_type = args.feat_type
        self.feat_scale = args.feat_scale # 特征预压缩
        assert self.feat_scale == 1
        assert self.feat_type == 'utt'

        # read datas (reduce __getitem__ durations)
        whole_features, whole_dims = [], []
        for featroot in featroots:
            features, featdim = func_read_multiprocess(featroot, self.names, read_type='feat')
            for ii in range(len(features)):
                # 将时序特征聚合为 utterance-level 向量（与下游 `feat_type='utt'` 假设一致）
                features[ii] = np.mean(features[ii], axis=0)
            whole_features.append(features)
            whole_dims.append(featdim)
        self.whole_features = whole_features
        self.whole_dims = whole_dims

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
        """返回单条样本：标签 + name + 多路特征（feat0..featK）。"""
        instance = dict(
            emo   = self.labels[index]['emo'],
            val   = self.labels[index]['val'],
            name  = self.names[index],
        )
        for ii, features in enumerate(self.whole_features):
            instance[f'feat{ii}'] = features[index]
        return instance
    

    def collater(self, instances):
        """
        将样本列表拼成 batch。

        返回：
        - batch: dict，键为 `feat0..featK`，值为 FloatTensor [B, D_i]
        - emos: LongTensor [B]
        - vals: FloatTensor [B]
        - names: List[str] 长度 B
        """

        batch = dict()
        for ii in range(len(self.whole_features)):
            batch[f'feat{ii}'] = [instance[f'feat{ii}'] for instance in instances]
            batch[f'feat{ii}'] = torch.FloatTensor(np.array(batch[f'feat{ii}']))

        emos  = torch.LongTensor([instance['emo']  for instance in instances])
        vals  = torch.FloatTensor([instance['val']  for instance in instances])
        names = [instance['name'] for instance in instances]

        return batch, emos, vals, names
    

    def get_featdim(self):
        """
        返回每一路特征的维度列表。

        这里返回三份相同的 `whole_dims`，是为了兼容部分下游融合模型的接口签名
        （它们可能按“(audio_dims, text_dims, visual_dims)”三元组来取维度信息）。
        """
        print (f'topn feature dims: {self.whole_dims}')
        return self.whole_dims, self.whole_dims, self.whole_dims
    