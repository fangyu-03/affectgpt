"""
MER2023 无标注数据加载封装（toolkit 体系）。

用途：
- 为“预训练/自训练/半监督”流程提供大量无标注样本；
- 这里不做情感类别/维度评测，训练时通常只关心 loss 的下降趋势与表示学习效果。

数据来源：
- `unlabel-name2len.npz`：保存 `name2len`（样本名 -> 帧数/长度）的字典

核心策略：
- 过滤过短样本：只保留长度 >= 3 秒（按 25fps 近似为 >= 3*25 帧）
  （注：代码注释提到“处理时会删除前后 1s”，因此需要更长原始片段以保证有效内容）
- 由于无标注，labels 使用占位值：`emo=0`、`val=-10`
- 随机 5 折划分，但预训练阶段只取其中 1 折（第 0 折）作为 train/eval 便于快速迭代
"""

import os
import random
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler

from ..globals import *
from toolkit.data import get_datasets

class MER2023_UNLABEL:
    """MER2023 无标注样本的 dataloader（仅用于基于 loss 的预训练/调试）。"""

    def __init__(self, args):
        self.args = args
        self.debug = args.debug
        self.batch_size = args.batch_size
        self.num_workers = args.num_workers
        self.face_root = config.PATH_TO_RAW_FACE[args.dataset]
        self.video_root = config.PATH_TO_RAW_VIDEO[args.dataset]
        self.name2len_path = os.path.join(config.DATA_DIR[args.dataset], 'unlabel-name2len.npz')

        self.dataset = args.dataset
        assert self.dataset in ['MER2023_UNLABEL']

        # update args
        # 无标注预训练：不做分类/回归头输出，指标也不计算情感分数，只看 loss
        args.output_dim1 = 0
        args.output_dim2 = 0
        args.metric_name = 'loss'

    def get_loaders(self):
        """
        构建 train/eval loaders。

        返回：
        - train_loaders: [train_loader]
        - eval_loaders:  [eval_loader]
        - test_loaders:  []（无标注数据不单独提供 test）
        """
        
        ################ whole faces ################
        names, labels = self.read_names_labels(self.name2len_path, debug=self.debug)
        print (f'sample number {len(names)}') # 73953 samples -> 32983
        whole_dataset = get_datasets(self.args, names, labels)

        # gain indices for cross-validation
        train_eval_idxs = self.random_split_indexes(len(names), 5)

        # 虽然分割成五折，但该无标注预训练流程通常只取 1 折用于快速迭代/验证管线可用性
        train_idxs = train_eval_idxs[0][0]
        eval_idxs  = train_eval_idxs[0][1]
        train_loader = DataLoader(whole_dataset,
                                  batch_size=self.batch_size,
                                  sampler=SubsetRandomSampler(train_idxs), # random sampler will shuffle index
                                  num_workers=self.num_workers,
                                  collate_fn=whole_dataset.collater,
                                  pin_memory=True)
        eval_loader = DataLoader(whole_dataset,
                                 batch_size=self.batch_size,
                                 sampler=SubsetRandomSampler(eval_idxs),
                                 num_workers=self.num_workers,
                                 collate_fn=whole_dataset.collater,
                                 pin_memory=True)

        return [train_loader], [eval_loader], []
    
    def read_names_labels(self, name2len_path, debug=False):
        """
        从 `name2len` 中读取样本名，并生成占位 labels。

        - 过滤规则：长度 >= 3 秒（按 25fps 近似为 >= 3*25 帧）
        - labels 占位：`{'emo': 0, 'val': -10}`
        """
        
        # 至少为 3s [因为考虑处理的时候删除前后1s的数据，降低噪声]
        names = [] 
        name2len = np.load(name2len_path, allow_pickle=True)['name2len'].tolist()
        for name in name2len: 
            if name2len[name] >= 3*25:
                names.append(name)

        # 生成 labels
        labels = len(names) * [{'emo': 0, 'val': -10}]
        if debug: 
            names = names[:100]
            labels = labels[:100]
        return names, labels

    ## 生成 n-folder 交叉验证需要的index信息
    def random_split_indexes(self, whole_num, num_folder):
        """随机 K 折划分索引：打散后均分成 num_folder 折，并返回每折的 (train_idxs, eval_idxs)。"""

        # gain indices for cross-validation
        indices = np.arange(whole_num)
        random.shuffle(indices)

        # split indices into five-fold
        whole_folder = []
        each_folder_num = int(whole_num / num_folder)
        for ii in range(num_folder-1):
            each_folder = indices[each_folder_num*ii: each_folder_num*(ii+1)]
            whole_folder.append(each_folder)
        each_folder = indices[each_folder_num*(num_folder-1):]
        whole_folder.append(each_folder)
        assert len(whole_folder) == num_folder
        assert sum([len(each) for each in whole_folder if 1==1]) == whole_num

        ## split into train/eval
        train_eval_idxs = []
        for ii in range(num_folder): # ii in [0, 4]
            eval_idxs = whole_folder[ii]
            train_idxs = []
            for jj in range(num_folder):
                if jj != ii: train_idxs.extend(whole_folder[jj])
            train_eval_idxs.append([train_idxs, eval_idxs])
        
        return train_eval_idxs
    
    # 不在情感维度进行评价，预训练看的是loss下降轨迹
    def calculate_results(self, emo_probs=[], emo_labels=[], val_preds=[], val_labels=[]):
        """
        无标注预训练不计算情感指标；此处返回空结果占位。

        下游训练脚本通常只记录 loss 曲线，不依赖该函数输出。
        """
        
        results = {}
        outputs = ""
        return results, outputs

