"""
DIM（维度/情感分析）任务的跨数据集训练/测试封装（cross-domain）。

该模块用于 `toolkit/dataloader/__init__.py` 中的 CROSSDIM 路由：
- train/val 来自 `args.train_dataset`
- test 来自 `args.test_dataset`

适用数据集组（见 `DIM_DATASET`）：CMUMOSI / CMUMOSEI / SIMS / SIMSv2。

评测口径（与 `cmudata.py` 一致）：
- 将连续值 `val` 转成二分类（>0 为 positive，<0 为 negative）
- 过滤 val == 0 的样本
- 计算 Accuracy 与 weighted F1（WAF）

额外注意：
- SIMS/SIMSv2 的 val 通常在 [-1, 1]，而 CMU 系列常在 [-3, 3]；
  为了跨库统一评测范围，本实现会对 SIMS/SIMSv2 的 `val` 做 *3 缩放。
"""

import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score

from ..globals import *
from toolkit.data import get_datasets

class CROSSDIM:
    """DIM 数据集跨域训练/测试（train_dataset -> test_dataset）的 dataloader 封装。"""

    def __init__(self, args):
        self.args = args
        self.debug = args.debug
        self.batch_size = args.batch_size
        self.num_workers = args.num_workers
        self.train_dataset = args.train_dataset
        self.test_dataset = args.test_dataset

        # update args
        # DIM 任务通常只关心连续维度（val），因此 output_dim2=1；output_dim1=0 表示不使用离散情绪头
        args.output_dim1 = 0
        args.output_dim2 = 1
        args.metric_name = 'emo'

    def get_loaders(self):
        """
        构建跨域 DataLoader：
        - train/val 使用 train_dataset（训练域）
        - test 使用 test_dataset（测试域）

        与 `toolkit` 训练框架约定一致，返回的 loaders 都用 list 包一层。
        """
        dataloaders = []
        for data_type in ['train', 'val', 'test']:
            if data_type in ['train', 'val']:
                # 训练/验证阶段读取 train_snr 对应的特征版本
                self.args.snr = self.args.train_snr
                self.args.dataset = self.train_dataset
                names, labels = self.read_names_labels(self.train_dataset, data_type, debug=self.debug)
                print (f'{data_type}: sample number {len(names)}')
                dataset = get_datasets(self.args, names, labels)
            else:
                # 测试阶段切换到 test_dataset，并读取 test_snr 对应的特征版本
                self.args.snr = self.args.test_snr
                self.args.dataset = self.test_dataset
                names, labels = self.read_names_labels(self.test_dataset, data_type, debug=self.debug)
                print (f'{data_type}: sample number {len(names)}')
                dataset = get_datasets(self.args, names, labels)

            if data_type in ['train']:
                dataloader = DataLoader(dataset,
                                        batch_size=self.batch_size,
                                        num_workers=self.num_workers,
                                        collate_fn=dataset.collater,
                                        pin_memory=True)
            else:
                dataloader = DataLoader(dataset,
                                        batch_size=self.batch_size,
                                        num_workers=self.num_workers,
                                        collate_fn=dataset.collater,
                                        shuffle=False,
                                        pin_memory=True)
            dataloaders.append(dataloader)
        train_loaders = [dataloaders[0]]
        eval_loaders  = [dataloaders[1]]
        test_loaders  = [dataloaders[2]]
                
        return train_loaders, eval_loaders, test_loaders
    

    def read_names_labels(self, dataset, data_type, debug=False):
        """
        读取某个数据集的 train/val/test split。

        npz 内部结构约定（字典）：
        - train_corpus / val_corpus / test_corpus
          - key: sample name
          - value: label dict（至少包含 'emo' 与 'val'）
        """
        # gain label path
        label_path = config.PATH_TO_LABEL[dataset]
        names, labels = [], []
        if data_type == 'train': corpus = np.load(label_path, allow_pickle=True)['train_corpus'].tolist()
        if data_type == 'val':   corpus = np.load(label_path, allow_pickle=True)['val_corpus'].tolist()
        if data_type == 'test':  corpus = np.load(label_path, allow_pickle=True)['test_corpus'].tolist()
        for name in corpus:
            names.append(name)
            labels.append(corpus[name])
        # label mapping to same dimension
        if dataset in ['SIMS', 'SIMSv2']:
            # SIMS 系列 val 通常在 [-1, 1]，缩放到 [-3, 3] 以与 CMU 系列对齐
            for ii in range(len(labels)):
                labels[ii]['val'] = labels[ii]['val'] * 3
        # for debug
        if debug: 
            names = names[:100]
            labels = labels[:100]
        return names, labels


    # CMU 采用的指标，是将val转成2分类计算 ACC, WAF [all labels in range [-3, 3]]
    def calculate_results(self, emo_probs=[], emo_labels=[], val_preds=[], val_labels=[]):
        """
        评测口径：
        - 将连续值 val 转成二分类（>0 为 positive，<0 为 negative）
        - 过滤 val==0 的样本（neutral/不确定，避免影响二分类指标）
        """
        
        non_zeros = np.array([i for i, e in enumerate(val_labels) if e != 0]) # remove 0, and remove mask
        emo_accuracy = accuracy_score((val_labels[non_zeros] > 0), (val_preds[non_zeros] > 0))
        emo_fscore = f1_score((val_labels[non_zeros] > 0), (val_preds[non_zeros] > 0), average='weighted')

        results = { 
                    'valpreds':  val_preds,
                    'vallabels': val_labels,
                    'emoacc':    emo_accuracy,
                    'emofscore': emo_fscore
                    }
        outputs = f'f1:{emo_fscore:.4f}_acc:{emo_accuracy:.4f}'

        return results, outputs
    