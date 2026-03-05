"""
CMU-MOSI / CMU-MOSEI 数据加载与评测封装（toolkit 体系）。

该模块用于维度/情感分析类任务（DIM_DATASET），典型 label 是连续值 `val`：
- val > 0：positive
- val < 0：negative
- val = 0：通常视为 neutral 或被过滤（本实现里评测时直接去掉 0）

核心职责：
- 读取 `config.PATH_TO_LABEL[dataset]`（npz）中的 train/val/test corpus
- 构造 `toolkit.data.get_datasets`，从离线特征或 E2E 管线读取输入
- 根据 `train_snr/test_snr` 切换读取“干净/加噪”的特征版本
- 提供统一的 `get_loaders()` / `calculate_results()` 接口
"""

import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score

from ..globals import *
from toolkit.data import get_datasets

# CMU 数据集测试的时候，是包括 [train, val, test]
class CMUDATA:
    """CMU-MOSI/CMU-MOSEI 的 dataloader 封装。"""

    def __init__(self, args):
        self.args = args
        self.debug = args.debug
        self.batch_size = args.batch_size
        self.num_workers = args.num_workers
        self.label_path = config.PATH_TO_LABEL[args.dataset]

        self.dataset = args.dataset
        assert self.dataset in ['CMUMOSI', 'CMUMOSEI']
        
        # update args：与下游训练/评测框架约定的通用字段
        # DIM 任务通常只关心连续维度（val），因此 output_dim2=1；output_dim1=0 表示不使用离散情绪头
        args.output_dim1 = 0
        args.output_dim2 = 1
        args.metric_name = 'emo'

    def get_loaders(self):
        """
        构建并返回 DataLoader。

        返回结构与 `toolkit` 训练脚本约定一致：都是 list 包一层，便于后续扩展多数据集/多 loader。
        - train_loaders: [train_loader]
        - eval_loaders:  [val_loader]
        - test_loaders:  [test_loader]
        """
        dataloaders = []
        for data_type in ['train', 'val', 'test']:
            names, labels = self.read_names_labels(self.label_path, data_type, debug=self.debug)
            print (f'{data_type}: sample number {len(names)}')

            if data_type in ['train', 'val']:
                # 训练/验证阶段读取 train_snr 对应的特征版本（可用于噪声鲁棒性实验）
                self.args.snr = self.args.train_snr
                dataset = get_datasets(self.args, names, labels)
            else:
                # 测试阶段读取 test_snr 对应的特征版本
                self.args.snr = self.args.test_snr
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
    

    def read_names_labels(self, label_path, data_type, debug=False):
        """
        从 npz 标注文件中读取某个 split 的样本名与标签。

        npz 内部结构约定（字典）：
        - train_corpus / val_corpus / test_corpus
          - key: sample name
          - value: label dict（至少包含 'emo' 与 'val'）
        """
        names, labels = [], []
        if data_type == 'train': corpus = np.load(label_path, allow_pickle=True)['train_corpus'].tolist()
        if data_type == 'val':   corpus = np.load(label_path, allow_pickle=True)['val_corpus'].tolist()
        if data_type == 'test':  corpus = np.load(label_path, allow_pickle=True)['test_corpus'].tolist()
        for name in corpus:
            names.append(name)
            labels.append(corpus[name])
        # for debug
        if debug: 
            names = names[:100]
            labels = labels[:100]
        return names, labels


    # CMU 采用的指标，是将val转成2分类计算 ACC, WAF
    def calculate_results(self, emo_probs=[], emo_labels=[], val_preds=[], val_labels=[]):
        """
        评测口径（CMU 系列常见做法）：
        - 将连续值 val 转成二分类（>0 为 positive，<0 为 negative）
        - 过滤 val==0 的样本（neutral/不确定，避免影响二分类指标）

        返回：
        - results: dict（含原始预测/标签与指标）
        - outputs: str（便于日志打印）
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
    
   