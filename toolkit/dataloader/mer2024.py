"""
MER2024 数据加载与评测封装（toolkit 体系）。

与 `mer2023.py` 的差异（从该实现看）：
- 只做 **6 类离散情绪分类**（`args.output_dim1=6`，`args.output_dim2=0`）
- 训练/验证：从 `train_corpus` 读取后做随机 5 折交叉验证（CV）
- 测试：在 `test1_corpus` 与 `test2_corpus` 上评测（返回 2 个 test_loader）

评测指标：
- Accuracy
- weighted F1（WF1）

注意：
- 本实现仍在 labels 中保留 `val` 字段（统一设为 -10 占位），主要是为了兼容 `toolkit.data`/模型接口；
  但 MER2024 的评测不使用 val。
"""

import random
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from sklearn.metrics import mean_squared_error
from sklearn.metrics import f1_score, accuracy_score

from ..globals import *
from toolkit.data import get_datasets

# MER 测试的时候，是将 train 随机分成5份进行cv，test包括 [test1, test2, test3]
class MER2024:
    """MER2024 dataloader：train_corpus 5 折 CV，test1/test2 两个测试集。"""

    def __init__(self, args):
        self.args = args
        self.debug = args.debug
        self.num_folder = 5
        self.batch_size = args.batch_size
        self.num_workers = args.num_workers
        self.label_path = config.PATH_TO_LABEL[args.dataset]

        self.dataset = args.dataset
        assert self.dataset in ['MER2024']

        # update args
        # DIS 任务：只做离散情绪分类头（6 类）；不使用维度回归头（output_dim2=0）
        args.output_dim1 = 6
        args.output_dim2 = 0
        args.metric_name = 'emo'
      

    def get_loaders(self):
        """
        构建 train/eval/test loaders。

        返回：
        - train_loaders: List[DataLoader]（5 折）
        - eval_loaders:  List[DataLoader]（5 折，对应 train_loaders）
        - test_loaders:  List[DataLoader]（2 个：test1/test2）
        """
        
        ################ train & eval (five-fold) ################        
        data_type = 'train'
        names, labels = self.read_names_labels(self.label_path, data_type, debug=self.debug)
        print (f'{data_type}: sample number {len(names)}')
        # 训练/验证阶段读取 train_snr 对应的特征版本（可用于噪声鲁棒性实验）
        self.args.snr = self.args.train_snr
        train_dataset = get_datasets(self.args, names, labels)

        # gain indices for cross-validation
        whole_num = len(names)
        train_eval_idxs = self.random_split_indexes(whole_num, self.num_folder)

        ## gain train and eval loaders
        train_loaders = []
        eval_loaders = []
        for ii in range(len(train_eval_idxs)):
            train_idxs = train_eval_idxs[ii][0]
            eval_idxs  = train_eval_idxs[ii][1]
            train_loader = DataLoader(train_dataset,
                                      batch_size=self.batch_size,
                                      sampler=SubsetRandomSampler(train_idxs), # random sampler will shuffle index
                                      num_workers=self.num_workers,
                                      collate_fn=train_dataset.collater,
                                      pin_memory=True)
            eval_loader = DataLoader(train_dataset,
                                     batch_size=self.batch_size,
                                     sampler=SubsetRandomSampler(eval_idxs),
                                     num_workers=self.num_workers,
                                     collate_fn=train_dataset.collater,
                                     pin_memory=True)
            train_loaders.append(train_loader)
            eval_loaders.append(eval_loader)

        ################ test sets (test1 & test2) ################
        test_loaders = []
        for data_type in ['test1', 'test2']:
            names, labels = self.read_names_labels(self.label_path, data_type, debug=self.debug)
            print (f'{data_type}: sample number {len(names)}')
            # 测试阶段读取 test_snr 对应的特征版本
            self.args.snr = self.args.test_snr
            test_dataset = get_datasets(self.args, names, labels)
            test_loader = DataLoader(test_dataset,
                                     batch_size=self.batch_size,
                                     num_workers=self.num_workers,
                                     collate_fn=test_dataset.collater,
                                     shuffle=False,
                                     pin_memory=True)
            test_loaders.append(test_loader)
        
        return train_loaders, eval_loaders, test_loaders
    
    
    # read (names, labels)
    def read_names_labels(self, label_path, data_type, debug=False):
        """
        读取某个 split 的样本名与标签，并做后处理（emo 映射）。

        npz 内部结构约定（字典）：
        - train_corpus / test1_corpus / test2_corpus
          - key: sample name
          - value: label dict（包含 'emo'）
        """
        names, labels = [], []
        assert data_type in ['train', 'test1', 'test2']
        if data_type == 'train': corpus = np.load(label_path, allow_pickle=True)['train_corpus'].tolist()
        if data_type == 'test1': corpus = np.load(label_path, allow_pickle=True)['test1_corpus'].tolist()
        if data_type == 'test2': corpus = np.load(label_path, allow_pickle=True)['test2_corpus'].tolist()
        for name in corpus:
            names.append(name)
            labels.append(corpus[name])
        # post process for labels
        for ii, label in enumerate(labels):
            # 统一离散情绪标签到 int id
            emo = emo2idx_mer[label['emo']]
            # val 字段不用于 MER2024 评测，这里保留占位值以兼容下游接口
            labels[ii] = {'emo': emo, 'val': -10}
        # for debug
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
    
    # 对于 MER 数据集，同时计算emo|val|overall三个指标 [不同test不一样]
    def calculate_results(self, emo_probs=[], emo_labels=[], val_preds=[], val_labels=[]):
        """
        离散分类评测：根据预测概率取 argmax 得到类别，计算 ACC 与 weighted F1（WF1）。

        参数约定：
        - emo_probs: ndarray [N, 6]
        - emo_labels: ndarray/list [N]
        """
        
        emo_preds = np.argmax(emo_probs, 1)
        emo_accuracy = accuracy_score(emo_labels, emo_preds)
        emo_fscore = f1_score(emo_labels, emo_preds, average='weighted')

        results = {
                    'emoprobs':  emo_probs,
                    'emolabels': emo_labels,
                    'emoacc':    emo_accuracy,
                    'emofscore': emo_fscore,
                    }
        outputs = f'f1:{emo_fscore:.4f}_acc:{emo_accuracy:.4f}'
        return results, outputs

