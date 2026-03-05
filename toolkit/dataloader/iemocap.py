"""
IEMOCAP 数据加载与评测封装（toolkit 体系）。

IEMOCAP 属于离散分类情绪识别任务（DIS），这里支持两种设置：
- `IEMOCAPFour`：4 类分类
- `IEMOCAPSix`：6 类分类

数据划分策略：
- 使用 `whole_corpus` 读取全部样本
- 按 session 做 5 折 leave-one-session-out（常见 IEMOCAP 评测协议）
  - session id 从样本名中解析（见 `split_indexes_using_session` 的实现假设）

接口：
- `get_loaders()` 返回多折的 train/eval loaders 列表；本实现不额外提供独立 test loader（返回空列表）
- `calculate_results()` 计算 ACC 与 weighted F1（WF1）
"""

import numpy as np
from torch.utils.data import DataLoader
from torch.utils.data.sampler import SubsetRandomSampler
from sklearn.metrics import f1_score, accuracy_score

from ..globals import *
from toolkit.data import get_datasets


class IEMOCAP:
    """IEMOCAP（4 类/6 类）dataloader 封装，采用按 session 的 5 折交叉验证。"""

    def __init__(self, args):
        self.args = args
        self.debug = args.debug
        self.num_folder = 5
        self.batch_size = args.batch_size
        self.num_workers = args.num_workers
        self.label_path = config.PATH_TO_LABEL[args.dataset]

        self.dataset = args.dataset
        assert self.dataset in ['IEMOCAPFour', 'IEMOCAPSix']

        # update args
        # DIS 任务：只做离散情绪分类头（output_dim1），不使用维度回归头（output_dim2=0）
        if self.dataset == 'IEMOCAPFour':
            args.output_dim1 = 4
            args.output_dim2 = 0
            args.metric_name = 'emo'
        elif self.dataset == 'IEMOCAPSix':
            args.output_dim1 = 6
            args.output_dim2 = 0
            args.metric_name = 'emo'

    def get_loaders(self):
        """
        构建 IEMOCAP 的 5 折 train/eval loaders（leave-one-session-out）。

        返回：
        - train_loaders: List[DataLoader]（长度=5）
        - eval_loaders:  List[DataLoader]（长度=5）
        - test_loaders:  []（本实现不单独提供 test split）
        """
        
        ################ train & eval (five-fold) ################
        self.names, self.labels = self.read_names_labels(self.label_path, debug=self.debug)
        train_eval_idxs = self.split_indexes_using_session()
        print (f'sample number {len(self.names)}')
        # 训练/验证可以分别读取不同 SNR 版本的特征（用于噪声鲁棒性或 domain shift 设置）
        self.args.snr = self.args.train_snr
        train_dataset = get_datasets(self.args, self.names, self.labels)
        self.args.snr = self.args.test_snr
        eval_dataset = get_datasets(self.args, self.names, self.labels)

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
            eval_loader = DataLoader(eval_dataset,
                                     batch_size=self.batch_size,
                                     sampler=SubsetRandomSampler(eval_idxs),
                                     num_workers=self.num_workers,
                                     collate_fn=eval_dataset.collater,
                                     pin_memory=True)
            train_loaders.append(train_loader)
            eval_loaders.append(eval_loader)

        return train_loaders, eval_loaders, []
    

    def read_names_labels(self, label_path, debug=False):
        """
        从 npz 标注文件读取 whole_corpus。

        npz 内部结构约定（字典）：
        - whole_corpus
          - key: sample name
          - value: label dict（至少包含 'emo' 与 'val'；DIS 任务主要使用 'emo'）
        """
        names, labels = [], []
        corpus = np.load(label_path, allow_pickle=True)['whole_corpus'].tolist()
        for name in corpus:
            names.append(name)
            labels.append(corpus[name])
        # for debug
        if debug: 
            names = names[:100]
            labels = labels[:100]
        return names, labels


    ## 生成 n-folder 交叉验证需要的index信息
    def split_indexes_using_session(self):
        """
        leave-one-session-out 生成折划分索引。

        解析假设：
        - 样本名 `vid` 的第 5 个字符（`vid[4]`）是 session 编号（'1'..'5'）
        - 将每个 session 作为一折的 eval，其余 session 作为 train
        """
        
        ## gain index for cross-validation
        session_to_idx = {}
        for idx, vid in enumerate(self.names):
            session = int(vid[4]) - 1
            if session not in session_to_idx: session_to_idx[session] = []
            session_to_idx[session].append(idx)
        assert len(session_to_idx) == self.num_folder, f'Must split into five folder'

        train_test_idxs = []
        for ii in range(self.num_folder): # ii in [0, 4]
            test_idxs = session_to_idx[ii]
            train_idxs = []
            for jj in range(self.num_folder):
                if jj != ii: train_idxs.extend(session_to_idx[jj])
            train_test_idxs.append([train_idxs, test_idxs])

        return train_test_idxs

    # IEMOCAP是计算标准的ACC, WF1的
    def calculate_results(self, emo_probs=[], emo_labels=[], val_preds=[], val_labels=[]):
        """
        离散分类评测：根据预测概率取 argmax 得到类别，计算 ACC 与 weighted F1（WF1）。

        参数约定：
        - emo_probs: ndarray [N, C]
        - emo_labels: ndarray/list [N]
        """
        
        emo_preds = np.argmax(emo_probs, 1)
        emo_accuracy = accuracy_score(emo_labels, emo_preds)
        emo_fscore = f1_score(emo_labels, emo_preds, average='weighted')

        results = {
                    'emoprobs':  emo_probs,
                    'emolabels': emo_labels,
                    'emoacc':    emo_accuracy,
                    'emofscore': emo_fscore
                    }
        outputs = f'f1:{emo_fscore:.4f}_acc:{emo_accuracy:.4f}'

        return results, outputs
    