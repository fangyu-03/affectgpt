"""
`toolkit.data`：数据集实现的统一入口（工厂/适配器）。

这个子包主要服务于传统 MER / 多模态分类器一类的训练代码（`toolkit/models/*`），
提供多种“数据形态”的 Dataset：
- **特征输入**（已离线抽取好的 multimodal features）：`Data_Feat`
- **多特征输入**（Top-N 特征/多路特征）：`Data_Feat_TOPN`
- **端到端输入**（直接从原始数据读取并在线处理）：`Data_E2E`
- **VideoMAE 预训练测试**：`Data_VIDEOMAE`

`get_datasets` 是一个薄封装：根据 `args.model` 选择具体 Dataset 类，
并将 `__len__ / __getitem__ / collater / get_featdim` 统一代理出去。
"""

from torch.utils.data import Dataset

from .feat_data import Data_Feat
from .feat_data_topn import Data_Feat_TOPN
from .e2e_data import Data_E2E
from .videomae_data import Data_VIDEOMAE

class get_datasets(Dataset):
    """
    Dataset 工厂 + 统一适配层。

    输入：
    - `args`: 需要包含 `args.model` 字段，用于选择对应的数据集实现
    - `names`: 样本名列表（通常用于定位特征文件或原始数据）
    - `labels`: 标签数组/列表（与 names 对齐）

    输出：
    - 返回值/批处理格式由被选中的 `Data_*` 类决定；本类只负责路由与接口转发。
    """

    def __init__(self, args, names, labels):

        MODEL_DATASET_MAP = {
            
            # 解析离线特征（大多数传统多模态方法走这条线）
            'attention': Data_Feat,
            'lf_dnn': Data_Feat,
            'lmf': Data_Feat,
            'misa': Data_Feat,
            'mmim': Data_Feat,
            'tfn': Data_Feat,
            'mfn': Data_Feat,
            'graph_mfn': Data_Feat,
            'ef_lstm': Data_Feat, 
            'mfm': Data_Feat,
            'mctn': Data_Feat,
            'mult': Data_Feat,

            # 解析原始数据（端到端读取/处理）
            'e2e_model': Data_E2E,
            
            # 测试/对齐预训练模型的数据格式（如 VideoMAE）
            'videomae_pretrain': Data_VIDEOMAE, 

            # 兼容多特征输入（例如 Top-N 特征拼接/选择）
            'attention_topn': Data_Feat_TOPN,
        }

        # 若 args.model 不在映射中会抛 KeyError：通常意味着“模型名与数据管线不匹配或拼写错误”
        self.dataset_class = MODEL_DATASET_MAP[args.model]
        self.dataset = self.dataset_class(args, names, labels)

    def __len__(self):
        """委托给具体 Dataset 的长度实现。"""
        return self.dataset.__len__()

    def __getitem__(self, index):
        """委托给具体 Dataset 的取样实现。"""
        return self.dataset.__getitem__(index)

    def collater(self, instances):
        """委托给具体 Dataset 的 batch collate 实现。"""
        return self.dataset.collater(instances)
         
    def get_featdim(self):
        """返回特征维度（仅对特征类数据集有意义；端到端数据集可按实现决定返回什么）。"""
        return self.dataset.get_featdim()