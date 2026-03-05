"""
`toolkit.dataloader`：传统（toolkit 体系）训练/评测的数据加载入口。

这个子包与 `toolkit/data/*`（Dataset 形态：离线特征 / E2E / VideoMAE）配套，
负责按数据集名称构建 DataLoader，并提供统一的 `get_loaders()` / `calculate_results()` 接口。

两类“跨库评测”场景：
- **DIM_DATASET**：维度/情感极性类任务（如 MOSI/MOSEI/SIMS），常见输出是连续值/极性
- **DIS_DATASET**：离散类别情绪识别任务（如 IEMOCAP/MER/MELD），常见输出是分类概率/标签

`get_dataloaders` 是一个路由器：
- 若 `args.train_dataset is None`：按 `args.dataset` 走“单库”loader
- 否则：按 DIM/DIS 分组走 `CROSSDIM` / `CROSSDIS`（跨库训练/测试）
"""

from .iemocap import IEMOCAP
from .cmudata import CMUDATA
from .mer2023 import MER2023
from .mer2023_unlabel import MER2023_UNLABEL
from .mer2024 import MER2024
from .sims import SIMS
from .meld import MELD
from .simsv2 import SIMSv2
from .crossdim import CROSSDIM
from .crossdis import CROSSDIS

# 维度/情感分析类数据集（同一组内可做 cross-domain 训练/测试）
DIM_DATASET = ['CMUMOSI', 'CMUMOSEI', 'SIMS', 'SIMSv2']
# 离散分类情绪识别类数据集（同一组内可做 cross-domain 训练/测试）
DIS_DATASET = ['IEMOCAPFour', 'IEMOCAPSix', 'MER2023', 'MELD']

class get_dataloaders:
    """
    DataLoader 工厂 / 路由器：根据 `args` 选择具体的数据集 loader。

    约定：
    - 单库：`args.dataset` 指定要跑的数据集
    - 跨库：`args.train_dataset` 与 `args.test_dataset` 指定训练/测试域，分别落在 DIM_DATASET 或 DIS_DATASET
    """

    def __init__(self, args):

        if args.train_dataset is None:
            DATALOADER_MAP = {
                
                # 离散分类任务（同一个类可覆盖四类/六类设置）
                'IEMOCAPFour': IEMOCAP,
                'IEMOCAPSix':  IEMOCAP,
                # 维度/情感分析任务
                'CMUMOSI':     CMUDATA,
                'CMUMOSEI':    CMUDATA,
                # MER 数据集（含无标注版本，用于半监督/自训练）
                'MER2023':     MER2023,
                'MER2023_UNLABEL': MER2023_UNLABEL,
                'MER2024':     MER2024,
                # 中文情感分析
                'SIMS': SIMS,
                'SIMSv2': SIMSv2,
                # 对话情绪识别
                'MELD': MELD,
            }
            # 若 args.dataset 不在映射中会抛 KeyError：通常意味着数据集名拼写错误或该 loader 未实现
            self.dataloader = DATALOADER_MAP[args.dataset](args)
        elif args.train_dataset in DIM_DATASET:
            assert args.test_dataset in DIM_DATASET
            self.dataloader = CROSSDIM(args)
        elif args.train_dataset in DIS_DATASET:
            assert args.test_dataset in DIS_DATASET
            self.dataloader = CROSSDIS(args)

    def get_loaders(self):
        """返回 (train_loader, valid_loader, test_loader) 或具体 loader 约定的 loaders 结构。"""
        return self.dataloader.get_loaders()
    
    def calculate_results(self, emo_probs=[], emo_labels=[], val_preds=[], val_labels=[]):
        """委托给具体 loader 的结果统计/指标计算函数。"""
        return self.dataloader.calculate_results(emo_probs, emo_labels, val_preds, val_labels)
    
