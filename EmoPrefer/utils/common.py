
"""
EmoPrefer 通用工具函数（utils.common）。

该文件提供三类在 EmoPrefer 实验中复用的通用逻辑：
1) **batch 切分**：将样本列表按指定 split 数或 batchsize 切分成若干批
2) **模型输出后处理**：
   - preference 任务：将模型自由文本输出规范化为 {'a1','a2','same'}
   - matching 任务：将输出规范化为 {Yes->1, No->0}
3) **指标计算**：对 preference 任务计算 weighted-F1 与 accuracy（两分类/三分类两种口径）

注意：
- 该文件会在后处理阶段打印每条响应（便于排查），属于实验脚本风格。
- 所有逻辑保持原样，这里仅添加注释与 docstring。
"""

import math
import numpy as np
from sklearn.metrics import f1_score, accuracy_score


def split_list_into_batch(items, split_num=None, batchsize=None):
    """
    将 `items` 切分为若干 batch（返回一个 batch 列表）。

    传参方式（二选一）：
    - 指定 `batchsize`：按 batchsize 推导 split_num（向上取整）
    - 指定 `split_num`：直接切成 split_num 份（每份大小近似相等）

    返回：
    - batches: List[batch]，其中 batch 是原序列的切片（不会做随机打乱）

    备注：
    - 实现采用 `each_split = ceil(len(items)/split_num)`，因此最后一个 batch 可能更小。
    - `items` 可以是 list 或 numpy array；此函数按切片语义工作。
    """
    
    assert (split_num is not None) or (batchsize is not None)

    if split_num is None:
        split_num = math.ceil(len(items)/batchsize)

    # split infos into subset
    batches = []
    # items = np.array(items)
    each_split = math.ceil(len(items)/split_num)
    for ii in range(split_num):
        batch = items[ii*each_split:(ii+1)*each_split]
        if len(batch)!=0: 
            batches.append(batch)

    return batches

def func_label_distribution(labels):
    """
    统计标签分布（计数）。

    参数：
    - labels: 可迭代对象（list[str]/list[int] 等）

    返回：
    - dict[label, int]：每个 label 出现次数
    """
    label2count = {}
    for label in labels:
        if label not in label2count:
            label2count[label] = 0
        label2count[label] += 1
    return label2count

# 目标：通过这个处理后，输出结果只会包含 [a1, a2, same] 三种情况
def func_postprocess_preference(whole_response):
    """
    preference 任务输出后处理：把模型输出规范化为 {'a1','a2','same'}。

    规则（按优先级）：
    - 若 response 以 'a1'/'a2'/'same' 开头：直接判为对应标签
    - 否则若 response 中包含这些关键词：取最先出现的一个（最小 index）
    - 否则：无法判断时默认返回 'same'

    参数：
    - whole_response: List[str]，模型的原始输出文本列表

    返回：
    - pred_labels: List[str]，与输入等长的规范化标签列表
    """
    pred_labels = []
    for ii, response in enumerate(whole_response):
        print (len(pred_labels), ' => ', response)
        response = response.lower()
        if response.startswith('a1'):
            pred_labels.append('a1')
        elif response.startswith('a2'):
            pred_labels.append('a2')
        elif response.startswith('same'):
            pred_labels.append('same')
        elif response.find('a1') != -1 or response.find('a2') != -1 or response.find('same') != -1:
            keys  = ['a1', 'a2', 'same']
            poses = [response.find('a1'), response.find('a2'), response.find('same')]
            poses = [10000 if item == -1 else item for item in poses]
            pred_labels.append(keys[np.argmin(poses)])
        else: # 其他无法判断的情况
            pred_labels.append('same')
    return pred_labels

def func_postprocess_matching(whole_response):
    """
    matching 任务输出后处理：把模型输出规范化为 {Yes->1, No->0}。

    约定：
    - 每条 response 必须以 'Yes' 或 'No' 开头（大小写敏感），否则直接 assert 失败。
    """
    pred_labels = []
    for ii, response in enumerate(whole_response):
        print (len(pred_labels), ' => ', response)
        # print (len(pred_labels), text[ii], ' => ', response)
        assert response.startswith('Yes') or response.startswith('No')
        if response.startswith('Yes'):
            pred_labels.append(1)
        else:
            pred_labels.append(0)
    return pred_labels


def func_three_class_preference_metric(result_npz=None, gt_labels=None, pred_labels=None):
    """
    三分类 preference 指标：在 {'a1','a2','same'} 上计算 weighted-F1 与 accuracy。

    输入方式：
    - 直接传 `gt_labels/pred_labels`（list[str]）
    - 或传 `result_npz`，从其中读取 `gt_labels` 与 `pred_labels`
    """
    label2idx = {
        'a1': 0,
        'a2': 1,
        'same': 2,
    }
    if result_npz is not None:
        gt_labels   = np.load(result_npz, allow_pickle=True)['gt_labels'].tolist()
        pred_labels = np.load(result_npz, allow_pickle=True)['pred_labels'].tolist()

    # score calculation
    gt_labels   = [label2idx[label] for label in gt_labels]
    pred_labels = [label2idx[label] for label in pred_labels]
    fscore   = f1_score(gt_labels, pred_labels, average='weighted')
    accuracy = accuracy_score(gt_labels, pred_labels)
    return fscore, accuracy


# result_npz 会把 (gt, pred) 两部分内容存下来，真聪明呀
def func_two_class_preference_metric(result_npz=None, gt_labels=None, pred_labels=None):
    """
    二分类 preference 指标：忽略 GT 为 'same' 的样本，在 {'a1','a2'} 上计算 weighted-F1 与 accuracy。

    关键约定：
    - **过滤**：GT=='same' 的样本被直接跳过，不参与指标计算。
    - **折叠**：若预测为 'same'，会被强制映射为 'a1'（避免出现未知类别）。
      这会影响指标含义，但保持与原实验口径一致。
    """
    label2idx = {
        'a1': 0,
        'a2': 1,
    } 
    if result_npz is not None:
        gt_labels   = np.load(result_npz, allow_pickle=True)['gt_labels'].tolist()
        pred_labels = np.load(result_npz, allow_pickle=True)['pred_labels'].tolist()

    # score calculation
    gt_labels_new, pred_labels_new = [], []
    for (gt_label, pred_label) in zip(gt_labels, pred_labels):
        if gt_label == 'same': continue
        if pred_label == 'same': pred_label = 'a1'
        gt_labels_new.append(label2idx[gt_label])
        pred_labels_new.append(label2idx[pred_label])
    fscore   = f1_score(gt_labels_new, pred_labels_new, average='weighted')
    accuracy = accuracy_score(gt_labels_new, pred_labels_new)
    return fscore, accuracy


def func_preference_metric(result_npz=None, gt_labels=None, pred_labels=None, metric='twoclass'):
    """
    preference 任务指标统一入口。

    参数：
    - metric: 'twoclass' 或 'threeclass'

    返回：
    - (fscore, accuracy)
    """
    if metric == 'twoclass':
        fscore, accuracy = func_two_class_preference_metric(result_npz, gt_labels, pred_labels)
    elif metric == 'threeclass':
        fscore, accuracy = func_three_class_preference_metric(result_npz, gt_labels, pred_labels)
    else:
        raise ValueError(f"{metric} must in [twoclass, threeclass]")
    return fscore, accuracy
