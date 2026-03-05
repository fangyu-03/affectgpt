"""
EmoPrefer 工具函数集合（toolkit.utils）。

该文件目前主要提供与“投票/一致性”相关的轻量工具：
- **标签分布统计**：统计每个 label 的出现次数
- **多数投票（majority vote）**：对多次预测结果进行投票融合
- **列表一致性**：判断两列表是否完全相同，以及相同元素比例

注意：
- 文件顶部包含较多通用依赖导入，其中一部分在本文件当前版本中未直接使用；
  这通常是为了与同目录其它脚本保持一致/便于复制粘贴复用。此处仅添加注释，不改动导入与逻辑。
"""

import os
import re
import cv2
import copy
import math
import tqdm
import glob
import shutil
import random
import argparse
import itertools
import torchaudio

from PIL import Image
from sklearn.metrics import confusion_matrix

import torch
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import multiprocessing


def func_label_distribution(labels):
    """
    统计标签分布（计数）。

    参数：
    - labels: 可迭代对象（例如 list[str] / list[int]）

    返回：
    - label2count: dict[label, int]，每个 label 出现次数
    """
    label2count = {}
    for label in labels:
        if label not in label2count:
            label2count[label] = 0
        label2count[label] += 1
    return label2count

def func_majoremo_majorcount(labels):
    """
    计算一组标签中的“多数类”及其票数。

    返回：
    - (maxcount, label): 最大计数与对应标签

    重要细节：
    - 若出现并列最大票数（tie），此实现会返回**最先达到该计数的标签**，
      具体取决于 `func_label_distribution` 构建 dict 时的插入顺序（与输入 labels 的遍历顺序相关）。
    """
    label2count = func_label_distribution(labels)
    maxcount = max([label2count[label] for label in label2count])

    for label in label2count:
        if label2count[label] == maxcount:
            return maxcount, label

def func_majority_vote(whole_preds):
    """
    对多次预测结果进行多数投票融合（按样本维度投票）。

    期望输入形状：
    - whole_preds: list/array，形状近似为 [num_runs, num_samples]
      例如：多次重复推理得到的 top1 预测列表集合。

    返回：
    - voted_preds: list，长度为 num_samples，每个样本的投票结果（label）

    备注：
    - 函数内部也计算了每个样本的 maxcount（merge_maxcounts），但当前版本未返回该信息；
      这里保持原逻辑不变，仅做注释说明。
    """
    voted_preds = []
    merge_maxcounts = []
    whole_preds = np.array(whole_preds)

    for sample_idx in range(len(whole_preds[0])):
        # 取出所有 run 对该 sample 的预测标签，做多数投票
        sample_preds = whole_preds[:, sample_idx]
        maxcount, label = func_majoremo_majorcount(sample_preds)
        voted_preds.append(label)
        merge_maxcounts.append(maxcount)
    return voted_preds

def func_whether_two_list_are_same(list1, list2):
    """
    判断两个列表是否完全一致（长度相同且逐元素相等）。

    返回：
    - True/False
    """
    if len(list1) != len(list2):
        return False

    for ii in range(len(list1)):
        if list1[ii] != list2[ii]:
            return False
    
    return True

def func_two_list_same_precentage(list1, list2):
    """
    计算两个等长列表逐元素相等的比例（0~1）。

    参数：
    - list1, list2: 等长序列

    返回：
    - same_precentage: float，一致比例（注意：函数名里 precentage 为历史拼写，保持不改）
    """
    if len(list1) != len(list2):
        raise ValueError("two lists must be in the same length")

    same_counts = 0
    for ii in range(len(list1)):
        if list1[ii] == list2[ii]:
            same_counts += 1
    same_precentage = same_counts / len(list1)
    return same_precentage

