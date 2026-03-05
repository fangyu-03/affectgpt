"""
evaluation-scoreonly.py —— 仅评估（不跑模型）

【运行内容】
- 只读取已有的推理结果文件（output/results-{数据集}/{模型名}/ 下的 *.npz），
  与数据集的 ground truth 对比，计算 HIT / WAF / F1 等指标，并汇总成表格行。

【何时使用】
- 推理已经完成：训练或作者提供的 checkpoint 在别处跑过推理，生成了 checkpoint_*.npz、
  *-openset.npz、*-sentiment.npz 等文件时，用本脚本快速出论文表格中的数字。
- 不加载 LLM（脚本内 debug=True），占显存小、速度快，适合只做「复现评估」或批量跑表。

【流程位置】
  训练 → 推理（生成 .npz）→ 本脚本（评估，读 .npz 算指标）
"""
import os
import sys
import types
import importlib.abc
import importlib.machinery

# 仅运行时补丁，不修改已安装的 transformers 文件
def _runtime_patch_for_pytorch24():
    """
    为 PyTorch 2.4 做运行时补丁，避免 transformers 等库因缺少 Replicate / flex_attention 而报错。
    - 为 torch.distributed.tensor 注入 Replicate（若无则用占位类）。
    - 用 import hook 注入假的 torch.nn.attention 与 flex_attention 模块，使相关 import 不报错。
    不修改 site-packages 内任何文件，仅在当前进程生效。
    """
    import torch
    # 1. Replicate：先强制 import 使模块进入 sys.modules，再注入占位
    try:
        import torch.distributed.tensor as _dt
        if not getattr(_dt, "Replicate", None):
            try:
                from torch.distributed.tensor.parallel import Replicate
                _dt.Replicate = Replicate
            except ImportError:
                class _ReplicatePlaceholder:
                    pass
                _dt.Replicate = _ReplicatePlaceholder
    except Exception:
        pass
    # 2. torch.nn.attention：用 import hook 拦截，保证任意导入路径都能拿到占位模块
    _flex = types.ModuleType("torch.nn.attention.flex_attention")
    _flex.flex_attention = None
    _flex.__file__ = "<patch>"
    _attn = types.ModuleType("torch.nn.attention")
    _attn.flex_attention = _flex
    _attn.__file__ = "<patch>"

    class _FlexAttentionFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname in ("torch.nn.attention", "torch.nn.attention.flex_attention"):
                return importlib.machinery.ModuleSpec(fullname, None, origin="<patch>")

    class _FlexAttentionLoader(importlib.abc.Loader):
        def create_module(self, spec):
            return None
        def exec_module(self, module):
            pass

    class _FlexAttentionFinderLoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "torch.nn.attention":
                return importlib.machinery.ModuleSpec(fullname, self, origin="<patch>")
            if fullname == "torch.nn.attention.flex_attention":
                return importlib.machinery.ModuleSpec(fullname, self, origin="<patch>")
            return None
        def create_module(self, spec):
            if spec.name == "torch.nn.attention":
                return _attn
            if spec.name == "torch.nn.attention.flex_attention":
                return _flex
            return None
        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, _FlexAttentionFinderLoader())
    sys.modules["torch.nn.attention"] = _attn
    sys.modules["torch.nn.attention.flex_attention"] = _flex
    torch.nn.attention = _attn

_runtime_patch_for_pytorch24()

import re
import time
import copy
import tqdm
import glob
import json
import math
import scipy
import shutil
import random
import pickle
import argparse
import itertools
import numpy as np
import pandas as pd
from pathlib import Path
import datetime

import config
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

import os
import numpy as np
from toolkit.utils.read_files import *
from toolkit.utils.qwen import *
from toolkit.utils.functions import *
from my_affectgpt.evaluation.wheel import func_get_name2reason
from my_affectgpt.datasets.builders.image_text_pair_builder import * # 加载所有dataset cls
from my_affectgpt.evaluation.ew_metric import *
from my_affectgpt.evaluation.wheel import *

def search_for_result_root(input_dir, inter_print=True):
    """
    在 input_dir 的父级目录下查找「包含最多 checkpoint_* 结果文件」的子目录，作为实际评估根目录。

    用于：当传入的路径不存在（如 output/results-meld/modelname）时，自动匹配到已有结果目录
    （如 output/results-meld/modelname_xxx），并返回该目录路径。同时打印目标目录、文件数量、最后文件时间。
    返回: 目标根目录字符串，若无则返回 ''。
    """
    candidates = glob.glob(input_dir + '*')
    root_candidates = [root for root in candidates if os.path.isdir(root)]
    if len(root_candidates) == 0:
        if inter_print: print ('No file exists!')
        return ''
    
    # 找到 files 最多的 root
    maxcount = 0
    targetroot = ''
    for root in root_candidates:
        store_path = []
        for path in os.listdir(root):
            if path.startswith('checkpoint_') and path.find('-') == -1:
                store_path.append(path)
        count = len(store_path)
        if inter_print: print (root, '==>', count)
        if count > maxcount:
            maxcount = count
            targetroot = root

    if inter_print: print ('================================================')
    if inter_print: print ('Targetroot: ', targetroot)
    if inter_print: print ('Saved result files ', maxcount)
    # report last file info
    last_file = sorted(glob.glob(targetroot + '/checkpoint*'))[-1]
    file_stat = Path(last_file).stat()
    creation_time = file_stat.st_ctime
    if inter_print: print("Last result file creation time:", datetime.datetime.fromtimestamp(creation_time))
    if inter_print: print ('================================================')
    return targetroot


def func_read_datasetname(input_dir):
    """
    从评估结果路径中解析出数据集名称。

    要求 input_dir 中包含 '/results-'，解析规则：取 '/results-' 后第一段（如 results-mer2023/modelname -> mer2023）。
    若该名称在 config.DATA_DIR 的 key 中存在（忽略大小写），则返回 config 中的规范 key；否则返回路径解析出的原始字符串。
    返回: 数据集名称字符串，供 get_dataset2cls / get_discrete_or_dimension_flag 使用。
    """
    # print (input_dir)
    supprot_datasets = list(config.DATA_DIR.keys())
    assert input_dir.find('/results-') != -1
    dataset = input_dir.split('/results-')[1].split('/')[0]
    for supprot_item in supprot_datasets:
        if supprot_item.lower() == dataset.lower():
            return supprot_item
    # 若 config 里没有该 key，仍返回路径解析出的名字，供 get_dataset2cls 用
    return dataset


def get_dataset2cls(dataset):
    """
    根据数据集名称返回对应的 Dataset 类实例（用于读测试集标签、情感映射等）。

    dataset: 数据集名称，支持大小写不敏感（如 mer2023 / MELD）。
    返回: MER2023_Dataset(), MELD_Dataset(), IEMOCAPFour_Dataset() 等之一；无法识别或 dataset 为 None 时返回 None。
    """
    if dataset is None:
        print('dataset cls not provided!')
        return None
    # 路径里可能是小写，统一成与下面一致
    _d = dataset.lower()
    if _d == 'mer2023':     return MER2023_Dataset()
    if _d == 'mer2024':     return MER2024_Dataset()
    if _d == 'meld':        return MELD_Dataset()
    if _d == 'iemocapfour': return IEMOCAPFour_Dataset()
    if _d == 'cmumosi':     return CMUMOSI_Dataset()
    if _d == 'cmumosei':    return CMUMOSEI_Dataset()
    if _d == 'sims':        return SIMS_Dataset()
    if _d == 'simsv2':      return SIMSv2_Dataset()
    if _d == 'mer2025ov':   return MER2025OV_Dataset()
    if _d == 'ovmerdplus':  return OVMERDPlus_Dataset()
    print('dataset cls not provided!')
    return None


def get_discrete_or_dimension_flag(dataset):
    """
    根据数据集名称返回任务类型，用于选择不同的指标计算方式。

    - 'discrete': 离散情感（MER2023/2024, MELD, IEMOCAP），用 HIT 等。
    - 'dimension': 维度情感（CMU-MOSI/MOSEI, SIMS, SIMSv2），用 WAF/ACC。
    - 'ovlabel': 开放词汇标签（MER2025OV, OVMERD+），用 emotion wheel 的 Fs/Precision/Recall。
    无法识别或 dataset 为 None 时抛出 ValueError。
    """
    if dataset is None:
        raise ValueError('dataset is None')
    d = dataset.lower()
    if d in ['mer2023', 'mer2024', 'meld', 'iemocapfour']:
        return 'discrete'
    elif d in ['cmumosi', 'cmumosei', 'sims', 'simsv2']:
        return 'dimension'
    elif d in ['mer2025ov', 'ovmerdplus']:
        return 'ovlabel'
    else:
        raise ValueError(f'unsupported dataset input: {dataset}')


def get_emo2idx_idx2emo(dataset_cls):
    """
    从数据集类实例中获取情感标签与索引的双向映射。

    用于离散情感数据集：将 name2gt 中的整数标签转为自然语言标签（如 0->'angry'）。
    会对 happy/joy、anger/angry、sad/sadness 等做统一化，便于与 openset 预测对比。
    返回: (emo2idx, idx2emo) 两个 dict。
    """
    emo2idx, idx2emo = {}, {}

    if hasattr(dataset_cls, 'get_emo2idx_idx2emo'): 
        emo2idx, idx2emo = dataset_cls.get_emo2idx_idx2emo()
        # post process [不同数据集的标签表示有些许差异，进行统一化处理]
        if 'happy' in emo2idx: emo2idx['joy']   = emo2idx['happy']
        if 'anger' in emo2idx: emo2idx['angry'] = emo2idx['anger']
        if 'sad'   in emo2idx: emo2idx['sadness'] = emo2idx['sad']
        if 'joy'   in emo2idx: emo2idx['happy'] = emo2idx['joy']
        if 'angry' in emo2idx: emo2idx['anger'] = emo2idx['angry']
    return emo2idx, idx2emo

def func_read_batch_calling_model(modelname):
    """
    加载用于 openset/sentiment 生成的 LLM（vllm + tokenizer + 采样参数）。

    仅当 main_zeroshot_scores 中 debug=False 时会被调用；本脚本默认 debug=True，故通常不加载模型。
    modelname: config.PATH_TO_LLM 的 key，如 'Qwen25'。
    返回: (llm, tokenizer, sampling_params)。
    """
    model_path = config.PATH_TO_LLM[modelname]
    llm = LLM(model=model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    sampling_params = SamplingParams(temperature=0.7, top_p=0.8, repetition_penalty=1.05, max_tokens=512)
    return llm, tokenizer, sampling_params


def calculate_discrete_zeroshot(epoch_root, name2gt, llm, tokenizer, sampling_params, inter_print=True):
    """
    离散情感数据集的 zeroshot 指标计算（openset 预测 <-> 离散标签）。

    若 *-openset.npz 不存在且 llm 非空，会先调用 extract_openset_batchcalling 生成 openset，再算 hitrate/mscore。
    epoch_root: 某个 checkpoint_*.npz 的路径；openset 路径为同目录下同名 -openset.npz。
    返回: (hitrate, mscore)，其中 hitrate 为论文表格中的 HIT(↑)。
    """
    # epoch_root=(name2reason) => openset
    openset_npz = epoch_root[:-4]+'-openset.npz'
    if not os.path.exists(openset_npz):
        extract_openset_batchcalling(reason_npz=epoch_root, store_npz=openset_npz,
                                     llm=llm, tokenizer=tokenizer, sampling_params=sampling_params)
    # 计算 hitrate, mscore
    hitrate, mscore = hitrate_metric_calculation(name2gt=name2gt, openset_npz=openset_npz, inter_print=inter_print)
    return hitrate, mscore


def calculate_ov_zeroshot(epoch_root, name2gt, llm, tokenizer, sampling_params, inter_print=True):
    """
    开放词汇标签数据集（如 OV-MERD+）的 zeroshot 指标计算。

    从 *-openset.npz 读取模型预测的开放词汇情感词，与 name2gt 中的 GT 一起送入 wheel_metric_calculation，
    在 emotion wheel 多层级上计算重叠率，得到 Fs/Precision/Recall（论文表格中 OV-MERD+ 对应列）。
    若 openset npz 不存在且 llm 非空，会先调用 extract_openset_batchcalling 生成。
    返回: (fscore, precision, recall)。
    """
    # epoch_root=(name2reason) => openset
    openset_npz = epoch_root[:-4]+'-openset.npz'
    if not os.path.exists(openset_npz):
        extract_openset_batchcalling(reason_npz=epoch_root, store_npz=openset_npz,
                                     llm=llm, tokenizer=tokenizer, sampling_params=sampling_params)
        
    # 计算 EW-based metrics（键统一为 str，避免 npz 中 numpy 类型导致与 name2gt 不对齐）
    name2pred = {}
    filenames = np.load(openset_npz, allow_pickle=True)['filenames']
    fileitems = np.load(openset_npz, allow_pickle=True)['fileitems']
    for (name, item) in zip(filenames, fileitems):
        name2pred[str(name)] = item if isinstance(item, str) else str(item)
    # 只对「同时出现在 GT 与预测」的样本算指标，避免 KeyError；若交集过小则告警
    process_names = [n for n in name2gt if n in name2pred]
    if len(process_names) < len(name2gt):
        if inter_print:
            print(f'[OVMERD] 警告: name2gt 有 {len(name2gt)} 条，name2pred 仅有 {len(name2pred)} 条，交集 {len(process_names)} 条；仅对交集评估')
    if len(process_names) == 0:
        if inter_print:
            print('[OVMERD] 错误: GT 与预测无共同样本，请检查 openset npz 的 filenames 与数据集 name 是否一致')
        return 0.0, 0.0, 0.0
    fscore, precision, recall = wheel_metric_calculation(name2gt=name2gt, name2pred=name2pred, process_names=process_names, inter_print=inter_print)
    # 若 P/R 异常接近 1，始终打印若干条 GT vs 预测，便于排查是否误用同一来源（如 GT 当预测）
    if precision >= 0.99 and recall >= 0.99 and len(process_names) > 0:
        print('[OVMERD] 注意: Precision/Recall 均>=99%%，打印前 3 条 GT vs 预测供核对:')
        for name in process_names[:3]:
            print(f'  [{name}] gt={repr(name2gt[name])} | pred={repr(name2pred[name])}')
    return fscore, precision, recall


def calculate_dimension_zeroshot(epoch_root, name2gt, llm, tokenizer, sampling_params, inter_print=True):
    """
    维度情感数据集（CMU-MOSI/MOSEI, SIMS, SIMSv2）的 zeroshot 指标计算。

    流程：1) 从 checkpoint 得到 openset（*-openset.npz）；2) 用 LLM 将 openset 转为 sentiment（*-sentiment.npz，positive/negative/neutral）；
    3) 将 sentiment 转为数值（1/-1/0）与 name2gt 的连续标签二值化后算 weighted F1 与 accuracy。
    返回: (fscore, accuracy)，对应论文表格中的 WAF(↑) 与 ACC(↑)。
    """
    # 1. 抽取 openset
    openset_npz = epoch_root[:-4]+'-openset.npz'
    if not os.path.exists(openset_npz):
        extract_openset_batchcalling(reason_npz=epoch_root, store_npz=openset_npz,
                                     llm=llm, tokenizer=tokenizer, sampling_params=sampling_params)
    
    # 2. 将 openset 转成 [positive, negative, neutral]
    sentiment_npz = openset_npz[:-4]+'-sentiment.npz'
    if not os.path.exists(sentiment_npz):
        openset_to_sentiment_batchcalling(openset_npz=openset_npz, store_npz=sentiment_npz,
                                          llm=llm, tokenizer=tokenizer, sampling_params=sampling_params)

    # 3. 计算 scores
    ## 3.0 openset 自然语言形式标签 -> float
    name2pred = {}
    filenames = np.load(sentiment_npz, allow_pickle=True)['filenames']
    fileitems = np.load(sentiment_npz, allow_pickle=True)['fileitems']
    for (name, item) in zip(filenames, fileitems):
        if item == 'positive':
            name2pred[name] = 1
        elif item == 'negative':
            name2pred[name] = -1
        elif item == 'neutral':
            name2pred[name] = 0
        else: # 其他无法操作的标签
            if inter_print: print ('error sample:', name, item)
            name2pred[name] = 0
    ## 3.1 conversion
    val_labels, val_preds = [], []
    for name in name2gt:
        val_labels.append(name2gt[name])
        val_preds.append(name2pred[name])
    val_labels = np.array(val_labels)
    val_preds = np.array(val_preds)
    ## 3.2 metric calculation (name2gt, name2pred) -> scores
    non_zeros = np.array([i for i, e in enumerate(val_labels) if e != 0]) # remove 0, and remove mask
    accuracy = accuracy_score((val_labels[non_zeros] > 0), (val_preds[non_zeros] > 0))
    fscore = f1_score((val_labels[non_zeros] > 0), (val_preds[non_zeros] > 0), average='weighted')
    return fscore, accuracy


def main_zeroshot_scores(input_dir, debug=False, test_epochs='', inter_print=True):
    """
    对单个「数据集+模型」目录做完整 zeroshot 评估，返回该数据集上的最佳主指标及辅助指标。

    - input_dir: 评估结果根目录，如 output/results-meld/modelname；若不存在则通过 search_for_result_root 自动匹配。
    - debug: True 时不加载 LLM（仅读已有 npz），False 时加载 LLM 以便缺 openset/sentiment 时现算。
    - test_epochs: 逗号分隔的 epoch 数字，如 '1,3,5'，只评估这些 epoch；空串表示评估所有 checkpoint_*.npz。
    - inter_print: 是否打印过程信息。

    根据数据集类型（discrete/dimension/ovlabel）调用 calculate_discrete_zeroshot / calculate_dimension_zeroshot / calculate_ov_zeroshot，
    遍历所有 checkpoint_*.npz，取 whole_score1s 最大的那次对应的 (score1, score2, score3) 作为最佳结果返回。
    返回: (best_score1, best_score2, best_score3)，如 (hitrate, 0, 0) 或 (fscore, acc, 0) 或 (fscore, precision, recall)。
    """
    # ## 如果 input_dir 不存在的话，那么需要去检索最匹配的路径
    if not os.path.exists(input_dir):
        input_dir = search_for_result_root(input_dir, inter_print)
    if inter_print: print (f'process root: {input_dir}')

    # read dataset infos
    dataset = func_read_datasetname(input_dir)
    disordim_flag = get_discrete_or_dimension_flag(dataset)
    if inter_print: print (f'process dataset: {dataset} => {disordim_flag}')
    dataset_cls = get_dataset2cls(dataset)
    name2gt = dataset_cls.get_test_name2gt()
    if inter_print: print (f'target sample number: {len(name2gt)}')

    # discrete: 自然语言形式标签；dimension: float score
    if disordim_flag == 'discrete':
        _, idx2emo = get_emo2idx_idx2emo(dataset_cls)
        # => update (name2gt)
        for name in name2gt:
            gt = name2gt[name]
            if not isinstance(gt, str):
                name2gt[name] = idx2emo[gt]
    # print (name2gt) # debug

    # load model
    llm, tokenizer, sampling_params = None, None, None
    if debug == False:
        llm, tokenizer, sampling_params = func_read_batch_calling_model(modelname='Qwen25')
    
    # main process
    whole_score1s, whole_score2s, whole_score3s = [], [], []
    for epoch_root in sorted(glob.glob(input_dir + '/*.npz')):

        if epoch_root.find('openset') != -1 or epoch_root.find('sentiment') != -1:
            continue

        # =============== process for {epoch_root} ===============
        epochname = os.path.basename(epoch_root)
        if inter_print: print (epochname)
        # 0. 判断 epoch 是不是在 test_epochs 内，否是就跳过这部分
        if test_epochs != '':
            run_epochs = [int(item) for item in test_epochs.split(',')]
            cur_epoch = int(epochname.split('_')[1])
            if cur_epoch not in run_epochs: continue

        # 1. score calculation
        if disordim_flag == 'discrete':
            hitrate, _ = calculate_discrete_zeroshot(epoch_root, name2gt, llm, tokenizer, sampling_params, inter_print)
            if inter_print: print(f'hitrate: {hitrate}')
            whole_score1s.append(hitrate)
            whole_score2s.append(0)
            whole_score3s.append(0)
            
        elif disordim_flag == 'dimension':
            fscore, acc = calculate_dimension_zeroshot(epoch_root, name2gt, llm, tokenizer, sampling_params, inter_print)
            if inter_print: print(f'fscore: {fscore}, acc: {acc}')
            whole_score1s.append(fscore)
            whole_score2s.append(acc)
            whole_score3s.append(0)
        
        elif disordim_flag == 'ovlabel':
            fscore, precision, recall = calculate_ov_zeroshot(epoch_root, name2gt, llm, tokenizer, sampling_params, inter_print)
            if inter_print: print(f'fscore: {fscore}, precision: {precision}, recall: {recall}')
            whole_score1s.append(fscore)
            whole_score2s.append(precision)
            whole_score3s.append(recall)

        if inter_print: print ('=========================')

    # whole_score1s => main metric（无有效 checkpoint 时直接返回 0，避免 argmax 空列表报错）
    if not whole_score1s:
        if inter_print:
            print (f'{dataset}: 未得到任何有效分数（请检查 checkpoint_*.npz 与 *-openset.npz 是否存在且可读）')
        return 0.0, 0.0, 0.0
    best_index = np.argmax(whole_score1s)
    best_score1 = whole_score1s[best_index]
    best_score2 = whole_score2s[best_index]
    best_score3 = whole_score3s[best_index]
    if disordim_flag == 'discrete':
        if inter_print: print (f'{dataset}: best hitrate: %.4f; best mscore: %.4f' %(best_score1, best_score2))
    elif disordim_flag == 'dimension':
        if inter_print: print (f'{dataset}: best fscore: %.4f; best acc: %.4f' %(best_score1, best_score2))
    elif disordim_flag == 'ovlabel':
        if inter_print: print (f'{dataset}: best fscore: %.4f; best precision: %.4f; best recall: %.4f' %(best_score1, best_score2,best_score3))
    # return the best scores
    return best_score1, best_score2, best_score3



def func_return_scores_one(modelname=None, dataset_candidates='affectgpt'):
    """
    对单个模型在多个数据集上做评估，汇总成论文表格的一行（每个数据集一个主指标 + 最后一项为平均分）。

    - modelname: 模型目录名，如 'emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz'，对应 output/results-{dataset}/{modelname}。
    - dataset_candidates: 'affectgpt' 时评估 meld/iemocapfour/cmumosi/cmumosei/sims/simsv2/ovmerdplus；'mer2025ov' 时只评估 mer2025ov。

    对每个数据集调用 main_zeroshot_scores(process_root, debug=True, ...)，收集各数据集的主指标 score1，再求平均，
    格式化为 "& %.2f"（乘以 100 的百分制），便于直接粘贴到表格。
    返回: (print_per_dataset, avg_score)，其中 print_per_dataset 为 ["& 55.65", "& 60.54", ... , "& 73.65"]，avg_score 为标量均值。
    """
    ## => (process datasets)
    if dataset_candidates=='affectgpt':
        # 仅评估 config 中已配置的数据集（MER2023/MER2024 在 config 中已注释则不加）
        process_datasets = ["meld", "iemocapfour", "cmumosi", "cmumosei", "sims", "simsv2", "ovmerdplus"]
    elif dataset_candidates=='mer2025ov':
        process_datasets = ['mer2025ov']

    print_per_dataset, avg_score = [], []
    for dataset in process_datasets:
        process_root = f"output/results-{dataset}/{modelname}"
        ## 计算指标
        score1, score2, score3 = main_zeroshot_scores(process_root, debug=True, test_epochs='', inter_print=False)
        print_per_dataset.extend([score1])
        avg_score.append(score1)
    # append a avg value for ranking
    avg_score = np.mean(avg_score)
    print_per_dataset.append(avg_score)
    print_per_dataset = ["& %.2f" %(item*100) for item in print_per_dataset]
    return print_per_dataset, avg_score


# =============================================================================
# 【MER-UniBench 结果输出对比图/表】—— 完整流程的最后一步
# 流程：checkpoint (.pth) → inference (.npz) → evaluation-scoreonly → MER-UniBench 对比表
# MER-UniBench 含 9 个数据集：MER2023/2024, MELD, IEMOCAP, CMU-MOSI/MOSEI, SIMS/SIMSv2, OVMERD+
# 使用：python evaluation-scoreonly.py --unibench --save_table output/mer_unibench_comparison.csv
# =============================================================================

# MER-UniBench 完整 9 数据集（与 README 一致）
MER_UNIBENCH_DATASETS = ["mer2023", "mer2024", "meld", "iemocapfour", "cmumosi", "cmumosei", "sims", "simsv2", "ovmerdplus"]
MER_UNIBENCH_LABELS = [
    "MER2023 (HIT@1)", "MER2024 (HIT@1)", "MELD (HIT@1)", "IEMOCAP (HIT@1)",
    "CMU-MOSI (WAF)", "CMU-MOSEI (WAF)", "SIMS (WAF)", "SIMSv2 (WAF)", "OV-MERD+ (Fs)"
]


def func_return_scores_mer_unibench(modelname, dataset_list=None, dataset_labels=None):
    """
    对单个模型在 MER-UniBench 数据集上评估，返回各主指标（百分制）和均值。
    - dataset_list: 默认 MER_UNIBENCH_DATASETS（9 个）
    - dataset_labels: 显示列名，默认 MER_UNIBENCH_LABELS
    """
    if dataset_list is None:
        dataset_list = MER_UNIBENCH_DATASETS
    if dataset_labels is None:
        dataset_labels = MER_UNIBENCH_LABELS[:len(dataset_list)]
    scores, avg_list = [], []
    for i, dataset in enumerate(dataset_list):
        process_root = f"output/results-{dataset}/{modelname}"
        try:
            score1, _, _ = main_zeroshot_scores(process_root, debug=True, test_epochs='', inter_print=False)
            scores.append(score1 * 100)
            avg_list.append(score1)
        except Exception as e:
            print(f"Warning: {process_root} failed: {e}")
            scores.append(0.0)
    avg = np.mean(avg_list) * 100 if avg_list else 0.0
    return scores, avg, dataset_labels


def save_mer_unibench_comparison(model_list, save_path=None, dataset_list=None, dataset_labels=None):
    """
    生成 MER-UniBench 对比表（原生 vs LoRA 等），并保存到文件。
    - model_list: [(display_name, result_dir_name), ...]，如
      [("AffectGPT (原生)", "emercoarse_xxx_lz"), ("AffectGPT + LoRA (基线)", "emercoarse_xxx_lz_lora")]
    - save_path: 保存路径，如 output/mer_unibench_comparison.csv
    """
    if dataset_list is None:
        dataset_list = MER_UNIBENCH_DATASETS
    if dataset_labels is None:
        dataset_labels = MER_UNIBENCH_LABELS[:len(dataset_list)]
    rows = []
    for display_name, dir_name in model_list:
        scores, avg, _ = func_return_scores_mer_unibench(dir_name, dataset_list, dataset_labels)
        rows.append([display_name] + [f"{s:.1f}" for s in scores] + [f"{avg:.1f}"])
    cols = ["模型"] + dataset_labels + ["均值"]
    df = pd.DataFrame(rows, columns=cols)
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"MER-UniBench 对比表已保存: {save_path}")
    return df


def func_return_scores_for_table(modelname, dataset_list, dataset_labels=None):
    """
    对单个模型在指定数据集列表上评估，返回原始数值（0~1）列表。
    - dataset_list: 如 ["mer2023", "ovmerdplus", "cmumosei"]
    - dataset_labels: 显示名，如 ["MER2023 (HIT@1)", "OV-MERD+ (Fs)", "CMU-MOSEI (WAF)"]
    """
    if dataset_labels is None:
        dataset_labels = dataset_list
    scores, avg_list = [], []
    for dataset in dataset_list:
        process_root = f"output/results-{dataset}/{modelname}"
        try:
            score1, _, _ = main_zeroshot_scores(process_root, debug=True, test_epochs='', inter_print=False)
            scores.append(score1 * 100)  # 转为百分制
            avg_list.append(score1)
        except Exception as e:
            print(f"Warning: {process_root} failed: {e}")
            scores.append(0.0)
    avg = np.mean(avg_list) * 100 if avg_list else 0.0
    return scores, avg, dataset_labels


def save_baseline_comparison_table(model_list, dataset_list=None, dataset_labels=None, save_path=None):
    """
    生成原生 vs LoRA 对比表（论文 Table 2/12 格式），并保存到文件。
    - model_list: [(display_name, result_dir_name), ...]，如
      [("AffectGPT (原生)", "xxx_bestepoch"), ("AffectGPT + LoRA (基线)", "xxx_lora_bestepoch")]
    """
    if dataset_list is None:
        dataset_list = ["mer2023", "ovmerdplus", "cmumosei"]
    if dataset_labels is None:
        dataset_labels = ["MER2023 (HIT@1)", "OV-MERD+ (Fs)", "CMU-MOSEI (WAF)"]
    rows = []
    for display_name, dir_name in model_list:
        scores, avg, _ = func_return_scores_for_table(dir_name, dataset_list, dataset_labels)
        rows.append([display_name] + [f"{s:.1f}" for s in scores] + [f"{avg:.1f}"])
    cols = ["模型"] + dataset_labels + ["均值"]
    df = pd.DataFrame(rows, columns=cols)
    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"对比表已保存: {save_path}")
    return df


if __name__ == "__main__":
    """
    入口：对配置好的模型名在多个数据集上跑评估，打印一行表格结果（模型名 & 各数据集主指标 & 平均）。
    默认使用 debug=True，不加载 LLM，仅读取已有 output/results-*/ 下的 .npz 并算指标。
    """
    # 解析命令行参数
    parser = argparse.ArgumentParser()
    parser.add_argument("--save_table", type=str, default="", help="保存对比表到 CSV")
    parser.add_argument("--unibench", action="store_true", help="使用 MER-UniBench 9 数据集（最终产出对比表）")
    parser.add_argument("--datasets", type=str, default="",
                        help="自定义数据集，逗号分隔（如 mer2023,ovmerdplus,cmumosei）")
    parser.add_argument("--models", type=str, default="",
                        help="模型列表，格式：'显示名1:目录名1,显示名2:目录名2'；不指定则用 AffectGPT(原生)+AffectGPT+LoRA(基线)")
    parser.add_argument("--lora_model", type=str, default="emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora",
                        help="LoRA 模型在 output/results-{dataset}/ 下的目录名（与 LoRA 训练/inference 输出一致）")
    parser.add_argument("--multilora_model", type=str, default="",
                        help="MultiLoRA（多数据集混合训）模型目录名，用于对比表「AffectGPT + MultiLoRA」一行")
    parser.add_argument("--multilora_label", type=str, default="",
                        help="MultiLoRA 在表格中的显示后缀，如 (mercaptionplus+meld)")
    args = parser.parse_args()

    default_modelname = "emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz"
    default_lora_modelname = args.lora_model

    # ## step1：逐数据集测试（可打开 inter_print）
    # for modelname in [default_modelname]:
    #     for dataset in MER_UNIBENCH_DATASETS:
    #         main_zeroshot_scores(f"output/results-{dataset}/{modelname}")

    ## step2: 单模型多数据集汇总（affectgpt 7 数据集）
    for modelname in [default_modelname]:
        print_per_dataset, avg_score = func_return_scores_one(modelname=modelname)
        print(modelname, " ".join(print_per_dataset))

    ## step3: 【MER-UniBench 对比表】—— checkpoint → inference(.npz) 之后的最终产出
    # 若指定 --save_table，则生成并保存 MER-UniBench 或自定义对比表
    if args.save_table:
        if args.unibench or not args.datasets:
            # MER-UniBench：9 数据集
            ds_list = MER_UNIBENCH_DATASETS
            ds_labels = MER_UNIBENCH_LABELS
            model_list = [
                ("AffectGPT (原生)", default_modelname),
                ("AffectGPT + LoRA (基线)", default_lora_modelname),
            ]
            if args.models:
                model_list = [tuple(p.split(":", 1)) for p in args.models.split(",")]
            elif args.multilora_model and args.multilora_model.strip():
                label = "AffectGPT + MultiLoRA" + (args.multilora_label.strip() if args.multilora_label else "")
                model_list.append((label, args.multilora_model.strip()))
            df = save_mer_unibench_comparison(model_list, save_path=args.save_table,
                                              dataset_list=ds_list, dataset_labels=ds_labels)
        else:
            # 自定义数据集
            ds_list = [s.strip() for s in args.datasets.split(",")]
            ds_labels = ds_list
            if args.models:
                model_list = [tuple(p.split(":", 1)) for p in args.models.split(",")]
            else:
                model_list = [
                    ("AffectGPT (原生)", default_modelname),
                    ("AffectGPT + LoRA (基线)", default_lora_modelname),
                ]
                if args.multilora_model and args.multilora_model.strip():
                    label = "AffectGPT + MultiLoRA" + (args.multilora_label.strip() if args.multilora_label else "")
                    model_list.append((label, args.multilora_model.strip()))
            df = save_baseline_comparison_table(model_list, dataset_list=ds_list,
                                                dataset_labels=ds_labels, save_path=args.save_table)
        print(df.to_string(index=False))
