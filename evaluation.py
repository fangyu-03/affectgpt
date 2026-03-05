"""
evaluation.py —— 推理 + 评估（可按需加载模型）

【运行内容】
- 遍历 output/results-{数据集}/{模型名}/ 下的 checkpoint_*.npz；
- 若已有 *-openset.npz / *-sentiment.npz：直接读文件算指标（与 evaluation-scoreonly 行为一致）；
- 若缺少上述文件且 debug=False：会加载 LLM（vllm 或 HuggingFace），对 checkpoint 中的
  fileitems 做 batch_generate，生成 openset/sentiment 再算指标（即「边推理边评估」）。

【何时使用】
- 推理尚未完全做完：还没有 *-openset.npz 或 *-sentiment.npz 时，用本脚本并设 debug=False，
  可一条命令完成「补推理 + 算分」。
- Windows 或未装 vllm 时：本脚本在非 Linux 或无 vllm 时自动回退到 HuggingFace generate（Windows 兼容版）。

【流程位置】
  训练 → [本脚本 debug=False 时可兼做推理并写 .npz] → 评估（读 .npz 算指标）
"""
# evaluation.py  (Windows 兼容版)
import os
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
import torch
import config
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

# --------------- 平台自适应 --------------- #
USE_VLLM = False
if os.name != 'nt':  # Linux
    try:
        from vllm import LLM, SamplingParams

        USE_VLLM = True
    except ImportError:
        pass

from toolkit.utils.read_files import *
from toolkit.utils.qwen import *
from toolkit.utils.functions import *
from my_affectgpt.evaluation.wheel import func_get_name2reason
from my_affectgpt.datasets.builders.image_text_pair_builder import *
from my_affectgpt.evaluation.ew_metric import *
from my_affectgpt.evaluation.wheel import *


def search_for_result_root(input_dir, inter_print=True):
    candidates = glob.glob(input_dir + '*')
    root_candidates = [root for root in candidates if os.path.isdir(root)]
    if len(root_candidates) == 0:
        if inter_print: print('No file exists!')
        return ''
    maxcount = 0
    targetroot = ''
    for root in root_candidates:
        store_path = []
        for path in os.listdir(root):
            if path.startswith('checkpoint_') and path.find('-') == -1:
                store_path.append(path)
        count = len(store_path)
        if inter_print: print(root, '==>', count)
        if count > maxcount:
            maxcount = count
            targetroot = root
    if inter_print: print('================================================')
    if inter_print: print('Targetroot: ', targetroot)
    if inter_print: print('Saved result files ', maxcount)
    last_file = sorted(glob.glob(targetroot + '/checkpoint*'))[-1]
    file_stat = Path(last_file).stat()
    creation_time = file_stat.st_ctime
    if inter_print: print("Last result file creation time:", datetime.datetime.fromtimestamp(creation_time))
    if inter_print: print('================================================')
    return targetroot


def func_read_datasetname(input_dir):
    supprot_datasets = list(config.DATA_DIR.keys())
    # 过滤掉不支持的数据集
    supprot_datasets = [d for d in supprot_datasets if d not in ['MER2023', 'MER2024']]

    # 统一用正斜杠再 split
    input_dir = input_dir.replace('\\', '/')
    parts = input_dir.split('/results-')
    if len(parts) < 2:
        raise ValueError(f'路径中未检测到 "/results-" 关键字: {input_dir}')
    dataset = parts[1].split('/')[0]
    for supprot_item in supprot_datasets:
        if supprot_item.lower() == dataset.lower():
            return supprot_item
    raise ValueError(f'无法识别的数据集: {dataset}（来自路径 {input_dir}）')


def get_dataset2cls(dataset):
    # 移除MER2023和MER2024的支持
    if dataset == 'MELD':        return MELD_Dataset()
    if dataset == 'IEMOCAPFour': return IEMOCAPFour_Dataset()
    if dataset == 'CMUMOSI':     return CMUMOSI_Dataset()
    if dataset == 'CMUMOSEI':    return CMUMOSEI_Dataset()
    if dataset == 'SIMS':        return SIMS_Dataset()
    if dataset == 'SIMSv2':      return SIMSv2_Dataset()
    if dataset == 'MER2025OV':   return MER2025OV_Dataset()
    if dataset == 'OVMERDPlus':  return OVMERDPlus_Dataset()
    print(f'不支持的数据集: {dataset}')
    return None


def get_discrete_or_dimension_flag(dataset):
    # 移除MER2023和MER2024的判断
    if dataset in ['MELD', 'IEMOCAPFour']:
        return 'discrete'
    elif dataset in ['CMUMOSI', 'CMUMOSEI', 'SIMS', 'SIMSv2']:
        return 'dimension'
    elif dataset in ['MER2025OV', 'OVMERDPlus']:
        return 'ovlabel'
    else:
        ValueError(f'不支持的数据集: {dataset}')


def get_emo2idx_idx2emo(dataset_cls):
    emo2idx, idx2emo = {}, {}
    if hasattr(dataset_cls, 'get_emo2idx_idx2emo'):
        emo2idx, idx2emo = dataset_cls.get_emo2idx_idx2emo()
        if 'happy' in emo2idx: emo2idx['joy'] = emo2idx['happy']
        if 'anger' in emo2idx: emo2idx['angry'] = emo2idx['anger']
        if 'sad' in emo2idx: emo2idx['sadness'] = emo2idx['sad']
        if 'joy' in emo2idx: emo2idx['happy'] = emo2idx['joy']
        if 'angry' in emo2idx: emo2idx['anger'] = emo2idx['angry']
    return emo2idx, idx2emo


# --------------- 模型加载 --------------- #
def func_read_batch_calling_model(modelname):
    model_path = config.PATH_TO_LLM[modelname]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    if USE_VLLM:
        llm = LLM(model=model_path)
        sampling_params = SamplingParams(temperature=0.7, top_p=0.8, repetition_penalty=1.05, max_tokens=512)
    else:
        # Windows 回退 HF
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        llm = model
        sampling_params = GenerationConfig(
            do_sample=True,
            temperature=0.7,
            top_p=0.8,
            repetition_penalty=1.05,
            max_new_tokens=512,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
    return llm, tokenizer, sampling_params


# --------------- 推理封装 --------------- #
def batch_generate(prompts, llm, tokenizer, sampling_params):
    if USE_VLLM:
        outputs = llm.generate(prompts, sampling_params)
        return [out.outputs[0].text for out in outputs]
    else:
        results = []
        model = llm
        for p in tqdm.tqdm(prompts, desc="HF generate"):
            inputs = tokenizer(p, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(
                    **inputs,
                    generation_config=sampling_params,
                )
            new_tokens = gen[0][inputs.input_ids.shape[-1]:]
            results.append(tokenizer.decode(new_tokens, skip_special_tokens=True))
        return results


## similarity score for: openset <-> discrete
def calculate_discrete_zeroshot(epoch_root, name2gt, llm, tokenizer, sampling_params, inter_print=True):
    openset_npz = epoch_root[:-4] + '-openset.npz'
    if not os.path.exists(openset_npz):
        prompts = np.load(epoch_root, allow_pickle=True)['fileitems']
        filenames = np.load(epoch_root, allow_pickle=True)['filenames']
        preds = batch_generate(prompts, llm, tokenizer, sampling_params)
        np.savez(openset_npz, filenames=filenames, fileitems=preds)
    hitrate, mscore = hitrate_metric_calculation(name2gt=name2gt, openset_npz=openset_npz, inter_print=inter_print)
    return hitrate, mscore


## similarity score for: openset -> sentiment <-> sentiment
def calculate_dimension_zeroshot(epoch_root, name2gt, llm, tokenizer, sampling_params, inter_print=True):
    openset_npz = epoch_root[:-4] + '-openset.npz'
    if not os.path.exists(openset_npz):
        prompts = np.load(epoch_root, allow_pickle=True)['fileitems']
        filenames = np.load(epoch_root, allow_pickle=True)['filenames']
        preds = batch_generate(prompts, llm, tokenizer, sampling_params)
        np.savez(openset_npz, filenames=filenames, fileitems=preds)

    sentiment_npz = openset_npz[:-4] + '-sentiment.npz'
    if not os.path.exists(sentiment_npz):
        openset_items = np.load(openset_npz, allow_pickle=True)['fileitems']
        sentiment_prompts = [f"Judge sentiment: {it}" for it in openset_items]
        sentiment_preds = batch_generate(sentiment_prompts, llm, tokenizer, sampling_params)
        np.savez(sentiment_npz,
                 filenames=np.load(openset_npz, allow_pickle=True)['filenames'],
                 fileitems=sentiment_preds)

    # 计算 scores
    name2pred = {}
    filenames = np.load(sentiment_npz, allow_pickle=True)['filenames']
    fileitems = np.load(sentiment_npz, allow_pickle=True)['fileitems']
    for name, item in zip(filenames, fileitems):
        item = item.lower()
        if 'positive' in item:
            name2pred[name] = 1
        elif 'negative' in item:
            name2pred[name] = -1
        else:
            name2pred[name] = 0

    val_labels, val_preds = [], []
    for name in name2gt:
        val_labels.append(name2gt[name])
        val_preds.append(name2pred[name])
    val_labels = np.array(val_labels)
    val_preds = np.array(val_preds)
    non_zeros = np.array([i for i, e in enumerate(val_labels) if e != 0])
    from sklearn.metrics import accuracy_score, f1_score
    accuracy = accuracy_score((val_labels[non_zeros] > 0), (val_preds[non_zeros] > 0))
    fscore = f1_score((val_labels[non_zeros] > 0), (val_preds[non_zeros] > 0), average='weighted')
    return fscore, accuracy


## open-vocabulary label
def calculate_ov_zeroshot(epoch_root, name2gt, llm, tokenizer, sampling_params, inter_print=True):
    openset_npz = epoch_root[:-4] + '-openset.npz'
    if not os.path.exists(openset_npz):
        prompts = np.load(epoch_root, allow_pickle=True)['fileitems']
        filenames = np.load(epoch_root, allow_pickle=True)['filenames']
        preds = batch_generate(prompts, llm, tokenizer, sampling_params)
        np.savez(openset_npz, filenames=filenames, fileitems=preds)

    name2pred = {}
    filenames = np.load(openset_npz, allow_pickle=True)['filenames']
    fileitems = np.load(openset_npz, allow_pickle=True)['fileitems']
    for name, item in zip(filenames, fileitems):
        name2pred[name] = item
    from my_affectgpt.evaluation.wheel import wheel_metric_calculation
    fscore, precision, recall = wheel_metric_calculation(name2gt=name2gt, name2pred=name2pred, inter_print=inter_print)
    return fscore, precision, recall


def main_zeroshot_scores(input_dir, debug=False, test_epochs='', inter_print=True):
    if not os.path.exists(input_dir):
        input_dir = search_for_result_root(input_dir, inter_print)
    if inter_print: print(f'process root: {input_dir}')

    dataset = func_read_datasetname(input_dir)
    disordim_flag = get_discrete_or_dimension_flag(dataset)
    if inter_print: print(f'process dataset: {dataset} => {disordim_flag}')
    dataset_cls = get_dataset2cls(dataset)
    if dataset_cls is None:
        if inter_print: print(f'跳过不支持的数据集: {dataset}')
        return 0, 0, 0

    name2gt = dataset_cls.get_test_name2gt()
    if inter_print: print(f'target sample number: {len(name2gt)}')

    if disordim_flag == 'discrete':
        _, idx2emo = get_emo2idx_idx2emo(dataset_cls)
        for name in name2gt:
            gt = name2gt[name]
            if not isinstance(gt, str):
                name2gt[name] = idx2emo[gt]

    llm, tokenizer, sampling_params = None, None, None
    if not debug:
        llm, tokenizer, sampling_params = func_read_batch_calling_model(modelname='Qwen25')

    whole_score1s, whole_score2s, whole_score3s = [], [], []
    for epoch_root in sorted(glob.glob(input_dir + '/*.npz')):
        if epoch_root.find('openset') != -1 or epoch_root.find('sentiment') != -1:
            continue
        epochname = os.path.basename(epoch_root)
        if inter_print: print(epochname)
        if test_epochs != '':
            run_epochs = [int(item) for item in test_epochs.split(',')]
            cur_epoch = int(epochname.split('_')[1])
            if cur_epoch not in run_epochs: continue

        if disordim_flag == 'discrete':
            hitrate, _ = calculate_discrete_zeroshot(epoch_root, name2gt, llm, tokenizer, sampling_params, inter_print)
            if inter_print: print(f'hitrate: {hitrate}')
            whole_score1s.append(hitrate)
            whole_score2s.append(0)
            whole_score3s.append(0)
        elif disordim_flag == 'dimension':
            fscore, acc = calculate_dimension_zeroshot(epoch_root, name2gt, llm, tokenizer, sampling_params,
                                                       inter_print)
            if inter_print: print(f'fscore: {fscore}, acc: {acc}')
            whole_score1s.append(fscore)
            whole_score2s.append(acc)
            whole_score3s.append(0)
        elif disordim_flag == 'ovlabel':
            fscore, precision, recall = calculate_ov_zeroshot(epoch_root, name2gt, llm, tokenizer, sampling_params,
                                                              inter_print)
            if inter_print: print(f'fscore: {fscore}, precision: {precision}, recall: {recall}')
            whole_score1s.append(fscore)
            whole_score2s.append(precision)
            whole_score3s.append(recall)
        if inter_print: print('=========================')

    if not whole_score1s:  # 如果没有分数数据
        return 0, 0, 0

    best_index = np.argmax(whole_score1s)
    best_score1 = whole_score1s[best_index]
    best_score2 = whole_score2s[best_index]
    best_score3 = whole_score3s[best_index]
    if disordim_flag == 'discrete':
        if inter_print: print(f'{dataset}: best hitrate: %.4f; best mscore: %.4f' % (best_score1, best_score2))
    elif disordim_flag == 'dimension':
        if inter_print: print(f'{dataset}: best fscore: %.4f; best acc: %.4f' % (best_score1, best_score2))
    elif disordim_flag == 'ovlabel':
        if inter_print: print(f'{dataset}: best fscore: %.4f; best precision: %.4f; best recall: %.4f' % (
        best_score1, best_score2, best_score3))
    return best_score1, best_score2, best_score3


def func_return_scores_one(modelname=None, dataset_candidates='affectgpt'):
    if dataset_candidates == 'affectgpt':
        # 移除MER2023和MER2024
        process_datasets = ["meld", "iemocapfour", "cmumosi", "cmumosei", "sims", "simsv2", 'ovmerdplus']
    elif dataset_candidates == 'mer2025ov':
        process_datasets = ['mer2025ov']
    print_per_dataset, avg_score = [], []
    for dataset in process_datasets:
        process_root = f"output/results-{dataset}/{modelname}"
        score1, score2, score3 = main_zeroshot_scores(process_root, debug=True, test_epochs='', inter_print=False)
        print_per_dataset.extend([score1])
        avg_score.append(score1)
    avg_score = np.mean(avg_score) if avg_score else 0
    print_per_dataset.append(avg_score)
    print_per_dataset = ["& %.2f" % (item * 100) for item in print_per_dataset]
    return print_per_dataset, avg_score


if __name__ == "__main__":
    # 移除MER2023和MER2024的处理
    for modelname in ['emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz']:
        for dataset in ["meld", "iemocapfour", "cmumosi", "cmumosei", "sims", "simsv2", "ovmerdplus"]:
            main_zeroshot_scores(f"output/results-{dataset}/{modelname}")
    for modelname in ["emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz"]:
        print_per_dataset, avg_score = func_return_scores_one(modelname=modelname)
        print(modelname, " ".join(print_per_dataset))