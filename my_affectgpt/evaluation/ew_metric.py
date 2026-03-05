"""
基于 EW 的开放词汇情感评估指标（my_affectgpt.evaluation）。

提供：平台自适应（Linux 优先 vLLM，Windows 回退 HuggingFace）、模型加载与批量生成、
从 reason 文本/NPZ 抽取开放集标签（extract_openset）、开放集转 sentiment（openset_to_sentiment）、
Wheel 重叠率指标（wheel_metric_calculation）与命中率指标（hitrate_metric_calculation）、单样本命中判断（hit_or_not）。
"""

import config
import os
import glob
import tqdm
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

USE_VLLM = False
if os.name != "nt":
    try:
        from vllm import LLM, SamplingParams
        USE_VLLM = True
    except ImportError:
        pass

from toolkit.utils.read_files import *
from toolkit.utils.qwen import *
from toolkit.utils.functions import *
from my_affectgpt.evaluation.wheel import *


def func_read_batch_calling_model(modelname):
    """根据 config 加载 LLM：Linux 且可用时用 vLLM，否则用 HuggingFace；返回 (llm, tokenizer, sampling_params)。"""
    model_path = config.PATH_TO_LLM[modelname]
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    if USE_VLLM:
        llm = LLM(model=model_path)
        sampling_params = SamplingParams(temperature=0.7, top_p=0.8, repetition_penalty=1.05, max_tokens=512)
    else:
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


def batch_generate(prompts, llm, tokenizer, sampling_params):
    """对 prompts 批量生成回复：vLLM 时一次 generate，否则逐条 HF generate 并只解码新 token。"""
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


def _reason_text_to_openset_list(reason_text):
    """从 reason 文本中解析开放集标签列表：去掉前缀（emotional state is / state is / is）后按逗号分割。"""
    if reason_text is None or not isinstance(reason_text, str):
        return []
    s = reason_text.strip()
    for prefix in ("emotional state is ", "state is ", "is "):
        if prefix in s:
            idx = s.lower().rfind(prefix)
            if idx != -1:
                s = s[idx + len(prefix):].strip()
                break
    if not s:
        return []
    return [w.strip() for w in s.replace(".", "").split(",") if w.strip()]


def reason_npz_to_openset_npz_no_llm(reason_npz_path, openset_npz_path):
    """无 LLM 时从 reason npz 生成 openset npz。"""
    name2reason = np.load(reason_npz_path, allow_pickle=True)["name2reason"].tolist()
    names = list(name2reason.keys())
    items = [",".join(_reason_text_to_openset_list(name2reason[n])) for n in names]
    np.savez_compressed(openset_npz_path, filenames=names, fileitems=items)


def extract_openset_batchcalling(reason_root=None, reason_npz=None, update_npz=None, reason_csv=None, name2reason=None,
                                 store_root=None, store_npz=None,
                                 modelname=None, llm=None, tokenizer=None, sampling_params=None):
    """从 reason 批量调用模型得到开放集标签；name2reason 可从 reason_root/reason_npz/reason_csv/update_npz 其一加载；结果存 store_root（每条 npy）或 store_npz，否则返回 (whole_names, whole_responses)。"""
    # 评估脚本 debug=True 时 llm/modelname 均为 None，用规则从 reason 生成 openset，避免 KeyError: None
    if (llm is None) and (tokenizer is None) and (sampling_params is None) and modelname is None and reason_npz is not None and store_npz is not None:
        reason_npz_to_openset_npz_no_llm(reason_npz, store_npz)
        return
    if (llm is None) and (tokenizer is None) and (sampling_params is None):
        llm, tokenizer, sampling_params = func_read_batch_calling_model(modelname)

    if reason_root is not None:
        name2reason = func_get_name2reason(reason_root)
    elif reason_npz is not None:
        name2reason = np.load(reason_npz, allow_pickle=True)['name2reason'].tolist()
    elif reason_csv is not None:
        names = func_read_key_from_csv(reason_csv, 'name')
        reasons = func_read_key_from_csv(reason_csv, 'reason')
        name2reason = {}
        for (name, item) in zip(names, reasons):
            name2reason[name] = item
    elif update_npz is not None:
        name2reason = {}
        filenames = np.load(update_npz, allow_pickle=True)['filenames']
        fileitems = np.load(update_npz, allow_pickle=True)['fileitems']
        for (name, item) in zip(filenames, fileitems):
            name2reason[name] = item

    whole_names, whole_responses = list(name2reason.keys()), []
    batches_names = split_list_into_batch(whole_names, batchsize=8)
    for batch_names in batches_names:
        batch_reasons = [name2reason[name] for name in batch_names]
        batch_responses = reason_to_openset_qwen(llm=llm, tokenizer=tokenizer,
                                                 sampling_params=sampling_params,
                                                 batch_reasons=batch_reasons)
        whole_responses.extend(batch_responses)

    if store_root is not None:
        if not os.path.exists(store_root):
            os.makedirs(store_root)
        for (name, response) in zip(whole_names, whole_responses):
            save_path = os.path.join(store_root, f'{name}.npy')
            np.save(save_path, response)
    elif store_npz is not None:
        np.savez_compressed(store_npz,
                            filenames=whole_names,
                            fileitems=whole_responses)
    else:
        return whole_names, whole_responses


def openset_to_sentiment_batchcalling(openset_npz=None, name2openset=None,
                                      store_npz=None,
                                      modelname=None, llm=None, tokenizer=None, sampling_params=None):
    """从开放集标签批量调用模型得到 sentiment；name2openset 可从 openset_npz 加载；结果存 store_npz 或返回 (whole_names, whole_responses)。"""
    if (llm is None) and (tokenizer is None) and (sampling_params is None) and modelname is None:
        raise ValueError("debug mode: cannot generate sentiment without LLM")
    if (llm is None) and (tokenizer is None) and (sampling_params is None):
        llm, tokenizer, sampling_params = func_read_batch_calling_model(modelname)

    if openset_npz is not None:
        name2openset = {}
        filenames = np.load(openset_npz, allow_pickle=True)['filenames']
        fileitems = np.load(openset_npz, allow_pickle=True)['fileitems']
        for (name, item) in zip(filenames, fileitems):
            name2openset[name] = item

    whole_names, whole_responses = list(name2openset.keys()), []
    batches_names = split_list_into_batch(whole_names, batchsize=8)
    for batch_names in batches_names:
        batch_reasons = [name2openset[name] for name in batch_names]
        batch_responses = openset_to_sentiment_qwen(llm=llm, tokenizer=tokenizer, sampling_params=sampling_params,
                                                    batch_reasons=batch_reasons)
        whole_responses.extend(batch_responses)

    if store_npz is not None:
        np.savez_compressed(store_npz,
                            filenames=whole_names,
                            fileitems=whole_responses)
    else:
        return whole_names, whole_responses


format_mapping = read_format2raws()
raw_mapping = read_candidate_synonym_merge()


def wheel_metric_calculation(gt_root=None, gt_csv=None, name2gt=None,
                             openset_root=None, openset_npz=None, name2pred=None,
                             process_names=None, inter_print=True, level="level1"):
    """计算 Wheel 重叠率指标：按 level1/level2 选 case3_wheel1~5，对每 metric 算 precision/recall 再求 F1，返回 [avg_f1, avg_precision, avg_recall]。"""
    if level == "level1":
        candidate_metrics = [
            'case3_wheel1_level1',
            'case3_wheel2_level1',
            'case3_wheel3_level1',
            'case3_wheel4_level1',
            'case3_wheel5_level1',
        ]
    elif level == "level2":
        candidate_metrics = [
            'case3_wheel1_level2',
            'case3_wheel2_level2',
            'case3_wheel3_level2',
            'case3_wheel4_level2',
            'case3_wheel5_level2',
        ]

    whole_scores = []
    for metric in candidate_metrics:
        precision, recall = calculate_openset_overlap_rate(gt_root=gt_root,
                                                           gt_csv=gt_csv,
                                                           name2gt=name2gt,
                                                           openset_root=openset_root,
                                                           openset_npz=openset_npz,
                                                           name2pred=name2pred,
                                                           process_names=process_names,
                                                           metric=metric,
                                                           format_mapping=format_mapping,
                                                           raw_mapping=raw_mapping,
                                                           inter_print=inter_print)
        fscore = 2 * (precision * recall) / (precision + recall)
        whole_scores.append([fscore, precision, recall])
    avg_scores = np.mean(whole_scores, axis=0).tolist()
    return avg_scores


def hitrate_metric_calculation(name2gt=None, openset_root=None, openset_npz=None, name2pred=None, inter_print=True):
    """计算开放集命中率：对 case3_wheel1~5_level1 各算 hitrate 与 mscore，返回 [avg_hitrate, avg_mscore]。"""
    candidate_metrics = [
        'case3_wheel1_level1',
        'case3_wheel2_level1',
        'case3_wheel3_level1',
        'case3_wheel4_level1',
        'case3_wheel5_level1',
    ]
    whole_scores = []
    for metric in candidate_metrics:
        hitrate, mscore = calculate_openset_onehot_hitrate(name2gt=name2gt,
                                                           openset_root=openset_root,
                                                           openset_npz=openset_npz,
                                                           name2pred=name2pred,
                                                           metric=metric,
                                                           format_mapping=format_mapping,
                                                           raw_mapping=raw_mapping,
                                                           inter_print=inter_print)
        whole_scores.append([hitrate, mscore])
    avg_scores = np.mean(whole_scores, axis=0).tolist()
    return avg_scores


def hit_or_not(gt_ov, pred_ov):
    """判断 gt_ov 与 pred_ov 在任一 case3_wheel1~5_level1 规则下是否命中；命中返回 True。"""
    candidate_metrics = [
        'case3_wheel1_level1',
        'case3_wheel2_level1',
        'case3_wheel3_level1',
        'case3_wheel4_level1',
        'case3_wheel5_level1',
    ]
    for metric in candidate_metrics:
        if func_hit_or_not(gt_ov, pred_ov, metric=metric, format_mapping=format_mapping, raw_mapping=raw_mapping):
            return True
    return False