"""
Emotion Wheel 情感词层级与开放集评估（my_affectgpt.evaluation）。

从 xlsx 读取 wheel 层级（level1/2/3）、合并多 wheel 得到候选标签、同义词与格式扩增（format/synonym）、
建立 format2raws/raw_mapping；提供 case1/case2/case3 的 backward 映射、重叠率与命中率计算、单样本 hit 判断。
"""

import os
import glob
import scipy
import numpy as np
import pandas as pd

from toolkit.utils.read_files import *
from toolkit.utils.chatgpt import *
from toolkit.utils.functions import *
import config


def read_wheel_to_map(xlsx_path):
    """从单个 wheel 的 xlsx 读取 level1/2/3 层级，返回 store_map[level1][level2] = [level3, ...]。"""
    store_map = {}
    level1, level2, level3 = "", "", ""

    df = pd.read_excel(xlsx_path)
    for _, row in df.iterrows():
        row_level1 = row['level1']
        row_level2 = row['level2']
        row_level3 = row['level3']

        # update level1, level2, level3
        if not pd.isna(row_level1):
           level1 = row_level1
        if not pd.isna(row_level2):
           level2 = row_level2
        if not pd.isna(row_level3):
           level3 = row_level3
        
        # store into store_map [存储前需要经过预处理]
        level1 = level1.lower().strip() 
        level2 = level2.lower().strip()
        level3 = level3.lower().strip()
        if level1 not in store_map:
           store_map[level1] = {}
        if level2 not in store_map[level1]:
           store_map[level1][level2] = []
        store_map[level1][level2].append(level3)
    return store_map


def convert_all_wheels_to_candidate_labels():
    """合并 EMOTION_WHEEL_ROOT 下所有 wheel*.xlsx 的 level1/2/3，去重后返回候选标签列表。"""
    candidate_labels = []
    for xlsx_path in glob.glob(config.EMOTION_WHEEL_ROOT + "/wheel*.xlsx"):
        store_map = read_wheel_to_map(xlsx_path)
        # print (store_map)
        for level1 in store_map:
           for level2 in store_map[level1]:
              level3 = store_map[level1][level2]
              candidate_labels.append(level1)
              candidate_labels.append(level2)
              candidate_labels.extend(level3)
    candidate_labels = list(set(candidate_labels))
    return candidate_labels


def func_merge_map(map1, map2):
    """合并两个 dict：key 在两边的 value 取并集，仅在一边的保留该边 list。"""
    all_items = list(map1.keys()) + list(map2.keys())

    merge_map = {}
    for item in all_items:
        if item in map1 and item in map2:
            value = list(set(map1[item] + map2[item]))
        elif item not in map1 and item in map2:
            value = map2[item]
        elif item in map1 and item not in map2:
            value = map1[item]
        merge_map[item] = value
    return merge_map


def read_candidate_synonym_onerun(runname="run1"):
    """从 synonym.xlsx 读取 word_{runname} 与 synonym_{runname}，建立 同义词/原词 -> wheel 原词列表 的映射。"""
    wheel_labels = convert_all_wheels_to_candidate_labels()

    ## gain mapping
    label2wheel = {}
    synonym_path = os.path.join(config.EMOTION_WHEEL_ROOT, 'synonym.xlsx')
    df = pd.read_excel(synonym_path)
    for _, row in df.iterrows():

        # 建立 self-mapping
        raw = row[f'word_{runname}'].strip().lower()
        assert raw in wheel_labels, f'error in {raw}' # check openai returns
        if raw not in label2wheel:
            label2wheel[raw] = []
        label2wheel[raw].append(raw)

        # 建立 synonyms -> raw 映射
        synonyms = row[f'synonym_{runname}']
        synonyms = string_to_list(synonyms)
        for synonym in synonyms:
            synonym = synonym.strip().lower()
            if synonym not in label2wheel: 
                label2wheel[synonym] = []
            label2wheel[synonym].append(raw)
    return label2wheel


def read_candidate_synonym_merge():
    """合并 run1～run8 的 read_candidate_synonym_onerun 映射，得到 所有标签 -> emotion wheel 标签 的映射。"""
    mapping_run1 = read_candidate_synonym_onerun('run1')
    mapping_run2 = read_candidate_synonym_onerun('run2')
    mapping_run3 = read_candidate_synonym_onerun('run3')
    mapping_run4 = read_candidate_synonym_onerun('run4')
    mapping_run5 = read_candidate_synonym_onerun('run5') 
    mapping_run6 = read_candidate_synonym_onerun('run6') 
    mapping_run7 = read_candidate_synonym_onerun('run7') 
    mapping_run8 = read_candidate_synonym_onerun('run8') 
    mapping_merge = func_merge_map(mapping_run1,  mapping_run2)
    mapping_merge = func_merge_map(mapping_merge, mapping_run3)
    mapping_merge = func_merge_map(mapping_merge, mapping_run4)
    mapping_merge = func_merge_map(mapping_merge, mapping_run5)
    mapping_merge = func_merge_map(mapping_merge, mapping_run6)
    mapping_merge = func_merge_map(mapping_merge, mapping_run7)
    mapping_merge = func_merge_map(mapping_merge, mapping_run8)
    print(f"label number: {len(mapping_merge)}")
    return mapping_merge


def generate_different_format_for_words():

    save_root_format1 = os.path.join(config.EMOTION_WHEEL_ROOT, 'format1')
    save_root_format2 = os.path.join(config.EMOTION_WHEEL_ROOT, 'format2')
    if not os.path.exists(save_root_format1): os.makedirs(save_root_format1)
    if not os.path.exists(save_root_format2):
        os.makedirs(save_root_format2)

    raw_labels = convert_all_wheels_to_candidate_labels()
    new_labels = list(read_candidate_synonym_merge().keys())
    print(f"level1 number: {len(raw_labels)}")
    print(f"level2 number: {len(new_labels)}")
    for label in raw_labels: assert label in new_labels

    # 生成标签的不同形式
    for label in new_labels:
        # for case1
        save_path = os.path.join(save_root_format1, f'{label}.npy')
        if os.path.exists(save_path): continue
        outputs = get_different_format(label, prompt_type='case1')
        np.save(save_path, outputs)

        # for case2
        save_path = os.path.join(save_root_format2, f'{label}.npy')
        if os.path.exists(save_path): continue
        outputs = get_different_format(label, prompt_type='case2')
        np.save(save_path, outputs)


def get_raw2format(format_root):
    """扫描 format_root 下每个 .npy，文件名（去扩展名）为 raw，内容为格式扩增列表；过滤与 raw 词数/连字符数不一致的项。"""
    raw2formats = {}
    for file_path in glob.glob(format_root + '/*'):
        raw = os.path.basename(file_path)[:-4].lower().strip()
        formats = np.load(file_path, allow_pickle=True)
        formats = string_to_list(formats)
        formats = [label.lower().strip() for label in formats]

        # 说明 label 和 raw 的单词数量不同，这时候就需要注意了
        formats_new = []
        for format in formats:
            if len(format.split())    != len(raw.split()):    continue
            if len(format.split('-')) != len(raw.split('-')): continue
            formats_new.append(format)
        
        raw2formats[raw] = formats_new
    return raw2formats


def merge_format_to_csv():
    raw2formats1 = get_raw2format(os.path.join(config.EMOTION_WHEEL_ROOT, 'format1'))
    raw2formats2 = get_raw2format(os.path.join(config.EMOTION_WHEEL_ROOT, 'format2'))
    raw2formats = func_merge_map(raw2formats1, raw2formats2)
    print(f"augmented labels: {len(raw2formats)}")

    for raw in raw2formats:
        formats = raw2formats[raw]
        formats = list(set(formats))
        formats = ",".join(formats)
        raw2formats[raw] = formats

    raws = [raw for raw in raw2formats]
    csv_path = os.path.join(config.EMOTION_WHEEL_ROOT, 'format.csv')
    func_write_key_to_csv(csv_path, raws, raw2formats, ['format'])


def read_format2raws():
    """从 format.csv 读取 name/format，建立 每种形式 -> [raw, ...] 的映射（含 raw 自映射）。"""
    format2raws = {}

    format_path = os.path.join(config.EMOTION_WHEEL_ROOT, "format.csv")
    raws = func_read_key_from_csv(format_path, 'name')
    formats = func_read_key_from_csv(format_path, 'format')
    for raw, format in zip(raws, formats):

        # 1. 建立 format 与 raw 之间的映射
        format = string_to_list(format)
        for format_item in format:
            if format_item not in format2raws:
                format2raws[format_item] = []
            format2raws[format_item].append(raw)
        
        # 2. 建立 raw 与 raw 之间的映射
        if raw not in format2raws:
            format2raws[raw] = []
        format2raws[raw].append(raw)
    print(len(format2raws))
    return format2raws


def read_raw2formats_lz():
    """从 format.csv 建立 每个形式（raw 或 format 项）-> 该 raw 对应的全部形式列表。"""
    format_path = os.path.join(config.EMOTION_WHEEL_ROOT, "format.csv")
    raws = func_read_key_from_csv(format_path, 'name')
    formats = func_read_key_from_csv(format_path, 'format')

    raw2formats = {}
    for raw, format in zip(raws, formats):
        alllabels = [raw] + string_to_list(format)
        for item in alllabels:
            raw2formats[item] = alllabels
    print(len(raw2formats))
    return raw2formats


def read_synonym_onerun_lz(runname="run1"):
    label2synonym = {}
    synonym_path = os.path.join(config.EMOTION_WHEEL_ROOT, 'synonym.xlsx')
    df = pd.read_excel(synonym_path)
    for _, row in df.iterrows():
        raw = row[f'word_{runname}'].strip().lower()
        synonyms = row[f'synonym_{runname}']
        synonyms = string_to_list(synonyms)
        synonyms = [item.strip().lower() for item in synonyms]

        if raw not in label2synonym:
            label2synonym[raw] = []
        label2synonym[raw].extend(synonyms)

        for label in synonyms:
            if label not in label2synonym:
                label2synonym[label] = []
            label2synonym[label].extend(synonyms)

    return label2synonym


def read_raw2synonym_merge_lz():
    mapping_run1 = read_synonym_onerun_lz('run1')
    mapping_run2 = read_synonym_onerun_lz('run2')
    mapping_run3 = read_synonym_onerun_lz('run3')
    mapping_run4 = read_synonym_onerun_lz('run4')
    mapping_run5 = read_synonym_onerun_lz('run5') 
    mapping_run6 = read_synonym_onerun_lz('run6') 
    mapping_run7 = read_synonym_onerun_lz('run7') 
    mapping_run8 = read_synonym_onerun_lz('run8') 
    mapping_merge = func_merge_map(mapping_run1,  mapping_run2)
    mapping_merge = func_merge_map(mapping_merge, mapping_run3)
    mapping_merge = func_merge_map(mapping_merge, mapping_run4)
    mapping_merge = func_merge_map(mapping_merge, mapping_run5)
    mapping_merge = func_merge_map(mapping_merge, mapping_run6)
    mapping_merge = func_merge_map(mapping_merge, mapping_run7)
    mapping_merge = func_merge_map(mapping_merge, mapping_run8)
    print(f"label number: {len(mapping_merge)}")
    return mapping_merge


def func_get_name2reason(reason_root):
    """扫描 reason_root 下所有 .npy，文件名（去扩展名）为 name，内容为 reason，返回 name2reason。"""
    name2reason = {}
    for reason_npy in glob.glob(reason_root + "/*.npy"):
        name = os.path.basename(reason_npy)[:-4]
        reason = np.load(reason_npy).tolist()
        name2reason[name] = reason
    return name2reason


def func_backward_case1(label, format_mapping, raw_mapping=None, wheel_map=None):
    """case1：仅用 format_mapping 将 label 映射到唯一 stage1（取排序后第一个）。"""
    if label not in format_mapping:
        return ""
    stage1_labels = format_mapping[label]
    assert isinstance(stage1_labels, list)
    return sorted(stage1_labels)[0]


def func_backward_case2(label, format_mapping, raw_mapping, wheel_map=None):
    """case2：先 format_mapping 到 stage1，再 raw_mapping 到唯一 stage2。"""
    if label not in format_mapping:
        return ""
    stage1_labels = format_mapping[label]
    assert isinstance(stage1_labels, list)
    stage1_unique = sorted(stage1_labels)[0]
    stage2_labels = raw_mapping[stage1_unique]
    assert isinstance(stage2_labels, list)
    return sorted(stage2_labels)[0]


def func_get_wheel_cluster(wheel="wheel1", level="level1"):
    """读取指定 wheel 的 xlsx，按 level 构建 各层级标签 -> 聚类中心 的映射（level1 全映射到 level1，level2 映射到 level2）。"""
    xlsx_path = os.path.join(config.EMOTION_WHEEL_ROOT, f"{wheel}.xlsx")
    emotion_wheel = read_wheel_to_map(xlsx_path)
    wheel_map = {}

    if level == "level1":
        for level1 in emotion_wheel:
            wheel_map[level1] = level1
            for level2 in emotion_wheel[level1]:
                wheel_map[level2] = level1
                for level3 in emotion_wheel[level1][level2]:
                    wheel_map[level3] = level1

    elif level == "level2":
        for level1 in emotion_wheel:
            wheel_map[level1] = sorted(emotion_wheel[level1])[0] # level1 映射到一个固定的 level2 上
            for level2 in emotion_wheel[level1]:
                wheel_map[level2] = level2
                for level3 in emotion_wheel[level1][level2]:
                    wheel_map[level3] = level2
    return wheel_map


def func_backward_case3(label, format_mapping, raw_mapping, wheel_map):
    """case3：经 format_mapping、raw_mapping 得到 level1 候选，再在 wheel_map 中取第一个匹配的聚类中心。"""
    if label not in format_mapping:
        return ""
    level1_whole = []
    for format in format_mapping[label]:
        for raw in raw_mapping[format]:
            level1_whole.append(raw)
    
    for level1 in sorted(level1_whole): # 保证了结果唯一性
        if level1 in wheel_map:
            return wheel_map[level1]
    return ""


def func_map_label_to_synonym(mlist, format_mapping, raw_mapping, wheel_map, metric="case1"):
    """对 mlist 中每个 label 按 metric 做 case1/case2/case3 backward，无法映射的剔除，返回新列表。"""
    new_mlist = []
    for label in mlist:
        if metric.startswith("case1"):
            label = func_backward_case1(label, format_mapping)
        if metric.startswith("case2"):
            label = func_backward_case2(label, format_mapping, raw_mapping)
        if metric.startswith("case3"):
            label = func_backward_case3(label, format_mapping, raw_mapping, wheel_map)
        if label == "":
            continue
        new_mlist.append(label)
    return new_mlist


def calculate_openset_overlap_rate(gt_root=None, gt_csv=None, name2gt=None,
                                   openset_root=None, openset_npz=None, name2pred=None,
                                   process_names=None,
                                   metric="case1", format_mapping=None, raw_mapping=None,
                                   inter_print=True):
    """计算 gt 与 pred 开放集在给定 metric 下的重叠率：先统一 backward 映射，再按样本算 precision/recall，返回 (avg_accuracy, avg_recall)。"""
    if name2gt is None:
        if gt_root is not None:
            name2gt = func_get_name2reason(gt_root)
        elif gt_csv is not None:
            name2gt = {}
            names = func_read_key_from_csv(gt_csv, 'name')
            gts   = func_read_key_from_csv(gt_csv, 'openset')
            for (name, gt) in zip(names, gts):
                name2gt[name] = gt

    if name2pred is None:
        if openset_root is not None:
            name2pred = func_get_name2reason(openset_root)
        elif openset_npz is not None:
            names = np.load(openset_npz)['filenames']
            items = np.load(openset_npz)['fileitems']
            name2pred = {}
            for (name, item) in zip(names, items):
                name2pred[str(name)] = item if isinstance(item, str) else str(item)

    if process_names is None:
        process_names = [name for name in name2gt]

    if format_mapping is None:
        format_mapping = read_format2raws()
    if raw_mapping is None:
        raw_mapping = read_candidate_synonym_merge()
    if metric.startswith("case3"):
        _, wheelname, levelname = metric.split('_')
        wheel_map = func_get_wheel_cluster(wheelname, levelname)
    else:
        wheel_map = None

    accuracy, recall = [], []
    for name in process_names:
        gt = string_to_list(name2gt[name])
        gt = [item.lower().strip() for item in gt]
        gt = set(func_map_label_to_synonym(gt, format_mapping, raw_mapping, wheel_map, metric))

        pred = string_to_list(name2pred[name])
        pred = [item.lower().strip() for item in pred]
        pred = set(func_map_label_to_synonym(pred, format_mapping, raw_mapping, wheel_map, metric))

        if len(gt) == 0: continue
        if len(pred) == 0:
            accuracy.append(0)
            recall.append(0)
        else:
            accuracy.append(len(gt & pred)/len(pred))
            recall.append(len(gt & pred) / len(gt))
    if inter_print:
        print("process number (after filter): ", len(accuracy))
    avg_accuracy, avg_recall = np.mean(accuracy), np.mean(recall)
    if inter_print:
        print(f"avg acc: {avg_accuracy} avg recall: {avg_recall}")
    return avg_accuracy, avg_recall


format_mapping = read_format2raws()
raw_mapping = read_candidate_synonym_merge()


def wheel_metric_calculation(gt_root=None, gt_csv=None, name2gt=None,
                             openset_root=None, openset_npz=None, name2pred=None,
                             process_names=None, inter_print=True, level="level1"):
    #                     'case1', 'case2',
    #                     'case3_wheel1_level1', 'case3_wheel1_level2',
    #                     'case3_wheel2_level1', 'case3_wheel2_level2',
    #                     'case3_wheel3_level1', 'case3_wheel3_level2',
    #                     'case3_wheel4_level1', 'case3_wheel4_level2',
    """对 case3_wheel1~5 的 level1 或 level2 各算重叠率与 F1，返回 [avg_f1, avg_precision, avg_recall]。"""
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
        denom = precision + recall
        fscore = (2 * (precision * recall) / denom) if (denom > 0) else 0.0
        whole_scores.append([fscore, precision, recall])
    avg_scores = (np.mean(whole_scores, axis=0)).tolist()
    return avg_scores


def calculate_openset_onehot_hitrate(name2gt=None,
                                     openset_root=None, openset_npz=None, name2pred=None,
                                     metric="case1", format_mapping=None, raw_mapping=None,
                                     inter_print=True):
    """开放集 onehot 命中率：对每个样本将 gt/pred 做 backward，算命中数及 mscore（命中数/预测与候选交集大小），返回 (avg_hitrate, avg_mscore)。"""
    candidata_labels = list(set([name2gt[name] for name in name2gt]))
    if inter_print:
        print(f"candidata_labels: {candidata_labels}")

    if name2pred is None:
        if openset_root is not None:
            name2pred = func_get_name2reason(openset_root)
        elif openset_npz is not None:
            names = np.load(openset_npz)['filenames']
            items = np.load(openset_npz)['fileitems']
            name2pred = {}
            for (name, item) in zip(names, items):
                name2pred[name] = item

    if format_mapping is None:
        format_mapping = read_format2raws()
    if raw_mapping is None:
        raw_mapping = read_candidate_synonym_merge()
    if metric.startswith("case3"):
        _, wheelname, levelname = metric.split("_")
        wheel_map = func_get_wheel_cluster(wheelname, levelname)
    else:
        wheel_map = None

    hitrates, mscores = [], []
    for name in name2gt:
        gt = string_to_list(name2gt[name])
        gt = [item.lower().strip() for item in gt]
        gt = list(set(func_map_label_to_synonym(gt, format_mapping, raw_mapping, wheel_map, metric)))
        if len(gt) == 0:
            continue

        pred = string_to_list(name2pred[name])
        pred = [item.lower().strip() for item in pred]
        pred = list(set(func_map_label_to_synonym(pred, format_mapping, raw_mapping, wheel_map, metric)))

        candidates = list(set(func_map_label_to_synonym(candidata_labels, format_mapping, raw_mapping, wheel_map, metric)))

        hitrates.append(len(set(pred) & set(gt)))
        if len(set(pred) & set(candidates)) == 0:
            mscores.append(0)
        else:
            score = len(set(pred) & set(gt)) / len(set(pred) & set(candidates))
            mscores.append(score)
    if inter_print:
        print(f"after filter sample number: {len(hitrates)}")
    avg_hitrate, avg_mscore = np.mean(hitrates), np.mean(mscores)
    if inter_print:
        print(f"avg_hitrate: {avg_hitrate}; avg_mscore: {avg_mscore}")
    return avg_hitrate, avg_mscore


def func_hit_or_not(gt_ov=None, pred_ov=None,
                    metric="case1", format_mapping=None, raw_mapping=None):
    """判断 gt_ov 与 pred_ov 经 backward 后是否有交集；空列表视为 ['neutral']。"""
    if format_mapping is None:
        format_mapping = read_format2raws()
    if raw_mapping is None:
        raw_mapping = read_candidate_synonym_merge()
    if metric.startswith("case3"):
        _, wheelname, levelname = metric.split('_')
        wheel_map = func_get_wheel_cluster(wheelname, levelname)
    else:
        wheel_map = None

    gt_ov = string_to_list(gt_ov)
    if len(gt_ov) == 0:
        gt = ['neutral']
    else:
        gt = [item.lower().strip() for item in gt_ov]
        gt = list(set(func_map_label_to_synonym(gt, format_mapping, raw_mapping, wheel_map, metric)))
        if "neutral" in gt_ov:
            gt.append("neutral")

    pred_ov = string_to_list(pred_ov)
    if len(pred_ov) == 0:
        pred = ['neutral']
    else:
        pred = [item.lower().strip() for item in pred_ov]
        pred = list(set(func_map_label_to_synonym(pred, format_mapping, raw_mapping, wheel_map, metric)))
        if "neutral" in pred_ov:
            pred.append("neutral")

    if len(set(pred) & set(gt)) >= 1:
        return True
    else:
        return False
