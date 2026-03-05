"""
CMU-MOSI 数据集上的（视频/文本/多模态）GPT-4V/LLM 评测脚本（toolkit.gptv）。

该脚本用于快速评估“通用大模型”在 MOSI 情感极性任务上的表现，支持三种输入模态：
- **video**：给模型一段视频（通常内部会抽帧成多张图片）进行情感判断
- **text**：给模型一段转写文本进行情感判断
- **multi**：同时输入视频与文本（由 `get_multi_emotion_batch` 组织请求）

整体流程与本目录下其它 gptv 脚本一致：
1) `select_samples`：从处理后的 MOSI 数据中选取测试集样本，拷贝/保存为推理输入，并生成 `label.csv`
2) `evaluate_performance_using_gpt4v`：按 batch 调用模型并保存 `.npz`（支持断点续跑）
3) `get_results_and_update_label`：解析 top5 预测，与 GT 对齐后计算指标并写出带预测列的 CSV
4) `further_report_results`/`plot_confusion_matrix`：进一步统计与可视化

评测口径（需特别注意）：
- 脚本的 `emos` 提供了 5 档文本标签（negative/weakly negative/neutral/weakly positive/positive），
  但最终统计时会把 top1 预测粗粒度映射为 {-1, 0, 1}（neg/neutral/pos）。
- GT 来自 `label.npz` 中的 `val`（数值情感强度）；计算 WAF 时会**过滤掉 val==0 的中性样本**，
  再对二分类（val>0 vs val<0）做 weighted-F1。

注意：
- 本文件运行时依赖 numpy/random/math 等常用库；当前文件顶部未显式导入它们，
  这里按“只加注释、不改逻辑”的约束不补充导入。
- `matplotlib.use('Agg')` 使脚本可在无显示环境（服务器）下保存图片。
"""

import os
import re
import glob
import tqdm
import shutil
from sklearn.metrics import f1_score

from toolkit.utils.read_files import *
from toolkit.utils.chatgpt import get_video_emotion_batch, get_text_emotion_batch, get_multi_emotion_batch
from toolkit.utils.functions import func_label_distribution, func_plot_confusion_matrix

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# 情绪/极性候选标签（用于提示大模型输出的候选集合）
emos = ['negative', 'weakly negative', 'neutral', 'weakly positive', 'positive']

# test1: totally 411 samples
def select_samples(data_root, save_root, modality):
    """
    为 CMU-MOSI 构建评测输入文件与 GT 标签表。

    参数：
    - `data_root`: 预处理后的 MOSI 数据根目录（脚本假设存在：
      - `subvideo/`：切分后的视频片段（name.mp4）
      - `label.npz`：包含 `test_corpus`（dict: name -> {'val': ...}）
      - `transcription-engchi-polish.csv`：包含 name 与 english 转写）
    - `save_root`: 输出根目录（会生成 `label.csv` 与 `{modality}/`）
    - `modality`: 'video' 或 'text'

    输出：
    - `save_root/{modality}/`：
      - video: 拷贝 `.mp4` 到该目录
      - text : 保存每个样本的转写为 `.npy`（直接 `np.save(tran)`）
    - `save_root/label.csv`：列为 `gt`（val）与 `gpt4v`（占位）
    """
    
    assert modality in ['video', 'text']
    
    # save path
    save_csv = os.path.join(save_root, 'label.csv')
    save_video = os.path.join(save_root, modality)
    if not os.path.exists(save_video): os.makedirs(save_video)

    # gain name2tran
    name2tran = {}
    trans_path = os.path.join(data_root, 'transcription-engchi-polish.csv')
    names = func_read_key_from_csv(trans_path, 'name')
    trans = func_read_key_from_csv(trans_path, 'english')
    for ii in range(len(names)):
        name2tran[names[ii]] = trans[ii]
    
    # read data
    names, labels, gpt4vs = [], [], []
    video_root = os.path.join(data_root, 'subvideo')
    label_path = os.path.join(data_root, 'label.npz')
    corpus = np.load(label_path, allow_pickle=True)['test_corpus'].tolist()
    for name in corpus:
        tran = name2tran[name]
        label = corpus[name]['val']

        # get video_path
        video_path = os.path.join(video_root, name + '.mp4')
        videoname = os.path.basename(video_path)

        # get save_path
        if modality == 'video':
            save_path = os.path.join(save_video, videoname)
            shutil.copy(video_path, save_path)
        elif modality == 'text':
            # 这里将文本直接保存为 numpy 对象数组，方便后续 batch 读取与传递到请求函数
            save_path = os.path.join(save_video, videoname[:-4] + '.npy')
            np.save(save_path, tran)

        # for label
        names.append(name)
        labels.append(label)
        gpt4vs.append('')

    name2key = {}
    for ii, name in enumerate(names):
        name2key[name] = [labels[ii], gpt4vs[ii]]
    keynames = ['gt', 'gpt4v']
    func_write_key_to_csv(save_csv, names, name2key, keynames)


def func_get_response(batch, emos, modality, sleeptime, samplenum=3):
    """
    统一封装三种模态的 batch 推理入口。

    - video: `get_video_emotion_batch`（内部通常会从视频中均匀采样 `samplenum` 帧）
    - text : `get_text_emotion_batch`
    - multi: `get_multi_emotion_batch`

    `sleeptime` 常用于控制调用频率/限流（不同机器与账号策略不同）。
    """
    if modality == 'video':
        response = get_video_emotion_batch(batch, emos, sleeptime, samplenum)
    elif modality == 'text':
        response = get_text_emotion_batch(batch, emos, sleeptime)
    elif modality == 'multi':
        response = get_multi_emotion_batch(batch, emos, sleeptime)
    return response

def func_get_segment_batch(batch, savename, xishu=2):
    """
    将一个 batch 切分成多个子 batch，并为每个子 batch 生成独立的保存文件名。

    目的：
    - 避免一次请求输入过多样本导致 token 超限或失败；
    - 配合 `batch_flag`（flag2/flag3/flag4）形成“逐级切分并重试”的策略。

    返回：
    - List[(segbatch, segsave)]：子 batch 与其对应的 `.npz` 保存路径
    """
  
    segment_num = math.ceil(len(batch)/xishu)

    store = []
    for ii in range(xishu):
        segbatch = batch[ii*segment_num:(ii+1)*segment_num]
        segsave  = savename[:-4] + f"_segment_{ii+1}.npz"
        if not isinstance(segbatch, list):
            segbatch = [segbatch]
        if len(segbatch) > 0:
            store.append((segbatch, segsave))
    return store

def test_segment_batch(vlen, xishu=2):
    """用于快速验证 `func_get_segment_batch` 的切分长度是否符合预期。"""
    
    batch = [1] * vlen
    segment_num = math.ceil(len(batch)/xishu)

    store = []
    for ii in range(xishu):
        segbatch = batch[ii*segment_num:(ii+1)*segment_num]
        if not isinstance(segbatch, list):
            segbatch = [segbatch]
        if len(segbatch) > 0:
            store.append((segbatch))
    print ([len(segbatch) for segbatch in store])
    return store

# # 30 images may excceed the max token number of GPT-4V -> reduce to 20
def evaluate_performance_using_gpt4v(image_root, save_root, save_order, modality, bsize=20, batch_flag='flag1', sleeptime=0, xishus=[2,2,2], samplenum=3):
    """
    批量调用模型生成预测结果，并以 `.npz` 形式落盘（支持断点续跑）。

    参数：
    - `image_root`: 输入目录（video/text/multi 对应不同结构；multi 会被重定向到 video 目录）
    - `save_root`: 输出目录（保存 batch_*.npz 或 segment_*.npz）
    - `save_order`: 保存/读取输入顺序的 `.npz`，用于保证可复现的 batch 划分
    - `modality`: 'video'/'text'/'multi'
    - `bsize`: batch 大小（通常受 token/成本限制，需要结合模态调参）
    - `batch_flag`: 控制失败 batch 的处理方式
      - flag1: 整个 batch 一次性请求
      - flag2: 切分 1 次后分别请求
      - flag3: 切分 2 次（两级）
      - flag4: 切分 3 次（三级）
    - `xishus`: 分段倍率列表（其元素乘积必须等于 bsize，用于保证最终子 batch 覆盖完整 batch）
    - `samplenum`: 仅对 video 生效：每个视频均匀采样的帧数（避免一次输入过多图片）

    保存格式（npz）：
    - `names`: 本次请求包含的样本路径/文件名列表
    - `gpt4v`: 原始响应文本
    """
    # params assert
    if len(xishus) == 1: assert batch_flag in ['flag1', 'flag2']
    if len(xishus) == 2: assert batch_flag in ['flag1', 'flag2', 'flag3']
    if len(xishus) == 3: assert batch_flag in ['flag1', 'flag2', 'flag3', 'flag4']
    multiple = 1
    for item in xishus: multiple *= item
    assert multiple == bsize
    
    # create folders
    if not os.path.exists(save_root):
        os.makedirs(save_root)
    
    # preprocess for 'multi'
    if modality == 'multi':
        # multi 模态的输入通常需要同时取 video 与 text；
        # 这里将遍历根目录切换到同级的 video 文件夹，便于按视频列表组织请求。
        image_root = os.path.split(image_root)[0] + '/video'

    # shuffle image orders
    if not os.path.exists(save_order):
        image_paths = glob.glob(image_root + '/*')
        indices = np.arange(len(image_paths))
        random.shuffle(indices)
        image_paths = np.array(image_paths)[indices]
        np.savez_compressed(save_order, image_paths=image_paths)
    else:
        image_paths = np.load(save_order, allow_pickle=True)['image_paths'].tolist()
    print (f'process sample numbers: {len(image_paths)}') # 981

    # split int batch [20 samples per batch]
    batches = []
    splitnum = math.ceil(len(image_paths) / bsize)
    for ii in range(splitnum):
        batches.append(image_paths[ii*bsize:(ii+1)*bsize])
    print (f'process batch  number: {len(batches)}') # 50 batches
    print (f'process sample number: {sum([len(batch) for batch in batches])}')
    
    # generate predictions for each batch and store
    for ii, batch in tqdm.tqdm(enumerate(batches)):
        save_path = os.path.join(save_root, f'batch_{ii+1}.npz')
        if os.path.exists(save_path): continue
        ## batch not exists -> how to deal with these false batches
        if batch_flag == 'flag1': # process the whole batch again # 20
            response = func_get_response(batch, emos, modality, sleeptime, samplenum)
            np.savez_compressed(save_path, gpt4v=response, names=batch)
        elif batch_flag == 'flag2': # split and process # 10
            stores = func_get_segment_batch(batch, save_path, xishu=xishus[0])
            for (segbatch, segsave) in stores:
                if os.path.exists(segsave): continue
                response = func_get_response(segbatch, emos, modality, sleeptime, samplenum)
                np.savez_compressed(segsave, gpt4v=response, names=segbatch)
        elif batch_flag == 'flag3': # split and process # 5
            stores = func_get_segment_batch(batch, save_path, xishu=xishus[0])
            for (segbatch, segsave) in stores:
                if os.path.exists(segsave): continue
                newstores = func_get_segment_batch(segbatch, segsave, xishu=xishus[1])
                for (newbatch, newsave) in newstores:
                    if os.path.exists(newsave): continue
                    response = func_get_response(newbatch, emos, modality, sleeptime, samplenum)
                    np.savez_compressed(newsave, gpt4v=response, names=newbatch)
        elif batch_flag == 'flag4': # split and process # 5
            stores = func_get_segment_batch(batch, save_path, xishu=xishus[0])
            for (segbatch, segsave) in stores:
                if os.path.exists(segsave): continue
                newstores = func_get_segment_batch(segbatch, segsave, xishu=xishus[1])
                for (newbatch, newsave) in newstores:
                    if os.path.exists(newsave): continue
                    new2stores = func_get_segment_batch(newbatch, newsave, xishu=xishus[2])
                    for (new2batch, new2save) in new2stores:
                        if os.path.exists(new2save): continue
                        response = func_get_response(new2batch, emos, modality, sleeptime, samplenum)
                        np.savez_compressed(new2save, gpt4v=response, names=new2batch)
                            

def func_analyze_gpt4v_outputs(gpt_path):
    """
    从单个 batch 的 `.npz` 里解析出逐样本预测序列（字符串形式）。

    解析策略与本目录其它脚本一致：
    - 通过替换/切分将文本拆成若干片段；
    - 抽取每段中括号 `[...]` 的内容作为该样本的 top-k 预测列表（字符串）。
    """
    
    names = np.load(gpt_path, allow_pickle=True)['names'].tolist()

    ## analyze gpt-4v
    store_results = []
    gpt4v = np.load(gpt_path, allow_pickle=True)['gpt4v'].tolist()
    gpt4v = gpt4v.replace("name",    "==========")
    gpt4v = gpt4v.replace("result",  "==========")
    gpt4v = gpt4v.split("==========")
    for line in gpt4v:
        if line.find('[') != -1:
            res = line.split('[')[1]
            res = res.split(']')[0]
            store_results.append(res)
    
    return names, store_results
    
def check_gpt4_performance(gpt4v_root):
    """
    遍历推理输出目录，检查每个 `.npz` 是否“names 数 == 解析出的结果数”。

    - 对齐成功：汇总到 whole_names/whole_gpt4vs
    - 对齐失败：打印并删除该文件，便于后续重新跑该 batch（本函数会有副作用）
    """
    error_num = 0
    whole_names, whole_gpt4vs = [], []
    for gpt_path in sorted(glob.glob(gpt4v_root + '/*')):
        names, gpt4vs = func_analyze_gpt4v_outputs(gpt_path)
        # print (f'number of samples: {len(names)} number of results: {len(gpt4vs)}')
        if len(names) == len(gpt4vs): 
            names = [os.path.basename(name) for name in names]
            whole_names.extend(names)
            whole_gpt4vs.extend(gpt4vs)
        else:
            print (f'error batch: {gpt_path}. Need re-test!!')
            os.system(f'rm -rf {gpt_path}')
            error_num += 1
    # print (f'error number: {error_num}')
    return whole_names, whole_gpt4vs

def func_remove_dulpicate(whole_names, whole_gpt4vs):
    """按第一次出现去重（同一样本可能被重复预测/重复写入）。"""
    updata_names, update_gpt4vs = [], []
    for ii, name in enumerate(whole_names):
        if name not in updata_names:
            updata_names.append(whole_names[ii])
            update_gpt4vs.append(whole_gpt4vs[ii])
    return updata_names, update_gpt4vs

def func_remove_falsepreds(whole_names, whole_gpt4vs):
    """剔除空预测（例如请求失败/被拒识导致的空字符串）。"""
    updata_names, update_gpt4vs = [], []
    for ii, gpt4vs in enumerate(whole_gpt4vs):
        gpt4vs = gpt4vs.strip()
        if len(gpt4vs) > 1: # remove empty ones
            updata_names.append(whole_names[ii])
            update_gpt4vs.append(whole_gpt4vs[ii])
    return updata_names, update_gpt4vs

def get_results_and_update_label(gpt4v_root, label_path, store_path):
    """
    将 GPT-4V 预测与 GT 对齐，并计算 MOSI 的加权 F1（去除中性样本）。

    输入：
    - `label_path`: `select_samples` 生成的 label.csv（gt 为数值 val）
    - `gpt4v_root`: 推理输出目录（batch_*.npz / *_segment_*.npz）

    输出：
    - `store_path`: 写出 CSV（gt + gpt4v(top5, 逗号拼接)）

    指标：
    - top1 预测被粗映射为 -1/0/1：
      - 包含 'negative' -> -1（含 weakly negative）
      - 包含 'positive' ->  1（含 weakly positive）
      - 包含 'neutral'  ->  0
    - 然后过滤 `gt==0` 的样本，在二分类（gt>0 vs gt<0）上计算 weighted-F1（常记作 WAF）。
    """
    ## read label_path
    names  = func_read_key_from_csv(label_path, 'name')
    labels = func_read_key_from_csv(label_path, 'gt')
    print (f'sample number: {len(set(names))}')
    name2label = {}
    for ii in range(len(names)):
        name2label[names[ii]] = labels[ii]
    
    ## read prediction
    whole_names, whole_gpt4vs = check_gpt4_performance(gpt4v_root)
    whole_names = [name.rsplit('.', 1)[0] for name in whole_names] # remove type
    whole_names, whole_gpt4vs = func_remove_dulpicate(whole_names, whole_gpt4vs) # remove multiple predicted
    whole_names, whole_gpt4vs = func_remove_falsepreds(whole_names, whole_gpt4vs) # remove remove false preds
    print (f'sample number: {len(set(whole_names))}')
    assert len(whole_names) == len(set(whole_names))

    ## gain performance
    name2key = {}
    test_labels, test_preds = [], []
    for ii, name in enumerate(whole_names):
        gt = name2label[name]
        ## process for pred
        pred = whole_gpt4vs[ii]
        pred = [item for item in re.split('[\'\"]', pred) if item.strip() not in ['', ',']]
        if len(pred) != 5:
            print (whole_gpt4vs[ii])
        name2key[name] = [gt, ",".join(pred)]
        top1pred = pred[0]
        if top1pred.find('negative') != -1:
            test_preds.append(-1)
        elif top1pred.find('positive') != -1:
            test_preds.append(1)
        elif top1pred.find('neutral') != -1:
            test_preds.append(0)
        else:
            print ('Error: prediction contains unrecognized samples')
        test_labels.append(gt)

    # show statistics
    test_preds = np.array(test_preds)
    test_labels = np.array(test_labels)
    non_zeros = np.array([i for i, e in enumerate(test_labels) if e != 0]) # remove 0, and remove mask
    fscore = f1_score((test_labels[non_zeros] > 0), (test_preds[non_zeros] > 0), average='weighted')
    print ('gtp4v performance: %.2f' %(fscore*100))

    # save to csv
    keynames = ['gt', 'gpt4v']
    func_write_key_to_csv(store_path, whole_names, name2key, keynames)


def further_report_results(gpt4v_csv):
    """
    对齐后的 CSV 上做进一步统计：
    - GPT-4V 的 WAF（过滤 gt==0）
    - 随机猜测基线（{-1,1}）的 WAF（多次重复取均值）
    - 多数类猜测基线的 WAF
    """
    names = func_read_key_from_csv(gpt4v_csv, 'name')
    gts = func_read_key_from_csv(gpt4v_csv, 'gt')
    gpt4vs = func_read_key_from_csv(gpt4v_csv, 'gpt4v')
    print (f'sample number: {len(names)}')

    # gpt4v
    test_preds = []
    for ii in range(len(names)):
        top1pred = gpt4vs[ii].split(',')[0]
        if top1pred.find('negative') != -1:
            test_preds.append(-1)
        elif top1pred.find('positive') != -1:
            test_preds.append(1)
        elif top1pred.find('neutral') != -1:
            test_preds.append(0)
        else:
            print ('Error: prediction contains unrecognized samples')
    test_preds = np.array(test_preds)
    test_labels = np.array(gts)
    non_zeros = np.array([i for i, e in enumerate(test_labels) if e != 0]) # remove 0, and remove mask
    fscore = f1_score((test_labels[non_zeros] > 0), (test_preds[non_zeros] > 0), average='weighted')
    print ('gtp4v waf: %.2f' %(fscore*100))

    # random guess
    whole_wafs = []
    candidate_labels = [-1, 1]
    for repeat in range(10): # remove randomness
        test_preds = []
        for ii in range(len(names)):
            pred = candidate_labels[random.randint(0, len(candidate_labels)-1)]
            test_preds.append(pred)
        test_preds = np.array(test_preds)
        test_labels = np.array(gts)
        non_zeros = np.array([i for i, e in enumerate(test_labels) if e != 0]) # remove 0, and remove mask
        fscore = f1_score((test_labels[non_zeros] > 0), (test_preds[non_zeros] > 0), average='weighted')
        whole_wafs.append(fscore)
    print ('random guess waf: %.2f' %(np.mean(whole_wafs)*100))

    # frequent guess
    fake_gts = []
    for gt in gts:
        if gt > 0:
            fake_gt = 1
        elif gt < 0:
            fake_gt = -1
        fake_gts.append(fake_gt)
    label2count = func_label_distribution(fake_gts)
    labels, counts = [], []
    for label in label2count:
        labels.append(label)
        counts.append(label2count[label])
    majorlabel = labels[np.argmax(counts)]
    test_preds = np.array([majorlabel] * len(names))
    test_labels = np.array(gts)
    non_zeros = np.array([i for i, e in enumerate(test_labels) if e != 0]) # remove 0, and remove mask
    fscore = f1_score((test_labels[non_zeros] > 0), (test_preds[non_zeros] > 0), average='weighted')
    print ('frequent guess waf: %.2f' %(fscore*100))


# 多个gpt-4v的samplenum结果，只统计overlap sample的wf1得分，看看能不能减小方差
def overlap_report_results(gpt4v_paths):
    """
    用于分析“不同采样帧数/不同 run”之间的重叠样本表现。

    做法：
    - 找到所有 CSV 都包含的样本集合（overlap）
    - 仅在 overlap 上分别计算各 CSV 的 WAF
    目的：观察是否能通过 overlap 降低估计方差（脚本末尾注释表明收益不明显）。
    """

    # gain overlap names
    namecounts = {}
    for gpt4v_csv in gpt4v_paths:
        print (gpt4v_csv)
        names = func_read_key_from_csv(gpt4v_csv, 'name')
        gts = func_read_key_from_csv(gpt4v_csv, 'gt')
        gpt4vs = func_read_key_from_csv(gpt4v_csv, 'gpt4v')
        print (f'sample number: {len(names)}')

        # gpt4v
        test_preds = []
        for ii in range(len(names)):
            top1pred = gpt4vs[ii].split(',')[0]
            if top1pred.find('negative') != -1:
                test_preds.append(-1)
            elif top1pred.find('positive') != -1:
                test_preds.append(1)
            elif top1pred.find('neutral') != -1:
                test_preds.append(0)
        test_preds = np.array(test_preds)
        test_labels = np.array(gts)
        non_zeros = np.array([i for i, e in enumerate(test_labels) if e != 0]) # remove 0, and remove mask
        fscore = f1_score((test_labels[non_zeros] > 0), (test_preds[non_zeros] > 0), average='weighted')
        print ('gtp4v waf: %.2f' %(fscore*100))

        # store into namecounts
        for name in names:
            if name not in namecounts: namecounts[name] = 0
            namecounts[name] += 1
    
    # find has all predicted samples
    process_names = []
    for name in namecounts:
        if namecounts[name] == len(gpt4v_paths):
            process_names.append(name)
    print (f'process names: {len(process_names)}')
    for gpt4v_csv in gpt4v_paths:
        print (gpt4v_csv)
        names = func_read_key_from_csv(gpt4v_csv, 'name')
        gts = func_read_key_from_csv(gpt4v_csv, 'gt')
        gpt4vs = func_read_key_from_csv(gpt4v_csv, 'gpt4v')

        # gpt4v
        test_labels, test_preds = [], []
        for ii in range(len(names)):
            gt = gts[ii]
            name = names[ii]
            top1pred = gpt4vs[ii].split(',')[0]
            if name not in process_names: continue
            # post-process predictions
            if top1pred.find('negative') != -1:
                test_preds.append(-1)
            elif top1pred.find('positive') != -1:
                test_preds.append(1)
            elif top1pred.find('neutral') != -1:
                test_preds.append(0)
            test_labels.append(gt)
        test_preds = np.array(test_preds)
        test_labels = np.array(test_labels)
        print (f'sample number: {len(test_preds)}')
        non_zeros = np.array([i for i, e in enumerate(test_labels) if e != 0]) # remove 0, and remove mask
        fscore = f1_score((test_labels[non_zeros] > 0), (test_preds[non_zeros] > 0), average='weighted')
        print ('gtp4v waf: %.2f' %(fscore*100))


def plot_confusion_matrix(gpt4v_csv, save_path, fontsize, cmap):
    """
    绘制二分类（negative vs positive）的混淆矩阵。

    备注：
    - 会过滤掉 GT 为 0 的中性样本；
    - 预测侧把 neutral 当作 non-positive（`pred <= 0` 记为 negative），以便形成二分类矩阵。
    """
    names = func_read_key_from_csv(gpt4v_csv, 'name')
    gts = func_read_key_from_csv(gpt4v_csv, 'gt')
    gpt4vs = func_read_key_from_csv(gpt4v_csv, 'gpt4v')

    test_preds = []
    for ii in range(len(names)):
        top1pred = gpt4vs[ii].split(',')[0]
        if top1pred.find('negative') != -1:
            test_preds.append(-1)
        elif top1pred.find('positive') != -1:
            test_preds.append(1)
        elif top1pred.find('neutral') != -1:
            test_preds.append(0)
        else:
            print ('Error: prediction contains unrecognized samples')
    test_preds = np.array(test_preds)
    test_labels = np.array(gts)
    assert len(test_labels) == len(test_preds)
    print (f'raw sample number: {len(test_labels)}')
    
    emos = ['negative', 'positive']
    labels, preds = [], []
    for ii in range(len(test_labels)):

        if test_labels[ii] == 0:
            continue

        if test_labels[ii] > 0:
            labels.append('positive')
        elif test_labels[ii] < 0:
            labels.append('negative')

        if test_preds[ii] > 0:
            preds.append('positive')
        elif test_preds[ii] <= 0:
            preds.append('negative')

    assert len(labels) == len(preds)
    print (f'selected sample number: {len(labels)}')

    emo2idx = {}
    for idx, emo in enumerate(emos): emo2idx[emo] = idx
    labels = [emo2idx[label] for label in labels]
    preds = [emo2idx[pred] for pred in preds]
    target_names = [emo.lower() for emo in emos]
    func_plot_confusion_matrix(labels, preds, target_names, save_path, fontsize, cmap)


if __name__ == '__main__':
    # main 区域更像“实验运行记录/脚本笔记”，包含不同机器的路径、不同模态与 batch 切分策略的尝试。

    ## step1: pre-process for dataset [for multimodal dataset, firstly process on each modality]
    # data_root = '/share/home/lianzheng/chinese-mer-2023/dataset/cmumosi-process'
    # save_root = '/share/home/lianzheng/emotion-data/gpt4v-evaluation/cmumosi'
    # select_samples(data_root, save_root, 'video')
    # select_samples(data_root, save_root, 'text')

    ## step2: gain prediction results [ok Kang's machine]
    save_root = '/root/dataset/cmumosi'
    # modality, bsize, xishus = 'video', 8, [2,2,2]
    # modality, bsize, xishus = 'text', 20, [2,2,5]
    # modality, bsize, xishus = 'multi', 6, [2,3]
    # image_root = os.path.join(save_root, modality)
    # gpt4v_root = os.path.join(save_root, f'{modality}-gpt4v')
    # save_order = os.path.join(save_root, f'{modality}-order.npz')
    # for flag in ['flag1', 'flag2', 'flag3', 'flag4']:
    # for flag in ['flag1', 'flag2', 'flag3']:
    #     evaluate_performance_using_gpt4v(image_root, gpt4v_root, save_order, modality, bsize=bsize, batch_flag=flag, sleeptime=20, xishus=xishus)
    #     check_gpt4_performance(gpt4v_root)

    ## step4: 比较 gpt4v outputs 与 labels.cvs 的结果差异
    # for modality in ['video', 'text', 'multi']:
    #     label_path = os.path.join(save_root, 'label.csv')
    #     gpt4v_root = os.path.join(save_root, f'{modality}-gpt4v')
    #     store_path = os.path.join(save_root, f'label-gpt4v-{modality}.csv')
    #     get_results_and_update_label(gpt4v_root, label_path, store_path)

    # video: 686 -> 685 -> gpt4v performance: 51.17
    # text:  686 -> 685 -> gpt4v performance: 82.32
    # multi: 686 -> 682 -> gpt4v performance: 80.43

    ## 进一步分析结果并得到更多统计信息
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\cmumosi\label-gpt4v-multi.csv'
    # further_report_results(gpt4v_path)
    '''
    ssample number: 682
    gtp4v waf: 80.43
    random guess waf: 51.33
    frequent guess waf: 42.37
    '''

    ## 绘制混淆矩阵图，进一步分析GPT4V的预测结果
    gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\cmumosi\\label-gpt4v-multi.csv'
    save_path  = 'E:\\Dataset\\gpt4v-evaluation\\cmumosi\\confusion-cmumosi-multi.png'
    plot_confusion_matrix(gpt4v_path, save_path, fontsize=16, cmap=plt.cm.Oranges)
    

    #########################################################################
    ## 测试不同采样帧数的影响 => 仅测试 video [最多同时输入24张图片]
    #########################################################################
    ## gpt4v prediction
    # for (modality, bsize, xishus, samplenum) in [
    #                                              ('video', 8, [2, 2, 2], 2),
    #                                              ('video', 8, [2, 2, 2], 3), # default
    #                                              ('video', 6, [2, 3],    4),
    #                                              ('video', 3, [3],       8),
    #                                             #  ('video', 1, [],       16),
    #                                             #  ('video', 1, [],       24),
    #                                             ]:
    #     print (f'uniform sampled frames number: {samplenum}')
    #     if len(xishus) == 0:
    #         flags = ['flag1']
    #     elif len(xishus) == 1:
    #         flags = ['flag1', 'flag1', 'flag1', 'flag2']
    #     elif len(xishus) == 2:
    #         flags = ['flag1', 'flag1', 'flag1', 'flag2', 'flag2', 'flag3']
    #     elif len(xishus) == 3:
    #         flags = ['flag1', 'flag1', 'flag1', 'flag2', 'flag2', 'flag3', 'flag4']
    #     image_root = os.path.join(save_root, modality)
    #     gpt4v_root = os.path.join(save_root, f'{modality}-gpt4v-samplenum{samplenum}')
    #     save_order = os.path.join(save_root, f'{modality}-order-samplenum{samplenum}.npz')

    #     ## step1: process for each modality
    #     # for flag in flags:
    #     #     evaluate_performance_using_gpt4v(image_root, gpt4v_root, save_order, modality, bsize=bsize, 
    #     #                                      batch_flag=flag, sleeptime=20, xishus=xishus, samplenum=samplenum)
    #     #     check_gpt4_performance(gpt4v_root)
        
    #     ## step2: calculate results
    #     # label_path = os.path.join(save_root, 'label.csv')
    #     # store_path = os.path.join(save_root, f'label-gpt4v-{modality}-samplenum{samplenum}.csv')
    #     # get_results_and_update_label(gpt4v_root, label_path, store_path)
    #     '''
    #     uniform sampled frames number: 2
    #     sample number: 686
    #     sample number: 644
    #     gtp4v performance: 52.70

    #     uniform sampled frames number: 3
    #     sample number: 686
    #     sample number: 679
    #     gtp4v performance: 51.52

    #     uniform sampled frames number: 4
    #     sample number: 686
    #     sample number: 682
    #     gtp4v performance: 50.08

    #     uniform sampled frames number: 8
    #     sample number: 686
    #     sample number: 654
    #     gtp4v performance: 53.67
    #     '''
    
    ## 只统计所有预测结果都有的数据，在不同sample rate下的结果 => 结果还是差不多，比较随机，那我感觉没必要用这种overlap分析了
    # gpt4v_paths = glob.glob('E:\\Dataset\\gpt4v-evaluation\\cmumosi\\label-gpt4v-video-samplenum*.csv')
    # overlap_report_results(gpt4v_paths)
    r'''
    E:\Dataset\gpt4v-evaluation\cmumosi\label-gpt4v-video-samplenum2.csv
    sample number: 606
    gtp4v waf: 53.72
    E:\Dataset\gpt4v-evaluation\cmumosi\label-gpt4v-video-samplenum3.csv
    sample number: 606
    gtp4v waf: 52.56
    E:\Dataset\gpt4v-evaluation\cmumosi\label-gpt4v-video-samplenum4.csv
    sample number: 606
    gtp4v waf: 50.92
    E:\Dataset\gpt4v-evaluation\cmumosi\label-gpt4v-video-samplenum8.csv
    sample number: 606
    gtp4v waf: 53.37
    '''