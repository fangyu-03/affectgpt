"""
ABSTRACT 数据集上的 GPT-4V 评测工具脚本（toolkit.gptv）。

该文件主要用于“基于 GPT-4V 的图片情绪识别”实验与分析，包含四类功能：

1) **数据预处理**：从原始 ABSTRACT 数据集中筛选“多数票唯一”的样本，拷贝图片并生成 `label.csv`
2) **批量推理**：按 batch 调用 `get_evoke_emotion_batch()`（OpenAI/GPT-4V 侧），将响应保存为 `.npz`
3) **结果解析/清洗/对齐评测**：解析 GPT 输出、去重、过滤空预测，并与 GT 对齐计算准确率等统计
4) **可视化**：绘制（情感极性）混淆矩阵与一些基线（随机猜/多数类猜）

注意：
- 这是一个“研究脚本/工具脚本”，包含较多与本地数据路径、调用成本、失败重试相关的工程细节；
  与 AffectGPT 主框架（`my_affectgpt/`）无直接依赖关系。
- 推理阶段会产生较多中间文件（batch_*.npz / segment_*.npz），设计上支持断点续跑：存在则跳过。
"""

import os
import re
import glob
import tqdm
import shutil
import string
from toolkit.utils.read_files import *
from toolkit.utils.functions import func_label_distribution, func_plot_confusion_matrix
from toolkit.utils.chatgpt import get_evoke_emotion_batch

# ABSTRACT 的 8 类情绪（原始标注投票对应顺序）
emos = ['Amusement', 'Anger', 'Awe', 'Content', 'Disgust', 'Excitement', 'Fear', 'Sad']
# 将 8 类映射到 2 类情感极性（用于 sentiment 级别评测/混淆矩阵）
emo2sen = { 'Amusement': 'positive',
            'Anger': 'negative',
            'Awe': 'positive',
            'Content': 'positive',
            'Disgust': 'negative',
            'Excitement': 'positive',
            'Fear': 'negative',
            'Sad': 'negative',
            }

def func_analyze_labels(counts):
    """
    将 8 维投票计数转成单一情绪标签。

    规则：
    - 若最大票数存在并列（maxcountnum > 1），认为“多数票不唯一”，返回空字符串（该样本会被过滤）
    - 否则返回最大票数对应的情绪名称（在全局 `emos` 中按索引取）
    """
    maxcount = max(counts)
    maxcountnum = 0
    for count in counts:
        if count == maxcount:
            maxcountnum += 1
    if maxcountnum > 1:
        return ""
    return emos[np.argmax(counts)]

def preprocess_dataset(data_root, save_root):
    """
    从原始 ABSTRACT 数据集中构建评测子集，并生成统一的 label 文件。

    输入：
    - `data_root`: 原始数据集根目录（期望包含 `image/` 与 `others/原始label/ABSTRACT_groundTruth.csv`）
    - `save_root`: 输出根目录（会生成 `label.csv` 与 `image/`）

    处理逻辑：
    - 只保留“多数票唯一”的样本（见 `func_analyze_labels`）
    - 将对应图片拷贝到 `save_root/image/`
    - 写出 `save_root/label.csv`，字段包含：
      - gt: ground-truth 情绪类别
      - gpt4v: 预留字段（后续写入 GPT-4V 输出）
    """
    # save path
    save_csv = os.path.join(save_root, 'label.csv')
    save_image = os.path.join(save_root, 'image')
    if not os.path.exists(save_image): os.makedirs(save_image)

    # read datat
    names, labels, gpt4vs = [], [], []
    image_root = os.path.join(data_root, 'image')
    label_path = os.path.join(data_root, 'others/原始label/ABSTRACT_groundTruth.csv')
    
    lines = func_read_text_file(label_path)[1:]
    for line in lines:
        name, counts = line.split(',', 1)
        name = name[1:-1]
        counts = [int(item) for item in counts.split(',')]
        assert len(counts) == len(emos)
        label = func_analyze_labels(counts)
        if label == '': continue
        if label == 'Content':
            print (max(counts)/sum(counts))

        # get video_path
        image_path = os.path.join(image_root, name)
        save_path = os.path.join(save_image, name)
        shutil.copy(image_path, save_path)
        
        # for label
        names.append(name)
        labels.append(label)
        gpt4vs.append('')

    print ('candidate labels: ', set(labels))
    print (f'sample number: {len(names)}')
    print (f'sample number: {len(set(names))}')
    print (func_label_distribution(labels))
    name2key = {}
    for ii, name in enumerate(names):
        name2key[name] = [labels[ii], gpt4vs[ii]]
    keynames = ['gt', 'gpt4v']
    func_write_key_to_csv(save_csv, names, name2key, keynames)


def func_get_segment_batch(batch, savename, xishu=2):
    """
    将一个 batch 进一步切分成多个 segment（用于降低单次请求 token/图片数量）。

    参数：
    - `batch`: 图片路径列表（或单个路径）
    - `savename`: 原始 batch 的保存名（如 `batch_*.npz`），segment 会在其基础上改名
    - `xishu`: 切分段数（例如 2 表示拆成 2 段，每段约为原 batch 的一半）

    返回：
    - List[(segbatch, segsave)]：每段的图片列表与对应保存路径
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
    
## 30 images may excceed the max token number of GPT-4V -> reduce to 20
def evaluate_performance_using_gpt4v(image_root, save_root, save_order, bsize=20, batch_flag='flag1', sleeptime=0, xishus=[2,2,2]):
    """
    批量调用 GPT-4V 对 ABSTRACT 图片进行情绪预测，并保存中间结果。

    参数：
    - `image_root`: 图片目录（包含全部待评测图片）
    - `save_root`: 保存推理结果的目录（存 `.npz`）
    - `save_order`: 保存/读取图片顺序的 `.npz`（用于保证可复现的 batch 划分）
    - `bsize`: 每个 batch 的图片数量（默认 20；注释中提到 30 可能超 token 限制）
    - `batch_flag`: 控制失败时的“分段重试策略”
      - flag1: 不分段，直接整批请求（bsize）
      - flag2/3/4: 逐级分段（配合 xishus），以减少单次请求的图片数
    - `sleeptime`: 每次请求的间隔（避免触发限流）
    - `xishus`: 分段系数列表；其乘积必须等于 bsize（用于把一个 batch 切到更小单元）

    保存格式：
    - `batch_*.npz` 或 `batch_*_segment_*.npz`
      - `names`: 本次请求包含的图片路径列表
      - `gpt4v`: GPT-4V 原始响应文本（通常包含按图片顺序的预测列表）
    """
    # params assert
    if len(xishus) == 1: assert batch_flag in ['flag1', 'flag2']
    if len(xishus) == 2: assert batch_flag in ['flag1', 'flag2', 'flag3']
    if len(xishus) == 3: assert batch_flag in ['flag1', 'flag2', 'flag3', 'flag4']
    multiple = 1
    for item in xishus: multiple *= item
    assert multiple == bsize

    # define save folder
    if not os.path.exists(save_root):
        os.makedirs(save_root)
    
    # shuffle image orders
    if not os.path.exists(save_order):
        image_paths = glob.glob(image_root + '/*')
        indices = np.arange(len(image_paths))
        # 这里依赖随机打乱，但通过保存 order.npz 保证后续复现实验时顺序一致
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
            response = get_evoke_emotion_batch(batch, emos, sleeptime)
            np.savez_compressed(save_path, gpt4v=response, names=batch)
        elif batch_flag == 'flag2': # split and process # 10
            stores = func_get_segment_batch(batch, save_path, xishu=xishus[0])
            for (segbatch, segsave) in stores:
                if os.path.exists(segsave): continue
                response = get_evoke_emotion_batch(segbatch, emos, sleeptime)
                np.savez_compressed(segsave, gpt4v=response, names=segbatch)
        elif batch_flag == 'flag3': # split and process # 5
            stores = func_get_segment_batch(batch, save_path, xishu=xishus[0])
            for (segbatch, segsave) in stores:
                if os.path.exists(segsave): continue
                newstores = func_get_segment_batch(segbatch, segsave, xishu=xishus[1])
                for (newbatch, newsave) in newstores:
                    if os.path.exists(newsave): continue
                    response = get_evoke_emotion_batch(newbatch, emos, sleeptime)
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
                        response = get_evoke_emotion_batch(new2batch, emos, sleeptime)
                        np.savez_compressed(new2save, gpt4v=response, names=new2batch)
                            

def func_analyze_gpt4v_outputs(gpt_path):
    """
    从单个 `.npz`（batch 或 segment）中解析出预测列表。

    假设：
    - `npz['gpt4v']` 是一个文本，其中以类似 `[a, b, c, ...]` 的形式包含预测结果
    - 通过替换/切分字符串，提取中括号中的内容作为每张图的预测序列

    返回：
    - names: 图片路径列表（与保存时一致）
    - store_results: 解析出的字符串列表（通常是每张图的 top-k 情绪序列的字符串片段）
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
    汇总并检查某个目录下的所有 batch/segment 输出是否“数量对齐”。

    - 若某个 `.npz` 解析出的结果数与 names 数不一致，视为坏 batch，会删除该文件以便后续重跑。
    - 对正常 batch：汇总到 `whole_names/whole_gpt4vs`。
    """
    error_num = 0
    whole_names, whole_gpt4vs = [], []
    for gpt_path in sorted(glob.glob(gpt4v_root + '/*')):
        names, gpt4vs = func_analyze_gpt4v_outputs(gpt_path)
        print (f'number of samples: {len(names)} number of results: {len(gpt4vs)}')
        if len(names) == len(gpt4vs): 
            names = [os.path.basename(name) for name in names]
            whole_names.extend(names)
            whole_gpt4vs.extend(gpt4vs)
        else:
            print (f'error batch: {gpt_path}. Need re-test!!')
            os.system(f'rm -rf {gpt_path}')
            error_num += 1
    print (f'error number: {error_num}')
    return whole_names, whole_gpt4vs


# ------ Performance Evaluation ------
def func_remove_dulpicate(whole_names, whole_gpt4vs):
    """按 name 去重（保留第一次出现的预测），用于清理重复 batch/segment 汇总结果。"""
    updata_names, update_gpt4vs = [], []
    for ii, name in enumerate(whole_names):
        if name not in updata_names:
            updata_names.append(whole_names[ii])
            update_gpt4vs.append(whole_gpt4vs[ii])
    return updata_names, update_gpt4vs

def func_remove_falsepreds(whole_names, whole_gpt4vs):
    """过滤空预测（长度<=1 的字符串），避免无效结果影响后续评测。"""
    updata_names, update_gpt4vs = [], []
    for ii, gpt4vs in enumerate(whole_gpt4vs):
        gpt4vs = gpt4vs.strip()
        if len(gpt4vs) > 1: # remove empty ones
            updata_names.append(whole_names[ii])
            update_gpt4vs.append(whole_gpt4vs[ii])
    return updata_names, update_gpt4vs

# test on three cases [只统计positive, negative的结果]
def get_results_and_update_label(gpt4v_root, label_path, store_path, posneg=True):
    """
    将 GPT-4V 预测与 GT 对齐，计算准确率，并写出一个带预测列的新 CSV。

    参数：
    - `gpt4v_root`: 推理输出目录（含 batch_*.npz / segment_*.npz）
    - `label_path`: GT 标签 CSV（由 preprocess_dataset 生成）
    - `store_path`: 输出 CSV（包含 gt + gpt4v 两列）
    - `posneg`: 若为 True，则将 8 类情绪映射到 2 类极性后再评测（sentiment-level）

    写出格式：
    - `name, gt, gpt4v`
      - gpt4v 列会保存“预测序列（逗号分隔）”，top1 用于计算准确率。
    """
    
    ## read prediction
    whole_names, whole_gpt4vs = check_gpt4_performance(gpt4v_root)
    whole_names, whole_gpt4vs = func_remove_dulpicate( whole_names, whole_gpt4vs) # remove dulpicate preds
    whole_names, whole_gpt4vs = func_remove_falsepreds(whole_names, whole_gpt4vs) # remove remove false preds
    print (f'pred sample number: {len(set(whole_names))}') # 589
    assert len(whole_names) == len(set(whole_names))
    name2gpt4v = {}
    for ii in range(len(whole_names)):
        name2gpt4v[whole_names[ii]] = whole_gpt4vs[ii]

    ## read label_path
    names  = func_read_key_from_csv(label_path, 'name')
    labels = func_read_key_from_csv(label_path, 'gt')
    print (f'gt sample number: {len(names)}') # 603
    name2gt = {}
    for ii in range(len(names)):
        name2gt[names[ii]] = labels[ii]

    ## gain acc
    acc = 0
    name2key = {}
    test_preds, test_labels = [], []
    for name in name2gpt4v:
        gt = name2gt[name]
        pred = name2gpt4v[name]
        pred = [item for item in re.split('[\'\"]', pred) if item.strip() not in ['', ',']]
        if len(pred) != 8: # only print for error cases
            print (name2gpt4v[name])
        top1pred = pred[0]
        # gain acc
        if posneg: # process on sentiment
            gt = emo2sen[gt]
            top1pred = emo2sen[top1pred]
        if top1pred == gt:
            acc += 1
        test_preds.append(top1pred)
        test_labels.append(gt)
        name2key[name] = [gt, ",".join(pred)]
    
    print (f'evaluate samples: {len(name2key)}')
    print ('acc performance: %.2f' %(acc/len(name2key)*100))
    print (func_label_distribution(test_labels))
    keynames = ['gt', 'gpt4v']
    save_names = [name for name in name2key]
    func_write_key_to_csv(store_path, save_names, name2key, keynames)


def further_report_results(gpt4v_csv):
    """
    对齐评测后的 CSV 进行进一步统计：
    - GPT-4V 的 sentiment-level 准确率
    - 随机猜测基线（多次重复取均值）
    - 多数类猜测基线
    """
    names = func_read_key_from_csv(gpt4v_csv, 'name')
    gts = func_read_key_from_csv(gpt4v_csv, 'gt')
    gpt4vs = func_read_key_from_csv(gpt4v_csv, 'gpt4v')

    acc = 0
    for ii in range(len(names)):
        gt = gts[ii]
        pred = emo2sen[gpt4vs[ii].split(',')[0]]
        if pred == gt:
            acc += 1
    print (f'sample number: {len(names)}')
    print ('gpt4v acc: %.2f' %(acc/len(names)*100))
    
    # random guess
    whole_accs = []
    for repeat in range(10): # remove randomness
        candidate_labels = list(set(gts)) # [positive, negative]
        acc = 0
        for ii in range(len(names)):
            pred = candidate_labels[random.randint(0, len(candidate_labels)-1)]
            if pred == gts[ii]:
                acc += 1
        whole_accs.append(acc/len(names)*100)
    print ('random guess acc: %.2f' %(np.mean(whole_accs)))

    # frequent guess
    label2count = func_label_distribution(gts)
    labels, counts = [], []
    for label in label2count:
        labels.append(label)
        counts.append(label2count[label])
    majorlabel = labels[np.argmax(counts)]
    acc = 0
    for ii in range(len(names)):
        pred = majorlabel
        if pred == gts[ii]:
            acc += 1
    print ('frequent guess acc: %.2f' %(acc/len(names)*100))


def plot_confusion_matrix(gpt4v_csv, save_path, fontsize, cmap):
    """
    绘制二分类（positive/negative）的混淆矩阵。

    参数：
    - `gpt4v_csv`: `get_results_and_update_label` 生成的 CSV
    - `save_path`: 输出图片路径
    - `fontsize`, `cmap`: 传递给绘图工具的显示参数
    """
    names = func_read_key_from_csv(gpt4v_csv, 'name')
    gts = func_read_key_from_csv(gpt4v_csv, 'gt')
    gpt4vs = func_read_key_from_csv(gpt4v_csv, 'gpt4v')

    labels, preds = [], []
    for ii in range(len(names)):
        gt = gts[ii]
        pred = emo2sen[gpt4vs[ii].split(',')[0]]
        labels.append(gt)
        preds.append(pred)
    print (f'sample number: {len(names)}')

    emos = ['negative', 'positive']
    emo2idx = {}
    for idx, emo in enumerate(emos): emo2idx[emo] = idx
    labels = [emo2idx[label] for label in labels]
    preds = [emo2idx[pred] for pred in preds]
    target_names = emos
    func_plot_confusion_matrix(labels, preds, target_names, save_path, fontsize, cmap)


if __name__ == '__main__':
    # 本文件的 main 区域更像“实验笔记/运行示例”，包含 Windows 与 Linux 路径示例，
    # 以及按步骤运行的注释（step1/step2/step4/...）。

    ## step1: rename for all samples
    # data_root = 'G:\\DataSets2.0\\Abstract'
    # save_root = 'E:\\Dataset\\gpt4v-evaluation\\abstract'
    # preprocess_dataset(data_root, save_root)

    ## step2: gain prediction results [ok Kang's machine]
    bsize, xishus = 20, [2, 2, 5] # reduce cost
    save_root = '/root/dataset/abstract'
    image_root = os.path.join(save_root, 'image')
    gpt4v_root = os.path.join(save_root, 'gpt4v')
    save_order = os.path.join(save_root, 'order.npz')
    # for flag in ['flag1', 'flag1', 'flag1', 'flag2', 'flag2', 'flag3', 'flag4']:
    #     evaluate_performance_using_gpt4v(image_root, gpt4v_root, save_order, bsize=bsize, batch_flag=flag, sleeptime=20, xishus=xishus)
    #     check_gpt4_performance(gpt4v_root)

    ## step4: 比较 gpt4v outputs 与 labels.cvs 的结果差异
    # label_path = os.path.join(save_root, 'label.csv')
    # store_path = os.path.join(save_root, 'label-gpt4v.csv')
    # get_results_and_update_label(gpt4v_root, label_path, store_path, posneg=True)
    # 229 -> 227 -> 71.81

    ## 进一步分析结果并得到更多统计信息
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\abstract\\label-gpt4v.csv'
    # further_report_results(gpt4v_path)
    '''
    sample number: 227
    gpt4v acc: 71.81
    random guess acc: 50.88
    frequent guess acc: 61.23
    '''
    
    ## 绘制混淆矩阵图，进一步分析GPT4V的预测结果
    gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\abstract\\label-gpt4v.csv'
    save_path  = 'E:\\Dataset\\gpt4v-evaluation\\abstract\\abstract-cm.png'
    plot_confusion_matrix(gpt4v_path, save_path)

