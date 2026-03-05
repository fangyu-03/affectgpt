"""
RAF-DB（basic 子集）上的 GPT-4V 图像表情评测脚本（toolkit.gptv）。

该脚本用于在 RAF-DB 基础表情分类任务上评估通用大模型（如 GPT-4V）的 top-k 预测性能。
整体流程与本目录其它 `gptv/*` 脚本保持一致：

1) **样本构建**：`select_samples_for_RAFDB_basic`
   - 读取 `basic/EmoLabel/list_patition_label.txt`
   - 仅保留测试集样本（文件名以 `test_` 开头）
   - 拷贝图像到 `save_root/image/`，并生成 `save_root/label.csv`
2) **批量推理**：`evaluate_performance_using_gpt4v`
   - 按 batch 调用 `get_image_emotion_batch`
   - 支持断点续跑（存在 `.npz` 则跳过）
   - 支持失败 batch 的分段重试（flag1~flag4 + `xishus` 乘积约束）
   - 支持 `grey_flag=True` 的灰度图输入对比实验
3) **对齐评测与分析**：
   - `get_results_and_update_label`：解析 top5，计算 top1 accuracy，并写出 `label-gpt4v.csv`
   - `further_report_results`：随机猜/多数类猜基线
   - `plot_confusion_matrix` 或 `draw_confusion_matrix`：绘制混淆矩阵（两种实现）
   - `func_find_correct_samples`：导出正确/错误样本便于人工查看
   - `calculate_overlap_times`：比较 RGB 与灰度预测结果的一致性（重叠率）并绘制“预测-预测”混淆矩阵

注意：
- 这是实验/工具脚本，main 区域包含作者本地路径示例与实验记录。
- 运行时依赖 numpy/random/math/pandas 等常用库；当前文件顶部未显式导入它们，
  这里严格按“只添加注释、不改逻辑”的要求不补充导入。
"""

import os
import re
import glob
import tqdm
import shutil
from toolkit.utils.read_files import *
from toolkit.utils.chatgpt import get_image_emotion_batch
from toolkit.utils.functions import func_label_distribution, func_plot_confusion_matrix

# RAF-DB basic 标签文件里的类别 id -> 类别名映射（字符串 id）
id2emo = {'1': 'Surprise',
          '2': 'Fear',
          '3': 'Disgust',
          '4': 'Happiness',
          '5': 'Sadness',
          '6': 'Anger',
          '7': 'Neutral'}

# 本脚本评测的 7 类表情（与 RAF-DB basic 一致）
emos = ['Surprise', 'Fear', 'Disgust', 'Happiness', 'Sadness', 'Anger', 'Neutral']

def select_samples_for_RAFDB_basic(data_root, save_root):
    """
    从 RAF-DB basic 目录构建测试集评测输入与 `label.csv`。

    输入假设：
    - `data_root/basic/Image/original/original/`：原始图片目录
    - `data_root/basic/EmoLabel/list_patition_label.txt`：划分与标签（train_/test_ 前缀 + 类别 id）

    输出：
    - `save_root/image/`：拷贝的测试图片
    - `save_root/label.csv`：字段包含
      - gt: ground-truth 类别名（由 id2emo 映射）
      - gpt4v: 预留预测列（后续写入 top-k）
    """

    # save path
    save_csv = os.path.join(save_root, 'label.csv')
    save_image = os.path.join(save_root, 'image')
    if not os.path.exists(save_image): os.makedirs(save_image)

    # read data
    names, labels, gpt4vs = [], [], []
    image_root = os.path.join(data_root, 'basic/Image/original/original')
    label_path = os.path.join(data_root, 'basic/EmoLabel/list_patition_label.txt')
    lines = func_read_text_file(label_path)
    for line in lines:
        name, label = line.split()
        label = id2emo[label]
        
        # only save test
        if name.startswith('train_'): continue

        # for image
        input_path = os.path.join(image_root, name)
        save_path  = os.path.join(save_image, name)
        shutil.copy(input_path, save_path)

        # for label
        names.append(name)
        labels.append(label)
        gpt4vs.append('')

    name2key = {}
    for ii, name in enumerate(names):
        name2key[name] = [labels[ii], gpt4vs[ii]]
    keynames = ['gt', 'gpt4v']
    func_write_key_to_csv(save_csv, names, name2key, keynames)


# # 30 images may excceed the max token number of GPT-4V -> reduce to 20
# def evaluate_performance_using_gpt4v(image_root, save_root, save_order, bsize=20, batch_flag=True):
#     if not os.path.exists(save_root):
#         os.makedirs(save_root)
    
#     # shuffle image orders
#     if not os.path.exists(save_order):
#         image_paths = glob.glob(image_root + '/*')
#         indices = np.arange(len(image_paths))
#         random.shuffle(indices)
#         image_paths = np.array(image_paths)[indices]
#         np.savez_compressed(save_order, image_paths=image_paths)
#     else:
#         image_paths = np.load(save_order, allow_pickle=True)['image_paths']
#     print (f'process sample numbers: {len(image_paths)}') # 981

#     # split int batch [20 samples per batch]
#     batches = []
#     splitnum = math.ceil(len(image_paths) / bsize)
#     for ii in range(splitnum):
#         batches.append(image_paths[ii*bsize:(ii+1)*bsize])
#     print (f'process batch  number: {len(batches)}') # 50 batches
#     print (f'process sample number: {sum([len(batch) for batch in batches])}')
    
#     # generate predictions for each batch and store
#     for ii, batch in tqdm.tqdm(enumerate(batches)):
#         save_path = os.path.join(save_root, f'batch_{ii+1}.npz')
#         if os.path.exists(save_path): continue
#         if batch_flag:
#             response = get_image_emotion_batch(batch, emos)
#             np.savez_compressed(save_path, gpt4v=response, names=batch)
#         else: # error when batch process, then process for each sample
#             for jj, item in enumerate(batch):
#                 save_path = os.path.join(save_root, f'batch_{ii+1}_sample_{jj+1}.npz')
#                 if os.path.exists(save_path): continue
#                 response = get_image_emotion_batch([item], emos)
#                 np.savez_compressed(save_path, gpt4v=response, names=[item])


def func_get_segment_batch(batch, savename, xishu=2):
    """
    将一个 batch 切分为多个 segment，并为每个 segment 生成独立保存文件名。

    用途：
    - 当一次请求输入过多样本导致 token 超限或失败时，配合 flag2/flag3/flag4 进行逐级切分重试。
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
def evaluate_performance_using_gpt4v(image_root, save_root, save_order, bsize=20, batch_flag='flag1', sleeptime=0, grey_flag=False, xishus=[2,2,2]):
    """
    批量调用 GPT-4V 对 RAF-DB 测试图片进行预测，并保存 batch/segment 输出（`.npz`）。

    参数：
    - `image_root`: 输入图片目录（`select_samples_for_RAFDB_basic` 生成的 `image/`）
    - `save_root`: 输出目录（保存 batch_*.npz 或 *_segment_*.npz）
    - `save_order`: 保存/读取图片顺序的 `.npz`（保证可复现的 batch 划分）
    - `bsize`: batch 大小（受 token/成本限制）
    - `batch_flag`: 失败 batch 的处理策略
      - flag1：整 batch 一次请求
      - flag2/3/4：逐级切分 batch 为更小 segment 请求
    - `xishus`: 切分倍率列表（元素乘积必须等于 bsize）
    - `sleeptime`: 限流/降速（避免触发频率限制）
    - `grey_flag`: 是否将图片转为灰度后输入（用于对比灰度/RGB 对性能影响；具体实现由 `get_image_emotion_batch` 负责）

    保存格式（npz）：
    - `names`: 本次请求包含的图片路径列表
    - `gpt4v`: 原始响应文本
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
        # 保存顺序以保证复现实验（避免每次随机打乱导致指标波动）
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
            response = get_image_emotion_batch(batch, emos, sleeptime, grey_flag)
            np.savez_compressed(save_path, gpt4v=response, names=batch)
        elif batch_flag == 'flag2': # split and process # 10
            stores = func_get_segment_batch(batch, save_path, xishu=xishus[0])
            for (segbatch, segsave) in stores:
                if os.path.exists(segsave): continue
                response = get_image_emotion_batch(segbatch, emos, sleeptime, grey_flag)
                np.savez_compressed(segsave, gpt4v=response, names=segbatch)
        elif batch_flag == 'flag3': # split and process # 5
            stores = func_get_segment_batch(batch, save_path, xishu=xishus[0])
            for (segbatch, segsave) in stores:
                if os.path.exists(segsave): continue
                newstores = func_get_segment_batch(segbatch, segsave, xishu=xishus[1])
                for (newbatch, newsave) in newstores:
                    if os.path.exists(newsave): continue
                    response = get_image_emotion_batch(newbatch, emos, sleeptime, grey_flag)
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
                        response = get_image_emotion_batch(new2batch, emos, sleeptime, grey_flag)
                        np.savez_compressed(new2save, gpt4v=response, names=new2batch)
                            

def func_analyze_gpt4v_outputs(gpt_path):
    """
    从单个 `.npz`（batch/segment 输出）中解析逐样本预测序列（字符串形式）。

    约定：
    - `npz['gpt4v']` 为文本，其中每个样本通常对应一个 `[...]` 的 top-k 片段；
    - 通过字符串替换/切分提取中括号内容作为预测序列。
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
    汇总并检查推理输出目录下各 `.npz` 是否“names 数 == 解析出的结果数”。

    - 不一致：打印并删除该文件（便于重跑），该函数有副作用。
    - 一致：汇总到 `whole_names/whole_gpt4vs`。
    """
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
    return whole_names, whole_gpt4vs


def get_results_and_update_label(gpt4v_root, label_path, store_path):
    """
    将 GPT-4V 预测与 GT 对齐，计算 top1 accuracy，并写出带预测列的新 CSV。

    参数：
    - `gpt4v_root`: 推理输出目录（batch_*.npz / *_segment_*.npz）
    - `label_path`: GT 标签 CSV（`select_samples_for_RAFDB_basic` 生成的 label.csv）
    - `store_path`: 输出 CSV（gt + gpt4v(top-k, 逗号拼接)）

    解析约定：
    - 每个样本预测应返回 top5（`len(pred) != 5` 会打印原始输出便于排查）
    - top1 用于计算准确率；top-k 序列写入 CSV 便于后续分析/可视化
    """
    ## read label_path
    names  = func_read_key_from_csv(label_path, 'name')
    labels = func_read_key_from_csv(label_path, 'gt')
    print (f'sample number: {len(names)}') # 3068
    name2label = {}
    for ii in range(len(names)):
        name2label[names[ii]] = labels[ii]
    
    ## read prediction
    whole_names, whole_gpt4vs = check_gpt4_performance(gpt4v_root)
    print (f'sample number: {len(whole_names)}') # 3067

    ## gain acc
    acc = 0
    name2key = {}
    for ii, name in enumerate(whole_names):
        gt = name2label[name]
        ## process for pred
        pred = whole_gpt4vs[ii]
        pred = [item for item in re.split('[\'\"]', pred) if item.strip() not in ['', ',']]
        if len(pred) != 5:
            print (whole_gpt4vs[ii])
        ## calculate res
        top1pred = pred[0]
        if top1pred == gt:
            acc += 1
        name2key[name] = [gt, ",".join(pred)]
    print ('gtp4v performance: %.2f' %(acc/len(whole_names)*100))
    keynames = ['gt', 'gpt4v']
    func_write_key_to_csv(store_path, whole_names, name2key, keynames)


import itertools
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
def draw_confusion_matrix(label_path, save_path):
    """
    另一种混淆矩阵绘制实现（直接用 sklearn 的 confusion_matrix + matplotlib 标注数字）。

    输入：
    - `label_path`: 通常为 `label-gpt4v.csv`
      - gt: 字符串标签
      - gpt4v: 逗号分隔的 top-k 字符串（取第一个作为 top1）

    备注：
    - 与 `plot_confusion_matrix` 的区别：本函数在图中逐格写入了具体计数。
    - 会过滤掉预测不在 `emos` 内的样本。
    """

    # read inputs
    labels = func_read_key_from_csv(label_path, 'gt')
    preds  = func_read_key_from_csv(label_path, 'gpt4v')
    preds = [pred.split(',')[0] for pred in preds]
    print ('label: ', set(labels))
    print ('pred: ',  set(preds))
    print ('sample number: ', len(preds))

    # convert into idx
    newlabels, newpreds = [], []
    emo2id = {}
    for ii, emo in enumerate(emos): emo2id[emo] = ii
    for ii in range(len(labels)):
        if preds[ii] in emo2id:
            newlabels.append(emo2id[labels[ii]])
            newpreds.append(emo2id[preds[ii]])
    print (f'polish sample number: {len(newlabels)}')
    cm = confusion_matrix(newlabels, newpreds) # gain cm

    # plot confusion matric
    fig, ax = plt.subplots()
    target_names = emos
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    tick_marks = np.arange(len(target_names))
    plt.xticks(tick_marks, target_names, rotation=20, fontsize=10)
    plt.yticks(tick_marks, target_names, fontsize=10)
    plt.tight_layout()
    thresh = cm.max() / 2.
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j, i, format(cm[i, j]),
                 horizontalalignment="center",
                 fontsize = 10, 
                 color="white" if cm[i, j] > thresh else "black")
    plt.savefig(save_path, format='png')


def further_report_results(gpt4v_csv):
    """
    对齐评测后的 CSV 做进一步统计：
    - GPT-4V top1 accuracy
    - 随机猜测基线（多次重复取均值）
    - 多数类猜测基线
    """
    names = func_read_key_from_csv(gpt4v_csv, 'name')
    gts = func_read_key_from_csv(gpt4v_csv, 'gt')
    gpt4vs = func_read_key_from_csv(gpt4v_csv, 'gpt4v')

    acc = 0
    for ii in range(len(names)):
        gt = gts[ii]
        pred = gpt4vs[ii].split(',')[0]
        if pred == gt:
            acc += 1
    print (f'sample number: {len(names)}')
    print ('gpt4v acc: %.2f' %(acc/len(names)*100))
    
    # random guess
    whole_accs = []
    candidate_labels = list(set(gts))
    for repeat in range(10): # remove randomness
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
    绘制 7 类表情的混淆矩阵（复用工具函数 `func_plot_confusion_matrix`）。

    备注：
    - 若 top1 预测不在 `emos` 中会被跳过，避免异常预测污染矩阵。
    """
    names = func_read_key_from_csv(gpt4v_csv, 'name')
    gts = func_read_key_from_csv(gpt4v_csv, 'gt')
    gpt4vs = func_read_key_from_csv(gpt4v_csv, 'gpt4v')

    labels, preds = [], []
    for ii in range(len(names)):
        gt = gts[ii]
        pred = gpt4vs[ii].split(',')[0]
        if pred not in emos: continue
        labels.append(gt)
        preds.append(pred)
    print (f'whole sample number: {len(names)}')
    print (f'process sample number: {len(labels)}')

    emo2idx = {}
    for idx, emo in enumerate(emos): emo2idx[emo] = idx
    labels = [emo2idx[label] for label in labels]
    preds = [emo2idx[pred] for pred in preds]
    target_names = [emo.lower() for emo in emos]
    func_plot_confusion_matrix(labels, preds, target_names, save_path, fontsize, cmap)


def func_find_correct_samples(gpt4v_csv, image_root, store_root):
    """
    导出识别正确/错误的样本图片，便于人工查看案例。

    - 正确样本输出到 `{store_root}/true/`
    - 错误样本输出到 `{store_root}/false/`
    - 保存名中会包含 gt 与 top-k 预测序列，便于快速定位错误模式
    """
    names  = func_read_key_from_csv(gpt4v_csv, 'name')
    gts    = func_read_key_from_csv(gpt4v_csv, 'gt')
    gpt4vs = func_read_key_from_csv(gpt4v_csv, 'gpt4v')

    true_root = os.path.join(store_root, 'true')
    false_root = os.path.join(store_root, 'false')
    if not os.path.exists(true_root): os.makedirs(true_root)
    if not os.path.exists(false_root): os.makedirs(false_root)

    for ii in range(len(names)):
        gt = gts[ii]
        pred = gpt4vs[ii].split(',')[0]
        input_path = f'{image_root}/{names[ii]}'
        save_name = "_".join(gpt4vs[ii].split(','))
        if gt == pred:
            save_path = f'{true_root}/{names[ii][:-4]}_gt_{gt}_pred_{save_name}.jpg'
        else:
            save_path = f'{false_root}/{names[ii][:-4]}_gt_{gt}_pred_{save_name}.jpg'
        shutil.copy(input_path, save_path)


def calculate_overlap_times(rgb_path, grey_path, save_path):
    """
    统计 RGB 与灰度（grey_flag）两次推理结果的重叠/一致性，并绘制“预测-预测”混淆矩阵。

    输入：
    - `rgb_path`: RGB 推理得到的 `label-gpt4v.csv`
    - `grey_path`: 灰度推理得到的 `label-gpt4v-grey.csv`

    计算内容：
    - 有两次预测结果的样本数（satisfy_number）
    - 两次 top1 预测完全相同/不同的数量（same/diff）
    - 在两次预测都属于 `emos` 的样本上，绘制 RGB_pred vs Grey_pred 的混淆矩阵
    """
    # gain (name2gt, name2preds)
    name2gt = {}
    name2preds = {}
    for gpt4v_csv in [rgb_path, grey_path]:
        print (f'process on {gpt4v_csv}')
        gts    = func_read_key_from_csv(gpt4v_csv, 'gt')
        names  = func_read_key_from_csv(gpt4v_csv, 'name')
        gpt4vs = func_read_key_from_csv(gpt4v_csv, 'gpt4v')

        for ii, name in enumerate(names):
            gt = gts[ii]
            pred = gpt4vs[ii].split(',')[0]
            if name not in name2gt: name2gt[name] = []
            if name not in name2preds: name2preds[name] = []
            name2gt[name].append(gt)
            name2preds[name].append(pred)

    ## check
    satisfy_number = 0
    for name in name2gt:
        assert len(set(name2gt[name])) == 1
        if len(name2preds[name]) == 2:
            satisfy_number += 1
    print (f'whole number: {len(name2preds)}')  
    print (f'satisfy number: {satisfy_number}')

    ## calculate repeat times => 大于81%的重叠率
    same, diff = 0, 0
    for name in name2preds:
        preds = name2preds[name]
        if len(preds) == 2: # 有两个预测结果
            if len(set(preds)) == 1:
                same += 1
            elif len(set(preds)) == 2:
                diff += 1
    print (f'same number: {same}')
    print (f'diff number: {diff}')

    ## 绘制混淆矩阵图
    rgb_preds, grey_preds = [], []
    for name in name2preds:
        preds = name2preds[name]
        if len(preds) == 2: # 必须有两个预测结果
            if preds[0] not in emos or preds[1] not in emos:
                continue
            rgb_preds.append(preds[0])
            grey_preds.append(preds[1])
    print (f'filter number: {len(grey_preds)}')

    emo2idx = {}
    for idx, emo in enumerate(emos): emo2idx[emo] = idx
    rgb_preds  = [emo2idx[pred] for pred in rgb_preds]
    grey_preds = [emo2idx[pred] for pred in grey_preds]
    target_names = [emo.lower() for emo in emos]
    func_plot_confusion_matrix(rgb_preds, grey_preds, target_names, save_path, fontsize=12, cmap=plt.cm.Purples)


if __name__ == '__main__':
    # main 区域更像实验运行记录：包含数据预处理、推理、对齐评测、混淆矩阵、灰度对比与重叠率统计等步骤。

    ## step1: pre-process for dataset
    # rafdb_root = 'F:\\RAF-DB\\BUPT-ShanLi'
    # save_root  = 'E:\\Dataset\\gpt4v-evaluation\\rafdb-basic'
    # select_samples_for_RAFDB_basic(rafdb_root, save_root)

    ## step2: gain prediction results [ok Kang's machine]
    save_root = '/root/dataset/rafdb-basic'
    # image_root = os.path.join(save_root, 'image')
    # gpt4v_root = os.path.join(save_root, 'gpt4v')
    # save_order = os.path.join(save_root, 'image_order.npz')
    # evaluate_performance_using_gpt4v(image_root, gpt4v_root, save_order)
    # evaluate_performance_using_gpt4v(image_root, gpt4v_root, save_order, batch_flag=False) # 实在不行了，就逐个样本处理
    
    ## step3: 检查gpt4的生成结果 => 删除错误，其余重新测试 step2，[在step2/step3之间不断迭代，直到所有结果都正确为止]
    # => 只有一个样本有问题，主要原因的人物有点暴露，模型拒绝识别
    # gpt4v_root = os.path.join(save_root, 'gpt4v')
    # check_gpt4_performance(gpt4v_root)

    ## step4: 比较 gpt4v outputs 与 labels.cvs 的结果差异
    # gpt4v_root = os.path.join(save_root, 'gpt4v')
    # label_path = os.path.join(save_root, 'label.csv')
    # store_path = os.path.join(save_root, 'label-gpt4v.csv')
    # get_results_and_update_label(gpt4v_root, label_path, store_path)
    # 3068 => 3067 => gtp4v performance: 75.81
    # refuse to recognize: test_2617.jpg
    
    ## step5: draw confusion matrics
    # label_path = os.path.join(save_root, 'label-gpt4v.csv')
    # cm_path = os.path.join(save_root, 'cm.png')
    # draw_confusion_matrix(label_path, cm_path)

    ## 进一步分析结果并得到更多统计信息
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\rafdb-basic\\label-gpt4v.csv'
    # further_report_results(gpt4v_path)
    r'''
    sample number: 3067
    gpt4v acc: 75.81
    random guess acc: 14.57
    frequent guess acc: 38.64
    '''

    ## 绘制混淆矩阵图，进一步分析GPT4V的预测结果
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\rafdb-basic\\label-gpt4v.csv'
    # save_path  = 'E:\\Dataset\\gpt4v-evaluation\\rafdb-basic\\rafdb-basic-cm.png'
    # plot_confusion_matrix(gpt4v_path, save_path)

    ## 找到拒识样本，并分析拒识case
    # from toolkit.utils.functions import func_find_refused_samples
    # label_path = 'E:\\Dataset\\gpt4v-evaluation\\rafdb-basic\\label.csv'
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\rafdb-basic\\label-gpt4v.csv'
    # store_root = 'E:\\Dataset\\gpt4v-evaluation\\rafdb-basic\\refuse_samples'
    # image_root = 'E:\\Dataset\\gpt4v-evaluation\\rafdb-basic\\image'
    # func_find_refused_samples(label_path, gpt4v_path, image_root, store_root)

    ## 找到识别正确和识别错误样本并进行结果展示
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\rafdb-basic\\label-gpt4v.csv'
    # store_root = 'E:\\Dataset\\gpt4v-evaluation\\rafdb-basic\\correct_samples'
    # image_root = 'E:\\Dataset\\gpt4v-evaluation\\rafdb-basic\\image'
    # func_find_correct_samples(gpt4v_path, image_root, store_root)


    ## --------------------- 测试灰度图下的结果 ----------------------------
    ## case1: testing
    # bsize, xishus = 20, [2, 2, 5]
    # save_root = '/root/dataset/rafdb-basic'
    # image_root = os.path.join(save_root, 'image')
    # gpt4v_root = os.path.join(save_root, 'gpt4v-grey')
    # save_order = os.path.join(save_root, 'order-grey.npz')
    # for flag in ['flag1', 'flag1', 'flag1', 'flag2', 'flag2', 'flag3', 'flag4']:
    #     evaluate_performance_using_gpt4v(image_root, gpt4v_root, save_order, bsize=bsize, batch_flag=flag, sleeptime=20, grey_flag=True, xishus=xishus)
    #     check_gpt4_performance(gpt4v_root)
    
    ## case2: evaluation
    # label_path = os.path.join(save_root, 'label.csv')
    # store_path = os.path.join(save_root, 'label-gpt4v-grey.csv')
    # get_results_and_update_label(gpt4v_root, label_path, store_path)
    # 3068 -> 3068 -> gpt4v performance: 74.28 [it seems grey and rgb does not has much difference]

    ## 统计 grey and rgb 预测结果的重叠率
    rgb_path  = 'E:\\Dataset\\gpt4v-evaluation\\rafdb-basic\\label-gpt4v.csv'
    grey_path = 'E:\\Dataset\\gpt4v-evaluation\\rafdb-basic\\label-gpt4v-grey.csv'
    save_path = 'E:\\Dataset\\gpt4v-evaluation\\rafdb-basic\\rafdb-rgb-grey-cm.png'
    calculate_overlap_times(rgb_path, grey_path, save_path)
