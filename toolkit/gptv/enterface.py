"""
eNTERFACE 数据集上的 GPT-4V 视频表情评测脚本（toolkit.gptv）。

该脚本将“视频表情识别”转成“少量关键帧图片识别”：
1) **抽帧预处理**：从每个视频均匀采样少量帧（默认 3 帧：首/中/末），保存为一个样本文件夹。
2) **批量推理**：按 batch 调用 `get_video_emotion_batch`，并将每个 batch/segment 的响应保存为 `.npz`（断点续跑）。
3) **评测与分析**：解析 top5，计算 top1 Accuracy，并给出混淆矩阵、各类召回率、UAR/WAR 等。

指标说明：
- **Accuracy**：top1 与 GT 完全匹配的比例。
- **WAR**：`trace/sum`（在该实现中等价于整体准确率）。
- **UAR**：各类别召回率（`diag/row_sum`）的平均值，更强调类别均衡。

注意：
- 本文件属于实验/工具脚本，main 部分包含运行记录与不同帧数设置的对比。
- 运行时依赖 numpy/pandas/random/math 等常用库；当前文件顶部未显式导入它们，
  这里严格按“只添加注释、不改逻辑”的要求不补充导入。
"""

import os
import re
import cv2
import glob
import tqdm
from toolkit.utils.read_files import *
from toolkit.utils.chatgpt import get_video_emotion_batch
from sklearn.metrics import confusion_matrix
from toolkit.utils.functions import func_label_distribution, func_plot_confusion_matrix

# eNTERFACE 常用的 6 类离散情绪候选集合（用于提示 GPT-4V 输出）
emos = ['happiness', 'anger', 'disgust', 'fear', 'surprise', 'sadness']
emo2idx = {}
for ii, emo in enumerate(emos):
    emo2idx[emo] = ii

def func_uniform_sample_frames(video_path, save_root):
    """
    从视频中均匀采样少量帧，并保存为 jpg。

    输出目录结构：
    - `save_root/000000.jpg`
    - `save_root/000001.jpg`
    - `save_root/000002.jpg`

    备注：
    - 当前实现固定采样 3 帧（首/中/末），可在 main 的“2 帧/3 帧”实验中对比效果变化。
    """

    # read all frames
    frames = []
    cap = cv2.VideoCapture(video_path)
    while True:
        ret, frame = cap.read()
        if ret == False: break
        frames.append(frame)
    cap.release()
    
    ## gain select frames
    # 采样首帧/中间帧/末帧，尽量覆盖表情过程
    indexes = [0, int(len(frames)/2), len(frames)-1]
    select_frames = [frames[index] for index in indexes]

    ## copy into the tgt root
    if not os.path.exists(save_root):
        os.makedirs(save_root)
    for ii, frame in enumerate(select_frames):
        save_path = os.path.join(save_root, '%06d.jpg' %(ii))
        cv2.imwrite(save_path, frame)

def select_samples(data_root, save_root):
    """
    构建 eNTERFACE 的评测输入与 `label.csv`。

    假设输入结构（由作者预处理产物决定）：
    - `data_root/image/`：视频文件目录
    - `data_root/label.csv`：包含 `name`（视频文件名）与 `gt`（情绪标签）

    输出：
    - `save_root/video/{video_id}/000000.jpg ...`：每个视频抽帧后的图片文件夹（video_id 为去掉扩展名的 name）
    - `save_root/label.csv`：列为 `gt` 与 `gpt4v`（占位）
    """
    
   # save path
    save_csv   = os.path.join(save_root, 'label.csv')
    save_video = os.path.join(save_root, 'video')
    if not os.path.exists(save_video): os.makedirs(save_video)

    # read data
    names, labels, gpt4vs = [], [], []
    image_root = os.path.join(data_root, 'image')
    label_path = os.path.join(data_root, 'label.csv')
    df = pd.read_csv(label_path)
    for _, row in df.iterrows():
        name  = row['name']
        label = row['gt']
    
        # for video
        video_path = os.path.join(image_root, name)
        save_root  = os.path.join(save_video, name[:-4])
        # 将视频转换为“少量帧图片文件夹”，以适配 GPT-4V 多图输入
        func_uniform_sample_frames(video_path, save_root)

        # for label
        names.append(name)
        labels.append(label)
        gpt4vs.append('')
    print ('labels: ', set(labels))

    name2key = {}
    for ii, name in enumerate(names):
        name2key[name] = [labels[ii], gpt4vs[ii]]
    keynames = ['gt', 'gpt4v']
    func_write_key_to_csv(save_csv, names, name2key, keynames)


def func_get_segment_batch(batch, savename, xishu=2):
    """
    将一个 batch 切分成多个 segment，并为每个 segment 生成独立保存名。

    目的：
    - 当 batch 太大导致 token 超限或请求失败时，配合 flag2/flag3/flag4 进行逐级切分重试。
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
def evaluate_performance_using_gpt4v(image_root, save_root, save_order, bsize=20, batch_flag='flag1', sleeptime=0, samplenum=3, xishus=[2,2,2]):
    """
    批量调用 GPT-4V 并保存推理输出（支持断点续跑与失败 batch 的分段重试）。

    参数：
    - `image_root`: 输入目录（期望为 `save_root/video/`，每个子目录是一个样本的帧图片文件夹）
    - `save_root`: 输出目录（保存 batch_*.npz 或 *_segment_*.npz）
    - `save_order`: 保存/读取输入顺序的 `.npz`（保证可复现的 batch 划分）
    - `bsize`: batch 大小
    - `batch_flag`: 控制 batch 失败时的处理策略
      - flag1：整 batch 一次请求
      - flag2/3/4：逐级切分为更小 segment 分别请求
    - `xishus`: 切分倍率列表（元素乘积必须等于 bsize）
    - `sleeptime`: 限流/降速（避免触发频率限制）
    - `samplenum`: 传入 `get_video_emotion_batch` 的抽帧参数（与本文件预抽帧是两套机制）

    保存格式（npz）：
    - `names`: 本次请求包含的样本路径列表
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
            response = get_video_emotion_batch(batch, emos, sleeptime, samplenum)
            np.savez_compressed(save_path, gpt4v=response, names=batch)
        elif batch_flag == 'flag2': # split and process # 10
            stores = func_get_segment_batch(batch, save_path, xishu=xishus[0])
            for (segbatch, segsave) in stores:
                if os.path.exists(segsave): continue
                response = get_video_emotion_batch(segbatch, emos, sleeptime, samplenum)
                np.savez_compressed(segsave, gpt4v=response, names=segbatch)
        elif batch_flag == 'flag3': # split and process # 5
            stores = func_get_segment_batch(batch, save_path, xishu=xishus[0])
            for (segbatch, segsave) in stores:
                if os.path.exists(segsave): continue
                newstores = func_get_segment_batch(segbatch, segsave, xishu=xishus[1])
                for (newbatch, newsave) in newstores:
                    if os.path.exists(newsave): continue
                    response = get_video_emotion_batch(newbatch, emos, sleeptime, samplenum)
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
                        response = get_video_emotion_batch(new2batch, emos, sleeptime, samplenum)
                        np.savez_compressed(new2save, gpt4v=response, names=new2batch)
                            

def func_analyze_gpt4v_outputs(gpt_path):
    """
    从单个 `.npz`（batch/segment 输出）中解析逐样本预测列表（字符串形式）。

    解析策略与本目录其它脚本一致：
    - 通过简单字符串替换与切分，
    - 提取每段中括号 `[...]` 内的内容作为 top-k 预测序列片段。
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
    检查推理输出目录下每个 `.npz` 的“names 数 == 解析出的结果数”。

    - 对齐失败的文件会被删除（便于后续重跑），该函数有副作用。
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
    """按第一次出现去重（同一样本可能被重复预测/重复写入）。"""
    updata_names, update_gpt4vs = [], []
    for ii, name in enumerate(whole_names):
        if name not in updata_names:
            updata_names.append(whole_names[ii])
            update_gpt4vs.append(whole_gpt4vs[ii])
    return updata_names, update_gpt4vs

def func_remove_falsepreds(whole_names, whole_gpt4vs):
    """剔除空预测（例如请求失败/拒识导致的空字符串）。"""
    updata_names, update_gpt4vs = [], []
    for ii, gpt4vs in enumerate(whole_gpt4vs):
        gpt4vs = gpt4vs.strip()
        if len(gpt4vs) > 1: # remove empty ones
            updata_names.append(whole_names[ii])
            update_gpt4vs.append(whole_gpt4vs[ii])
    return updata_names, update_gpt4vs

def func_convert_to_index(test_labels, test_preds):
    """
    将标签字符串映射为类别索引，并过滤掉不在候选集合内的预测。

    GPT 输出可能出现拼写差异/非候选标签；这些样本在 WAR/UAR 统计时会被忽略。
    """
    # print (f'old number: {len(test_labels)}')
    new_labels, new_preds = [], []
    for ii in range(len(test_labels)):
        if test_preds[ii] in emo2idx:
            new_preds.append(emo2idx[test_preds[ii]])
            new_labels.append(emo2idx[test_labels[ii]])
    # print (f'new number: {len(new_labels)}')
    return new_labels, new_preds

def get_results_and_update_label(gpt4v_root, label_path, store_path):
    """
    对齐 GT 与预测，计算 Accuracy + 混淆矩阵 + UAR/WAR，并写出带预测列的 CSV。

    备注：
    - 预测解析假设为 top5（`len(pred) != 5` 会打印原始输出用于排查）。
    - label.csv 的 name 是视频文件名（如 xxx.mp4）；这里用 `name[:-4]` 去掉扩展名以对齐视频文件夹名。
    """
    ## read label_path
    names  = func_read_key_from_csv(label_path, 'name')
    names = [name[:-4] for name in names]
    labels = func_read_key_from_csv(label_path, 'gt')
    print (f'sample number: {len(names)}')
    name2label = {}
    for ii in range(len(names)):
        name2label[names[ii]] = labels[ii]
    
    ## read prediction
    whole_names, whole_gpt4vs = check_gpt4_performance(gpt4v_root)
    whole_names, whole_gpt4vs = func_remove_dulpicate(whole_names, whole_gpt4vs) # remove multiple predicted
    whole_names, whole_gpt4vs = func_remove_falsepreds(whole_names, whole_gpt4vs) # remove remove false preds
    print (f'sample number: {len(set(whole_names))}')
    assert len(whole_names) == len(set(whole_names))

    ## gain acc
    acc = 0
    name2key = {}
    test_preds, test_labels = [], []
    for ii, name in enumerate(whole_names):
        gt = name2label[name]
        ## process for pred
        pred = whole_gpt4vs[ii]
        pred = [item for item in re.split('[\'\"]', pred) if item.strip() not in ['', ',']]
        if len(pred) != 5: # only print for error cases
            print (whole_gpt4vs[ii])
        top1pred = pred[0]
        if top1pred == gt:
            acc += 1
        name2key[name] = [gt, ",".join(pred)]
        test_preds.append(top1pred)
        test_labels.append(gt)
    print ('Accuracy: %.2f' %(acc/len(whole_names)*100))
    keynames = ['gt', 'gpt4v']
    func_write_key_to_csv(store_path, whole_names, name2key, keynames)

    # using Sun's Metric
    test_labels, test_preds = func_convert_to_index(test_labels, test_preds)
    conf_mat = confusion_matrix(y_pred=test_preds, y_true=test_labels)
    print(f'Confusion Matrix:\n{conf_mat}')
    class_acc = conf_mat.diagonal() / conf_mat.sum(axis=1)
    print(f"Class Accuracies: {[f'{i:.2%}' for i in class_acc]}")
    uar = np.mean(class_acc)
    war = conf_mat.trace() / conf_mat.sum()
    print(f'UAR: {uar:.2%}, WAR: {war:.2%}')


def further_report_results(gpt4v_csv):
    """
    在对齐后的 CSV 上进一步统计：
    - GPT-4V 的 WAR/UAR
    - random guess（随机猜）基线
    - frequent guess（多数类猜）基线
    """
    names = func_read_key_from_csv(gpt4v_csv, 'name')
    gts = func_read_key_from_csv(gpt4v_csv, 'gt')
    gpt4vs = func_read_key_from_csv(gpt4v_csv, 'gpt4v')
    print (f'sample number: {len(names)}')

    # gpt4v
    test_preds = []
    for ii in range(len(names)):
        pred = gpt4vs[ii].split(',')[0]
        test_preds.append(pred)
    test_labels = gts
    test_labels, test_preds = func_convert_to_index(test_labels, test_preds)
    conf_mat = confusion_matrix(y_pred=test_preds, y_true=test_labels)
    class_acc = conf_mat.diagonal() / conf_mat.sum(axis=1)
    uar = np.mean(class_acc)
    war = conf_mat.trace() / conf_mat.sum()
    print(f'gpt4v => WAR: {war:.2%}, UAR: {uar:.2%}')

    # random guess
    whole_uars = []
    whole_wars = []
    candidate_labels = list(set(gts))
    for repeat in range(10): # remove randomness
        test_preds = []
        for ii in range(len(names)):
            pred = candidate_labels[random.randint(0, len(candidate_labels)-1)]
            test_preds.append(pred)
        test_labels = gts
        test_labels, test_preds = func_convert_to_index(test_labels, test_preds)
        conf_mat = confusion_matrix(y_pred=test_preds, y_true=test_labels)
        class_acc = conf_mat.diagonal() / conf_mat.sum(axis=1)
        uar = np.mean(class_acc)
        war = conf_mat.trace() / conf_mat.sum()
        whole_uars.append(uar)
        whole_wars.append(war)
    print(f'random guess => WAR: {np.mean(whole_wars):.2%}, UAR: {np.mean(whole_uars):.2%}')

    # frequent guess
    label2count = func_label_distribution(gts)
    labels, counts = [], []
    for label in label2count:
        labels.append(label)
        counts.append(label2count[label])
    majorlabel = labels[np.argmax(counts)]
    test_labels = gts
    test_preds = [majorlabel] * len(names)
    test_labels, test_preds = func_convert_to_index(test_labels, test_preds)
    conf_mat = confusion_matrix(y_pred=test_preds, y_true=test_labels)
    class_acc = conf_mat.diagonal() / conf_mat.sum(axis=1)
    uar = np.mean(class_acc)
    war = conf_mat.trace() / conf_mat.sum()
    print(f'frequent guess => WAR: {war:.2%}, UAR: {uar:.2%}')


def plot_confusion_matrix(gpt4v_csv, save_path, fontsize, cmap):
    """
    绘制 6 类情绪的混淆矩阵。

    备注：若 top1 预测不在 `emos` 中，会被跳过，避免异常预测污染矩阵。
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


if __name__ == '__main__':
    # main 更像实验运行记录：包含 2 帧 vs 3 帧，以及不同 batch 切分策略的对比。

    ###############################################
    ########## uniform select 2 frames ############
    ###############################################
    ## step1: pre-process for dataset [random sample 2 frames]
    # data_root = '/share/home/lianzheng/emotion-data/eNTERFACE'
    # save_root = '/share/home/lianzheng/emotion-data/gpt4v-evaluation/enterface'
    # select_samples(data_root, save_root)

    ## step2: gain prediction results [ok Kang's machine]
    # bsize, xishus, samplenum = 12, [2, 2, 3], 2 # reduce cost
    # save_root = '/root/dataset/enterface'
    # image_root = os.path.join(save_root, 'video')
    # gpt4v_root = os.path.join(save_root, 'gpt4v')
    # save_order = os.path.join(save_root, 'order.npz')
    # for flag in ['flag1', 'flag1', 'flag1', 'flag2', 'flag2', 'flag3', 'flag4']:
    #     evaluate_performance_using_gpt4v(image_root, gpt4v_root, save_order, bsize=bsize, batch_flag=flag, sleeptime=20, samplenum=2, xishus=xishus)
    #     check_gpt4_performance(gpt4v_root)

    ## step3: 比较 gpt4v outputs 与 labels.cvs 的结果差异
    # label_path = os.path.join(save_root, 'label.csv')
    # store_path = os.path.join(save_root, 'label-gpt4v.csv')
    # get_results_and_update_label(gpt4v_root, label_path, store_path)

    # 1287 -> 1287 -> 19.74
    r'''
    sample number: 1287
    Accuracy: 19.74
    old number: 1287
    new number: 1068
    Confusion Matrix:
    [[102  13   1   0   2  60]
    [ 50  15   3   1   5  98]
    [ 63  27  11   0   9  78]
    [ 55  24   6   2   3  96]
    [ 53  18   4   5  12  78]
    [ 37  12   8   1   4 112]]
    Class Accuracies: ['57.30%', '8.72%', '5.85%', '1.08%', '7.06%', '64.37%']
    UAR: 24.06%, WAR: 23.78%
    '''

    ###############################################
    ########## uniform select 3 frames ############
    ###############################################
    ## => change to 3-frame for further test
    ## step1: pre-process for dataset [random sample 2 frames]
    # data_root = '/share/home/lianzheng/emotion-data/eNTERFACE'
    # save_root = '/share/home/lianzheng/emotion-data/gpt4v-evaluation/enterface-threeframe'
    # select_samples(data_root, save_root)

    ## step2: gain prediction results [ok Kang's machine]
    bsize, xishus = 8, [2, 2, 2] # reduce cost
    save_root = '/root/dataset/enterface-threeframe'
    image_root = os.path.join(save_root, 'video')
    gpt4v_root = os.path.join(save_root, 'gpt4v')
    save_order = os.path.join(save_root, 'order.npz')
    # for flag in ['flag1', 'flag1', 'flag1', 'flag2', 'flag2', 'flag3', 'flag4']:
    #     evaluate_performance_using_gpt4v(image_root, gpt4v_root, save_order, bsize=bsize, batch_flag=flag, sleeptime=20, samplenum=3, xishus=xishus)
    #     check_gpt4_performance(gpt4v_root)

    ## step3: 比较 gpt4v outputs 与 labels.cvs 的结果差异
    # label_path = os.path.join(save_root, 'label.csv')
    # store_path = os.path.join(save_root, 'label-gpt4v.csv')
    # get_results_and_update_label(gpt4v_root, label_path, store_path)
    
    # 1287 -> 1287 -> 32.40
    r'''
    # => 可以看出，帧数增加，对于结果是有明显提升的
    Accuracy: 32.40
    old number: 1287
    new number: 1253
    Confusion Matrix:
    [[155  14   7   0  13  21]
    [ 42  53  15   4  13  84]
    [ 60  46  32   3   9  61]
    [ 40  28  17   6  13 100]
    [ 52  29   7   8  30  81]
    [ 20  32   6   2   9 141]]
    Class Accuracies: ['73.81%', '25.12%', '15.17%', '2.94%', '14.49%', '67.14%']
    UAR: 33.11%, WAR: 33.28%
    '''

    ## 进一步分析结果并得到更多统计信息
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\enterface-threeframe\\label-gpt4v.csv'
    # further_report_results(gpt4v_path)
    r'''
    sample number: 1287
    gpt4v => WAR: 33.28%, UAR: 33.11%
    random guess => WAR: 16.87%, UAR: 16.87%
    frequent guess => WAR: 16.71%, UAR: 16.67%
    '''

    ## 绘制混淆矩阵图，进一步分析GPT4V的预测结果
    gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\enterface-threeframe\\label-gpt4v.csv'
    save_path  = 'E:\\Dataset\\gpt4v-evaluation\\enterface-threeframe\\enterface-threeframe-cm.png'
    plot_confusion_matrix(gpt4v_path, save_path)