"""
FERV39K（视频表情识别）数据集上的 GPT-4V 评测脚本（toolkit.gptv）。

该脚本将每个视频样本表示为“少量关键帧图片”，再调用 `get_video_emotion_batch` 做批量推理：

1) **样本构建**：读取 `label.csv`，并从每个样本的帧文件夹中取首/中/末 3 帧，
   拷贝到 `save_root/video/{new_id}/`，同时生成 `save_root/label.csv`。
   - 这里用 `func_random_name` 为每个样本生成新的短 id，避免原始名称潜在的特殊字符/重复问题。
2) **批量推理**：按 batch 调用 GPT-4V，并将响应保存为 `.npz`（支持断点续跑）。
   - 若 batch 过大导致失败/超限，可通过 `batch_flag` + `xishus` 将 batch 逐级切分成更小的 segment 重试。
3) **评测与分析**：解析 top-k（默认 top5），计算混淆矩阵、各类召回率、UAR/WAR，并提供基线与可视化。

指标说明：
- **WAR**：`trace/sum`（在该实现中等价于整体准确率）。
- **UAR**：各类别召回率（`diag/row_sum`）的平均值，更强调类别均衡。

注意：
- 该文件属于实验/工具脚本，main 区域包含不同采样帧数（samplenum）与重试策略的实验记录。
- 运行时依赖 numpy/pandas/random/math 等常用库；当前文件顶部未显式导入它们，
  这里严格按“只添加注释、不改逻辑”的要求不补充导入。
"""

import os
import re
import glob
import tqdm
import shutil
import string
from sklearn.metrics import confusion_matrix

from toolkit.utils.read_files import *
from toolkit.utils.chatgpt import get_video_emotion_batch
from toolkit.utils.functions import func_label_distribution, func_plot_confusion_matrix

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# FERV39K 的 7 类情绪候选集合（用于提示 GPT-4V 输出）
emos = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']
emo2idx = {}
for ii, emo in enumerate(emos):
    emo2idx[emo] = ii

def func_random_name(exist_names):
    """
    生成一个不与 `exist_names` 冲突的随机短字符串，用作样本新 id。

    备注：
    - 这里生成长度为 10 的字母数字串；
    - 若碰巧冲突，该函数会返回 None（调用处依赖冲突概率极低的假设）。
    """
    random_string = ''.join(random.choices(string.ascii_letters + string.digits, k=10))
    if random_string not in exist_names:
        return random_string

def func_random_copy_three_frames(video_root, save_root):
    """
    从 `video_root`（一个样本的帧文件夹）中选取首/中/末 3 帧并拷贝到 `save_root`。

    这里假设：
    - `video_root` 下是按时间顺序命名/可排序的帧文件；
    - 使用 `sorted(os.listdir(...))` 后取 [0, mid, -1] 近似均匀采样。
    """
    ## gain select frames
    frames = sorted(os.listdir(video_root))
    indexes = [0, int(len(frames)/2), len(frames)-1]
    select_frames = [frames[index] for index in indexes]

    ## copy into the tgt root
    if not os.path.exists(save_root):
        os.makedirs(save_root)
    for frame in select_frames:
        source_path = os.path.join(video_root, frame)
        target_path = os.path.join(save_root, frame)
        shutil.copy(source_path, target_path)
    
# 9847 samples
def select_samples(data_root, save_root):
    """
    构建 FERV39K 的评测输入与 `label.csv`。

    假设输入结构（由作者预处理产物决定）：
    - `data_root/3_ClipsforScenImages/{orig_name}/...`：每个样本的帧图片文件夹
    - `data_root/label.csv`：包含 `name`（原始样本名/文件夹名）与 `gt`（情绪标签）

    输出：
    - `save_root/video/{new_id}/...`：为每个样本拷贝 3 帧后的文件夹
    - `save_root/label.csv`：name 使用 `new_id`，包含 `gt` 与 `gpt4v`（占位）
    """
    
   # save path
    save_csv   = os.path.join(save_root, 'label.csv')
    save_video = os.path.join(save_root, 'video')
    if not os.path.exists(save_video): os.makedirs(save_video)

    # read data
    names, labels, gpt4vs = [], [], []
    image_root = os.path.join(data_root, '3_ClipsforScenImages')
    label_path = os.path.join(data_root, 'label.csv')
    df = pd.read_csv(label_path)
    for _, row in df.iterrows():
        name  = row['name']
        label = row['gt']
        # 为样本生成新 id，避免原始名称带来的路径/重复问题
        newname = func_random_name(names)
    
        # for video
        video_root = os.path.join(image_root, name)
        save_root  = os.path.join(save_video, newname)
        # 每个样本只保留 3 帧，降低后续多图输入的 token 与成本
        func_random_copy_three_frames(video_root, save_root)

        # for label
        names.append(newname)
        labels.append(label)
        gpt4vs.append('')

    name2key = {}
    for ii, name in enumerate(names):
        name2key[name] = [labels[ii], gpt4vs[ii]]
    keynames = ['gt', 'gpt4v']
    func_write_key_to_csv(save_csv, names, name2key, keynames)


def func_get_segment_batch(batch, savename, xishu=2):
    """
    将一个 batch 切分成多个 segment，并为每个 segment 生成独立的保存名。

    用于配合 `batch_flag`（flag2/flag3/flag4）进行逐级切分重试，以降低失败/超限概率。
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
    批量调用 GPT-4V 对样本文件夹进行推理，并保存 `.npz` 输出（支持断点续跑与分段重试）。

    参数：
    - `image_root`: 输入目录（通常为 `save_root/video/`，每个子目录是一个样本的帧图片文件夹）
    - `save_root`: 输出目录（保存 batch_*.npz 或 *_segment_*.npz）
    - `save_order`: 保存/读取样本顺序的 `.npz`（保证可复现的 batch 划分）
    - `bsize`: batch 大小
    - `batch_flag`: 失败 batch 的处理策略
      - flag1：整 batch 一次请求
      - flag2/3/4：将 batch 逐级切分成更小 segment 再分别请求
    - `xishus`: 切分倍率列表（元素乘积必须等于 bsize）
    - `sleeptime`: 限流/降速（避免触发频率限制）
    - `samplenum`: 传入 `get_video_emotion_batch` 的采样帧数参数（与本脚本“预拷贝 3 帧”的机制并存）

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
    从单个 `.npz`（batch/segment 输出）中解析逐样本预测序列（字符串形式）。

    约定：
    - `npz['gpt4v']` 是文本，其中包含形如 `[a, b, c, ...]` 的 top-k 预测片段；
    - 通过简单替换/切分提取中括号内容。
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

    GPT 输出可能出现拼写差异/不在候选集合内的类别；这些样本会在统计时被忽略。
    """
    #print (f'old number: {len(test_labels)}')
    new_labels, new_preds = [], []
    for ii in range(len(test_labels)):
        if test_preds[ii] in emo2idx:
            new_preds.append(emo2idx[test_preds[ii]])
            new_labels.append(emo2idx[test_labels[ii]])
    #print (f'new number: {len(new_labels)}')
    return new_labels, new_preds

def get_results_and_update_label(gpt4v_root, label_path, store_path):
    """
    将预测与 GT 对齐，并计算混淆矩阵、UAR/WAR 等指标，同时写出带预测列的 CSV。

    备注：
    - 这里不单独打印 top1 Accuracy，而是通过混淆矩阵导出的 WAR/UAR 评估整体表现。
    - 预测解析假设为 top5（`len(pred) != 5` 会打印原始输出用于排查）。
    """
    ## read label_path
    names  = func_read_key_from_csv(label_path, 'name')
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
    name2key = {}
    test_labels, test_preds = [], []
    for ii, name in enumerate(whole_names):
        gt = name2label[name]
        ## process for pred
        pred = whole_gpt4vs[ii]
        pred = [item for item in re.split('[\'\"]', pred) if item.strip() not in ['', ',']]
        if len(pred) != 5: # only print for error cases
            print (whole_gpt4vs[ii])
        top1pred = pred[0]
        name2key[name] = [gt, ",".join(pred)]
        test_labels.append(gt)
        test_preds.append(top1pred)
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
    绘制 7 类情绪的混淆矩阵。

    备注：若 top1 预测不在 `emos` 中会被跳过，避免异常预测污染矩阵。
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
    # main 区域主要是实验运行记录：不同 samplenum（抽帧数）与分段重试策略的对比。

    ###############################################
    ########## uniform select 2 frames ############
    ###############################################
    ## step1: pre-process for dataset [random sample 3 frames]
    # data_root = '/share/home/lianzheng/emotion-data/FERV39k'
    # save_root = '/share/home/lianzheng/emotion-data/gpt4v-evaluation/ferv39k'
    # select_samples(data_root, save_root)

    ## step2: gain prediction results [ok Kang's machine]
    # bsize, xishus, samplenum = 12, [2, 2, 3], 2 # reduce cost
    # save_root = '/root/dataset/ferv39k'
    # image_root = os.path.join(save_root, 'video')
    # gpt4v_root = os.path.join(save_root, 'gpt4v')
    # save_order = os.path.join(save_root, 'order.npz')
    # for flag in ['flag1', 'flag2', 'flag3', 'flag4']:
    # for flag in ['flag4']:
        # evaluate_performance_using_gpt4v(image_root, gpt4v_root, save_order, bsize=bsize, batch_flag=flag, sleeptime=20, samplenum=2, xishus=xishus)
        # check_gpt4_performance(gpt4v_root)

    ## step4: 比较 gpt4v outputs 与 labels.cvs 的结果差异
    # label_path = os.path.join(save_root, 'label.csv')
    # store_path = os.path.join(save_root, 'label-gpt4v.csv')
    # get_results_and_update_label(gpt4v_root, label_path, store_path)

    # 7847 -> 7538 -> gtp4v performance: 34.28 [这个少的有点多呀]
    r'''
    old number: 7538
    new number: 7536
    Confusion Matrix:
    [[ 131   12   29  137  930  122   73]
    [  18    8    6   54  301   47   15]
    [  11    3   38   40  243   59   15]
    [  15    6   11  614  697   52   26]
    [  55    5   25  232 1358  156   38]
    [  37   12   46   95  727  368   55]
    [  21    2   28   89  353   54   67]]
    Class Accuracies: ['9.14%', '1.78%', '9.29%', '43.21%', '72.66%', '27.46%', '10.91%']
    UAR: 24.92%, WAR: 34.29%
    '''

    ## 进一步分析结果并得到更多统计信息
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\ferv39k\\label-gpt4v.csv'
    # further_report_results(gpt4v_path)
    r'''
    sample number: 7538
    gpt4v => WAR: 34.29%, UAR: 24.92%
    random guess => WAR: 14.41%, UAR: 14.18%
    frequent guess => WAR: 24.79%, UAR: 14.29%
    '''
    
    ## 绘制混淆矩阵图，进一步分析GPT4V的预测结果
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\ferv39k\\label-gpt4v.csv'
    # save_path  = 'E:\\Dataset\\gpt4v-evaluation\\ferv39k\\ferv39k-cm.png'
    # plot_confusion_matrix(gpt4v_path, save_path)


    ###############################################
    ########## uniform select 3 frames ############
    ###############################################
    ## step2: gain prediction results [ok Kang's machine]
    # bsize, xishus = 8, [2, 2, 2] # reduce cost
    save_root = '/root/dataset/ferv39k'
    image_root = os.path.join(save_root, 'video')
    gpt4v_root = os.path.join(save_root, 'gpt4v-threeframe')
    save_order = os.path.join(save_root, 'order-threeframe.npz')
    # for flag in ['flag1', 'flag1', 'flag1', 'flag2', 'flag2', 'flag3', 'flag4']:
    #     evaluate_performance_using_gpt4v(image_root, gpt4v_root, save_order, bsize=bsize, batch_flag=flag, sleeptime=20, samplenum=3, xishus=xishus)
    #     check_gpt4_performance(gpt4v_root)

    ## step3: 比较 gpt4v outputs 与 labels.cvs 的结果差异
    # label_path = os.path.join(save_root, 'label.csv')
    # store_path = os.path.join(save_root, 'label-gpt4v-threeframe.csv')
    # get_results_and_update_label(gpt4v_root, label_path, store_path)
    r'''
    7847 -> 7784

    Confusion Matrix:
    [[ 219   29   45  147  757  165  117]
    [  27    8    6   76  243   77   26]
    [  23    4   58   35  203   76   31]
    [  11    8   11  850  492   54   31]
    [  70   11   21  330 1248  191   65]
    [  63   14   41   98  579  521   67]
    [  28    4   32  112  294   55  109]]
    Class Accuracies: ['14.81%', '1.73%', '13.49%', '58.34%', '64.46%', '37.67%', '17.19%']
    UAR: 29.67%, WAR: 38.72%
    '''

    ## 绘制混淆矩阵图，进一步分析GPT4V的预测结果
    gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\ferv39k\\label-gpt4v-threeframe.csv'
    save_path  = 'E:\\Dataset\\gpt4v-evaluation\\ferv39k\\confusion-ferv39k-threeframe.png'
    plot_confusion_matrix(gpt4v_path, save_path, fontsize=12, cmap=plt.cm.Greens)