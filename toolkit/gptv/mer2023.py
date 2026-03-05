"""
MER2023 数据集（test1）上的 GPT-4V/LLM 推理评测脚本（toolkit.gptv）。

该脚本用于评估通用大模型在 MER2023 离散情绪分类任务上的表现，并支持多种输入模态：
- **video**：直接输入视频（由 `get_video_emotion_batch` 内部抽帧组织多图输入）
- **audio**：从视频提取音频并生成 mel-spectrogram 图片（.jpg），再按“图像情绪识别”方式推理
- **text**：输入中文转写（保存为 .npy，后续由 `get_text_emotion_batch` 读取/组织请求）
- **multi**：同时输入视频 + 文本（由 `get_multi_emotion_batch` 组织多模态请求）

典型工作流：
1) `select_samples`：从 test1 构建评测输入文件（按模态落盘）并生成 `label.csv`
2) `evaluate_performance_using_gpt4v`：按 batch 推理并保存 `.npz`（支持断点续跑；支持失败 batch 分段重试）
3) `get_results_and_update_label`：解析 top5，计算 top1 Accuracy，并写出带预测列的 CSV
4) `further_report_results`/`plot_confusion_matrix`：统计 weighted-F1（WAF）、随机/多数类基线、绘制混淆矩阵

注意：
- 该文件是实验/工具脚本，包含硬编码路径（如转写 CSV 的 Windows 路径）与多次实验记录。
- 运行时依赖 numpy/pandas/random/math 等常用库；当前文件顶部未显式导入它们，
  这里严格按“只添加注释、不改逻辑”的要求不补充导入。
"""

import os
import re
import glob
import tqdm
import shutil
import librosa
from toolkit.utils.read_files import *
from toolkit.utils.chatgpt import get_video_emotion_batch, get_text_emotion_batch, get_multi_emotion_batch
from toolkit.utils.functions import func_label_distribution, func_plot_confusion_matrix

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.metrics import f1_score

from toolkit.globals import config
# Windows 下可配置 ffmpeg 可执行文件路径（本文件中实际调用命令仍直接用 `ffmpeg`）
FFMPEG_PATH = config.PATH_TO_FFMPEG_Win

# MER2023 离散情绪候选集合（用于提示 GPT 输出；与部分数据标注中的 'surprise'/'surprised' 做兼容）
emos = ['worried', 'happy', 'neutral', 'angry', 'surprised', 'sad']
emo2idx = {}
for ii, emo in enumerate(emos):
    emo2idx[emo] = ii
# 标注/输出中可能出现 surprise，这里将其视为 surprised
emo2idx['surprise'] = emo2idx['surprised'] 

# 将视频中的音频提取出来并转换成 mel-spectrogram 图片（用于 audio 模态评测）
def func_video_to_melspec(video_path, mel_path):
    """
    从 `video_path` 提取音频，生成 mel-spectrogram 并保存为 `mel_path`（.jpg）。

    具体步骤：
    - 调用 ffmpeg 将视频转成临时 wav
    - 使用 librosa 加载、重采样到 16kHz，并裁剪到最长 10 秒
    - 计算 mel-spectrogram，转 dB 后用 matplotlib 保存为无坐标轴图片
    - 删除临时 wav

    备注：
    - 这是将“音频情绪识别”转成“图像情绪识别”的一种工程化做法，便于复用图像入口的提示词/解析逻辑。
    """

    sample_rate=16000
    maxlen = 10 * sample_rate
    audio_path = mel_path[:-4] + '.wav'

    cmd = f"ffmpeg -i {video_path} {audio_path}"
    os.system(cmd)

    # read audio
    waveform, sr = librosa.load(audio_path)
    waveform = librosa.resample(waveform, sr, sample_rate)
    print ('waveform shape:', waveform.shape)

    # too long then clip, maxlen=10s
    if len(waveform) > maxlen:
        waveform = waveform[:maxlen]

    # change to melspec
    mel_spec = librosa.feature.melspectrogram(y=waveform, sr=sample_rate)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    plt.figure(figsize=(10, 4))
    plt.imshow(mel_spec_db, aspect='auto', origin='lower')
    plt.axis('off') # 关闭坐标轴
    plt.savefig(mel_path, bbox_inches='tight', pad_inches=0)
    
    # remove temp file
    os.remove(audio_path)


# test1: totally 411 samples
def select_samples(data_root, save_root, modality):
    """
    为 MER2023(test1) 构建指定模态的评测输入与 `label.csv`。

    参数：
    - `data_root`: MER2023 数据根目录（脚本假设存在 `test1/` 与 `test1-label.csv`）
    - `save_root`: 输出根目录（会生成 `label.csv` 与 `{modality}/` 子目录）
    - `modality`: 'audio'/'video'/'text'

    输出：
    - video: 拷贝视频到 `{save_root}/video/`
    - audio: 为每个视频生成 mel-spectrogram jpg 到 `{save_root}/audio/`
    - text : 将转写保存为 `.npy` 到 `{save_root}/text/`
    - label.csv: 记录 name->(gt,gpt4v占位)

    备注：
    - 转写来源 CSV（`transcription-engchi-polish.csv`）的路径在本脚本中为硬编码示例。
    - 视频后缀可能为 `.avi` 或 `.mp4`，这里做了 fallback 选择。
    """
    
    assert modality in ['audio', 'video', 'text']
    
    # save path
    save_csv = os.path.join(save_root, 'label.csv')
    save_video = os.path.join(save_root, modality)
    if not os.path.exists(save_video): os.makedirs(save_video)

    # gain name2tran
    name2tran = {}
    # 这里是作者本地预处理产物的路径示例；需要根据实际环境调整
    trans_path = 'E:\\Dataset\\mer2023-dataset-process\\transcription-engchi-polish.csv'
    names = func_read_key_from_csv(trans_path, 'name')
    trans = func_read_key_from_csv(trans_path, 'chinese')
    for ii in range(len(names)):
        name2tran[names[ii]] = trans[ii]
    
    # read data
    names, labels, gpt4vs = [], [], []
    video_root = os.path.join(data_root, 'test1')
    label_path = os.path.join(data_root, 'test1-label.csv')
    df = pd.read_csv(label_path)
    for _, row in df.iterrows():
        name = row['name']
        label = row['discrete']
        tran = name2tran[name]
        
        # get video_path
        video_path1 = os.path.join(video_root, name + '.avi')
        video_path2 = os.path.join(video_root, name + '.mp4')
        if os.path.exists(video_path1):
            video_path = video_path1
        else:
            video_path = video_path2
        videoname = os.path.basename(video_path)

        # get save_path
        if modality == 'video':
            save_path = os.path.join(save_video, videoname)
            shutil.copy(video_path, save_path)
        elif modality == 'audio':
            save_path = os.path.join(save_video, videoname[:-4] + '.jpg')
            func_video_to_melspec(video_path, save_path)
        elif modality == 'text':
            # 将转写保存为 numpy 对象，便于后续批量读取与组织请求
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
    统一封装三种推理入口：
    - video: `get_video_emotion_batch`（通常内部会从视频均匀采样 `samplenum` 帧）
    - text : `get_text_emotion_batch`
    - multi: `get_multi_emotion_batch`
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
    将一个 batch 切分成多个 segment，并为每个 segment 生成独立的保存文件名。

    用途：
    - 当一次请求输入过多样本导致 token 超限或失败时，可通过 `batch_flag`（flag2/3/4）
      逐级切分 batch 来提高成功率。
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

# # 30 images may excceed the max token number of GPT-4V -> reduce to 20
def evaluate_performance_using_gpt4v(image_root, save_root, save_order, modality, bsize=20, batch_flag='flag1', sleeptime=0, xishus=[2,2,2], samplenum=3):
    """
    批量推理并将结果保存为 `.npz`（支持断点续跑与分段重试）。

    参数：
    - `image_root`: 输入目录（video/audio/text 对应不同文件；multi 会重定向到同级 video 目录）
    - `save_root`: 输出目录（保存 batch_*.npz 或 *_segment_*.npz）
    - `save_order`: 保存/读取输入顺序的 `.npz`，用于复现 batch 划分
    - `modality`: 'video'/'text'/'multi'（audio 模态通常走 image_root=audio 目录 + modality='text' 不适用；此处保留作者原用法）
    - `bsize`: batch 大小
    - `batch_flag`: 失败 batch 的处理策略（flag1 整批；flag2/3/4 逐级切分）
    - `xishus`: 切分倍率列表（元素乘积必须等于 bsize）
    - `sleeptime`: 限流/降速
    - `samplenum`: 仅对 video 生效：均匀采样帧数

    保存格式（npz）：
    - `names`: 本次请求的样本路径列表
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
        # multi 模态请求通常需要 video + text；这里用 video 文件列表作为遍历基准
        image_root = os.path.split(image_root)[0] + '/video'

    # shuffle image orders
    if not os.path.exists(save_order):
        image_paths = glob.glob(image_root + '/*')
        indices = np.arange(len(image_paths))
        # 保存 order 以保证可复现实验（避免每次随机打乱导致结果波动）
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
    从单个 `.npz`（batch/segment 输出）解析出逐样本预测序列（字符串形式）。

    约定：
    - `npz['gpt4v']` 为文本，其中每个样本通常对应一个 `[...]` 的 top-k 片段；
    - 通过替换/切分提取中括号内容作为预测序列。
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
    将 GPT-4V 预测与 GT 对齐，计算 top1 Accuracy，并写出带预测列的新 CSV。

    解析约定：
    - 每个样本预测应返回 top5（`len(pred) != 5` 会打印原始输出便于排查）。
    - 推理保存的 names 是文件路径（如 xxx.mp4），这里用 `name[:-4]` 去掉扩展名与 label.csv 对齐。
    """
    ## read label_path
    names  = func_read_key_from_csv(label_path, 'name')
    labels = func_read_key_from_csv(label_path, 'gt')
    print (f'gt sample number: {len(names)}') # 411
    name2label = {}
    for ii in range(len(names)):
        name2label[names[ii]] = labels[ii]

    ## read prediction
    whole_names, whole_gpt4vs = check_gpt4_performance(gpt4v_root)
    whole_names = [name[:-4] for name in whole_names] # remove type
    print (f'pred sample number: {len(whole_names)}') # 411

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
        top1pred = pred[0]
        if top1pred == gt:
            acc += 1
        name2key[name] = [gt, ",".join(pred)]
    print ('gtp4v accuracy: %.2f' %(acc/len(whole_names)*100))
    keynames = ['gt', 'gpt4v']
    func_write_key_to_csv(store_path, whole_names, name2key, keynames)


def further_report_results(gpt4v_csv):
    """
    对齐评测后的 CSV 做进一步统计：
    - GPT-4V 的 weighted-F1（WAF, weighted-F1）
    - 随机猜测基线（多次重复取均值）
    - 多数类猜测基线

    备注：此处把字符串标签映射到 `emo2idx` 后计算 F1，属于典型 6 类离散情绪评测口径。
    """
    names = func_read_key_from_csv(gpt4v_csv, 'name')
    gts = func_read_key_from_csv(gpt4v_csv, 'gt')
    gpt4vs = func_read_key_from_csv(gpt4v_csv, 'gpt4v')
    print (f'sample number: {len(names)}')

    # gpt4v
    test_preds, test_labels = [], []
    for ii in range(len(names)):
        test_preds.append(emo2idx[gpt4vs[ii].split(',')[0]])
        test_labels.append(emo2idx[gts[ii]])
    fscore = f1_score(test_labels, test_preds, average='weighted')
    print ('gtp4v waf: %.2f' %(fscore*100))

    # random guess
    whole_wafs = []
    candidate_labels = emos
    for repeat in range(10): # remove randomness
        test_preds = []
        for ii in range(len(names)):
            pred = candidate_labels[random.randint(0, len(candidate_labels)-1)]
            test_preds.append(emo2idx[pred])
        test_preds = np.array(test_preds)
        fscore = f1_score(test_labels, test_preds, average='weighted')
        whole_wafs.append(fscore)
    print ('random guess waf: %.2f' %(np.mean(whole_wafs)*100))

    # frequent guess
    label2count = func_label_distribution(gts)
    labels, counts = [], []
    for label in label2count:
        labels.append(label)
        counts.append(label2count[label])
    majorlabel = emo2idx[labels[np.argmax(counts)]]
    test_preds = np.array([majorlabel] * len(names))
    fscore = f1_score(test_labels, test_preds, average='weighted')
    print ('frequent guess waf: %.2f' %(fscore*100))


def plot_confusion_matrix(gpt4v_csv, save_path, fontsize, cmap):
    """
    绘制 6 类情绪的混淆矩阵。

    备注：
    - 兼容 gt 中的 'surprise'（映射为 'surprised'）；
    - 若 top1 预测不在候选集合中，会被跳过以避免污染矩阵。
    """
    names = func_read_key_from_csv(gpt4v_csv, 'name')
    gts = func_read_key_from_csv(gpt4v_csv, 'gt')
    gpt4vs = func_read_key_from_csv(gpt4v_csv, 'gpt4v')

    emos = ['worried', 'happy', 'neutral', 'angry', 'surprised', 'sad']
    labels, preds = [], []
    for ii in range(len(names)):
        gt = gts[ii]
        if gt == 'surprise': gt = 'surprised'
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
    # main 区域更像实验运行记录：包含不同模态、不同 batch 切分策略、不同采样帧数的对比实验。

    ## step1: pre-process for dataset [for multimodal dataset, firstly process on each modality]
    # data_root = 'E:\\Dataset\\mer2023-dataset'
    # save_root = 'E:\\Dataset\\gpt4v-evaluation\\mer2023'
    # select_samples(data_root, save_root, 'video')
    # select_samples(data_root, save_root, 'audio')
    # select_samples(data_root, save_root, 'text')

    ## step2: gain prediction results [ok Kang's machine]
    save_root = '/root/dataset/mer2023'
    # for (modality, bsize, xishus) in [('video', 8, [2, 2, 2]),
    #                                   ('text', 20, [2, 2, 5]),
    #                                   ('multi', 6, [2, 3])]:
    #     if modality in ['video', 'text']:
    #         flags = ['flag1', 'flag1', 'flag1', 'flag2', 'flag2', 'flag3', 'flag4']
    #     else:
    #         flags = ['flag1', 'flag1', 'flag1', 'flag2', 'flag2', 'flag3']

    #     # process for each modality
    #     image_root = os.path.join(save_root, modality)
    #     gpt4v_root = os.path.join(save_root, f'{modality}-gpt4v')
    #     save_order = os.path.join(save_root, f'{modality}-order.npz')
    #     for flag in flags:
    #         evaluate_performance_using_gpt4v(image_root, gpt4v_root, save_order, modality, bsize=bsize, batch_flag=flag, sleeptime=20, xishus=xishus)
    #         check_gpt4_performance(gpt4v_root)

    ## step3: 比较 gpt4v outputs 与 labels.cvs 的结果差异
    # for modality in ['video', 'text', 'multi']:
    #     label_path = os.path.join(save_root, 'label.csv')
    #     store_path = os.path.join(save_root, f'label-gpt4v-{modality}.csv')
    #     gpt4v_root = os.path.join(save_root, f'{modality}-gpt4v')
    #     get_results_and_update_label(gpt4v_root, label_path, store_path)

    # 411 => mer2023-video: 411 gtp4v performance: 45.50
    # 411 => mer2023-text:  411 gtp4v performance: 34.06
    # 411 => mer2023-multi: 411 gtp4v performance: 63.50


    ## 进一步分析结果并得到更多统计信息
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\mer2023\label-gpt4v-multi.csv'
    # further_report_results(gpt4v_path)
    r'''
    sample number: 411
    gtp4v waf: 65.39
    random guess waf: 17.87
    frequent guess waf: 10.40
    '''

    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\mer2023\label-gpt4v-text.csv'
    # further_report_results(gpt4v_path)
    r'''
    sample number: 411
    gtp4v waf: 34.57
    '''

    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\mer2023\label-gpt4v-video.csv'
    # further_report_results(gpt4v_path)
    r'''
    sample number: 411
    gtp4v waf: 46.23
    '''

    ## 绘制混淆矩阵图，进一步分析GPT4V的预测结果
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\mer2023\\label-gpt4v-multi.csv'
    # save_path  = 'E:\\Dataset\\gpt4v-evaluation\\mer2023\\mer2023-multi-cm.png'
    # plot_confusion_matrix(gpt4v_path, save_path)


    #########################################################################
    ## 测试不同采样帧数的影响 => 仅测试 video [最多同时输入24张图片]
    #########################################################################
    ## gpt4v prediction
    for (modality, bsize, xishus, samplenum) in [
                                                 ('video', 8, [2, 2, 2], 2),
                                                 ('video', 8, [2, 2, 2], 3), # default
                                                 ('video', 6, [2, 3],    4),
                                                 ('video', 3, [3],       8),
                                                ]:
        print (f'uniform sampled frames number: {samplenum}')
        if len(xishus) == 1:
            flags = ['flag1', 'flag1', 'flag1', 'flag2']
        elif len(xishus) == 2:
            flags = ['flag1', 'flag1', 'flag1', 'flag2', 'flag2', 'flag3']
        elif len(xishus) == 3:
            flags = ['flag1', 'flag1', 'flag1', 'flag2', 'flag2', 'flag3', 'flag4']
        image_root = os.path.join(save_root, modality)
        gpt4v_root = os.path.join(save_root, f'{modality}-gpt4v-samplenum{samplenum}')
        save_order = os.path.join(save_root, f'{modality}-order-samplenum{samplenum}.npz')

        ## step1: process for each modality
        # for flag in flags:
        #     evaluate_performance_using_gpt4v(image_root, gpt4v_root, save_order, modality, bsize=bsize, 
        #                                      batch_flag=flag, sleeptime=20, xishus=xishus, samplenum=samplenum)
        #     check_gpt4_performance(gpt4v_root)
        
        ## step2: calculate results
        label_path = os.path.join(save_root, 'label.csv')
        store_path = os.path.join(save_root, f'label-gpt4v-{modality}-samplenum{samplenum}.csv')
        get_results_and_update_label(gpt4v_root, label_path, store_path)