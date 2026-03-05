"""
CK+（Cohn-Kanade Plus）表情数据集上的 GPT-4V 评测工具脚本（toolkit.gptv）。

该脚本用于“基于 GPT-4V 的图像表情识别”实验与分析，主要流程：

1) **样本构造**：从 CK+ 的 Emotion_labels 中读取情绪标签，过滤掉 neutral，
   并对每个 clip 取末尾若干帧（本实现取最后 3 帧）作为待评测图片样本。
2) **批量推理**：按 batch 调用 `get_image_emotion_batch()`，将响应保存为 `.npz`（支持断点续跑：存在则跳过）。
3) **结果解析/对齐评测**：解析 GPT 输出（约定返回 top5），与 GT 对齐计算 top-1 accuracy。
4) **统计与可视化**：随机猜/多数类猜基线、绘制混淆矩阵、拒识样本分析。

注意：
- 这是“研究脚本/工具脚本”，包含与本地路径、调用成本、失败重试相关的工程细节；
  与 AffectGPT 主框架（`my_affectgpt/`）无直接依赖关系。
- CK+ 原始标签包含 neutral；本脚本固定剔除 neutral，使任务变为 7 类分类（见 `emos`）。
- 本文件运行时依赖若干常用库（如 numpy/random/math 等）；当前文件顶部未显式导入它们，
  但在注释与函数中被使用。这里仅添加注释，不补充导入，以避免改变代码行为。
"""

import os
import re
import glob
import shutil
from toolkit.utils.read_files import *
from toolkit.utils.chatgpt import get_image_emotion_batch
from toolkit.utils.functions import func_label_distribution, func_plot_confusion_matrix

# CK+ 的原始情绪 id -> 标签字符串映射（来自 Emotion_labels 的编码约定）
id2emo = {  '0': 'neutral',
            '1': 'anger',
            '2': 'contempt',
            '3': 'disgust',
            '4': 'fear',
            '5': 'happy',
            '6': 'sadness',
            '7': 'surprise'}

# 本脚本评测的 7 类（剔除 neutral）
emos = ['anger', 'contempt', 'disgust', 'fear', 'happy', 'sadness', 'surprise']

def select_samples_for_ckplus(data_root, save_root):
    """
    从原始 CK+ 数据集中构建评测子集文件结构。

    输入：
    - `data_root`: CK+ 根目录（期望包含：
      - `extended-cohn-kanade-images/cohn-kanade-images/`：帧图片
      - `Emotion_labels/Emotion/`：每个 clip 的情绪标签 txt）
    - `save_root`: 输出根目录（会生成 `label.csv` 与 `image/`）

    输出：
    - `save_root/image/`: 拷贝后的帧图片（每个 clip 取最后 3 帧）
    - `save_root/label.csv`: 字段包含：
      - gt: ground-truth 情绪标签（7 类之一）
      - gpt4v: 预留字段（后续写入 GPT-4V 输出）

    备注：
    - 每个 clip 的标签文件通常只有 1 个 txt；若不是 1 个则跳过
    - 本实现过滤 neutral（`assert label != 'neutral'`）
    """

    # save path
    save_csv = os.path.join(save_root, 'label.csv')
    save_video = os.path.join(save_root, 'image')
    if not os.path.exists(save_video): os.makedirs(save_video)

    # read data
    names, labels, gpt4vs = [], [], []
    video_root = os.path.join(data_root, 'extended-cohn-kanade-images/cohn-kanade-images')
    label_root = os.path.join(data_root, 'Emotion_labels/Emotion')
    for speaker in os.listdir(label_root):
        for clip in os.listdir(label_root + '/' + speaker):
            label_paths = glob.glob(os.path.join(label_root, speaker, clip, '*.txt'))
            if len(label_paths) != 1: continue
            label_path = label_paths[0]
            label = id2emo[func_read_text_file(label_path)[0][0]]
            assert label != 'neutral'

            # 取最后 3 帧：通常更接近该 clip 的峰值表情（apex），也能将一个 clip 扩展成多张样本图
            frame_paths = glob.glob(os.path.join(video_root, speaker, clip, '*.png'))
            for frame_path in sorted(frame_paths)[-3:]:
                framename = os.path.basename(frame_path)
                save_path = os.path.join(save_video, framename)
                shutil.copy(frame_path, save_path)
                # for label
                names.append(framename)
                labels.append(label)
                gpt4vs.append('')

    # debug
    print (f'label numbers: {len(set(labels))}')
    name2key = {}
    for ii, name in enumerate(names):
        name2key[name] = [labels[ii], gpt4vs[ii]]
    keynames = ['gt', 'gpt4v']
    func_write_key_to_csv(save_csv, names, name2key, keynames)

# 30 images may excceed the max token number of GPT-4V -> reduce to 20
def evaluate_performance_using_gpt4v_ckplus(image_root, save_root, save_order, bsize=20):
    """
    批量调用 GPT-4V 对 CK+ 帧图片进行情绪预测，并保存中间结果。

    参数：
    - `image_root`: 图片目录（`select_samples_for_ckplus` 生成的 `image/`）
    - `save_root`: 保存推理结果的目录（存 `.npz`）
    - `save_order`: 保存/读取图片顺序的 `.npz`（用于保证可复现的 batch 划分）
    - `bsize`: 每个 batch 的图片数量（注释里提到过大可能超 token 限制）

    保存格式（npz）：
    - `names`: 本次请求包含的图片路径列表
    - `gpt4v`: GPT-4V 原始响应文本（通常包含每张图的 top-k 预测列表）
    """
    if not os.path.exists(save_root):
        os.makedirs(save_root)
    
    # shuffle image orders
    if not os.path.exists(save_order):
        image_paths = glob.glob(image_root + '/*')
        indices = np.arange(len(image_paths))
        # 这里依赖随机打乱，但通过保存 image_order.npz 保证后续复现实验时顺序一致
        random.shuffle(indices)
        image_paths = np.array(image_paths)[indices]
        np.savez_compressed(save_order, image_paths=image_paths)
    else:
        image_paths = np.load(save_order, allow_pickle=True)['image_paths']
    print (f'process sample numbers: {len(image_paths)}') # 981

    # split int batch [20 samples per batch]
    batches = []
    splitnum = math.ceil(len(image_paths) / bsize)
    for ii in range(splitnum):
        batches.append(image_paths[ii*bsize:(ii+1)*bsize])
    print (f'process batch  number: {len(batches)}') # 50 batches
    print (f'process sample number: {sum([len(batch) for batch in batches])}')
    
    # generate predictions for each batch and store
    for ii, batch in enumerate(batches):
        save_path = os.path.join(save_root, f'batch_{ii+1}.npz')
        if os.path.exists(save_path): continue
        response = get_image_emotion_batch(batch, emos)
        np.savez_compressed(save_path, 
                            gpt4v=response,
                            names=batch)


def func_analyze_gpt4v_outputs(gpt_path):
    """
    从单个 `.npz`（batch 输出）中解析出预测列表。

    假设：
    - `npz['gpt4v']` 是一段文本，其中包含形如 `[a, b, c, ...]` 的预测结果片段
    - 通过替换/切分字符串，提取中括号 `[...]` 内内容作为一条预测序列

    返回：
    - names: 图片路径列表（与保存时一致）
    - store_results: 解析出的字符串列表（每个元素对应一张图的预测序列片段）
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
    汇总并检查某个目录下的所有 batch 输出是否“数量对齐”。

    - 若某个 `.npz` 解析出的结果数与 names 数不一致，会打印该 batch 路径以便人工重跑。
    - 对正常 batch：汇总到 `whole_names/whole_gpt4vs`。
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
    return whole_names, whole_gpt4vs


def get_results_and_update_label(gpt4v_root, label_path, store_path):
    """
    将 GPT-4V 预测与 GT 对齐，计算 top-1 accuracy，并写出一个带预测列的新 CSV。

    参数：
    - `gpt4v_root`: 推理输出目录（含 batch_*.npz）
    - `label_path`: `select_samples_for_ckplus` 生成的 GT 标签 CSV
    - `store_path`: 输出 CSV（包含 gt + gpt4v 两列）

    解析约定：
    - 每个样本预测应返回 top5（`len(pred) != 5` 会打印原始输出便于排查）
    - top1 用于计算准确率；top-k 序列会以逗号拼接写入 CSV 便于后续分析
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
    print (f'sample number: {len(whole_names)}')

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
    print ('gtp4v performance: %.2f' %(acc/len(whole_names)*100))
    keynames = ['gt', 'gpt4v']
    func_write_key_to_csv(store_path, whole_names, name2key, keynames)


def further_report_results(gpt4v_csv):
    """
    对齐评测后的 CSV 进行进一步统计：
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
    绘制 7 类情绪的混淆矩阵。

    备注：
    - 若某些预测不在 `emos` 列表中，会被跳过（避免解析异常污染混淆矩阵）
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
    # main 区域更像“实验运行示例/笔记”，包含 Windows 与 Linux 路径示例，
    # 以及按步骤运行的注释（step1/step2/step3/step4/...）。

    ## step1: process for ck+
    # data_root = 'F:\\CK+'
    # save_root = 'E:\\Dataset\\gpt4v-evaluation\\ckplus'
    # select_samples_for_ckplus(data_root, save_root)

    ## step2: gain prediction results [ok Kang's machine]
    save_root = '/root/dataset/ckplus'
    # image_root = os.path.join(save_root, 'image')
    # gpt4v_root = os.path.join(save_root, 'gpt4v')
    # save_order = os.path.join(save_root, 'image_order.npz')
    # evaluate_performance_using_gpt4v_ckplus(image_root, gpt4v_root, save_order)

    ## step3: 检查gpt4的生成结果 => 删除错误，其余重新测试 step2
    # gpt4v_root = os.path.join(save_root, 'gpt4v')
    # check_gpt4_performance(gpt4v_root)

    ## step4: 比较 gpt4v outputs 与 labels.cvs 的结果差异
    # gpt4v_root = os.path.join(save_root, 'gpt4v')
    # label_path = os.path.join(save_root, 'label.csv')
    # store_path = os.path.join(save_root, 'label-gpt4v.csv')
    # get_results_and_update_label(gpt4v_root, label_path, store_path)
    # 981 => 981 => gtp4v performance: 69.72

    ## 进一步分析结果并得到更多统计信息
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\ckplus\\label-gpt4v.csv'
    # further_report_results(gpt4v_path)
    '''
    sample number: 981
    gpt4v acc: 69.72
    random guess acc: 14.61
    frequent guess acc: 25.38
    '''

    ## 绘制混淆矩阵图，进一步分析GPT4V的预测结果
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\ckplus\\label-gpt4v.csv'
    # save_path  = 'E:\\Dataset\\gpt4v-evaluation\\ckplus\\ckplus-cm.png'
    # plot_confusion_matrix(gpt4v_path, save_path)
    
    ## 找到拒识样本，并分析拒识case
    from toolkit.utils.functions import func_find_refused_samples
    label_path = 'E:\\Dataset\\gpt4v-evaluation\\ckplus\\label.csv'
    gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\ckplus\\label-gpt4v.csv'
    store_root = 'E:\\Dataset\\gpt4v-evaluation\\ckplus\\refuse_samples'
    image_root = 'E:\\Dataset\\gpt4v-evaluation\\ckplus\\image'
    func_find_refused_samples(label_path, gpt4v_path, image_root, store_root)