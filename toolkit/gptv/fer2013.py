"""
FER2013 / FERPlus 数据集上的 GPT-4V 图像表情评测脚本（toolkit.gptv）。

本文件主要面向 FERPlus（对 FER2013 的更高质量重标注版本）：
1) **样本选择**：读取 `fer2013new.csv`，仅选取 `Usage == PrivateTest` 的测试集样本。
2) **GT 生成**：FERPlus 提供每个样本在 8 类上的标注分布（计数/得票），这里取最大值得到单标签 GT。
3) **推理与落盘**：批量调用 `get_image_emotion_batch`，把每个 batch 的原始响应保存为 `.npz`（断点续跑）。
4) **对齐评测与分析**：解析 top5 预测，计算 top1 accuracy，并提供随机猜/多数类猜基线与混淆矩阵绘制。

注意：
- 该脚本属于研究/工具脚本，main 区域包含实验运行步骤与路径示例。
- 运行时依赖 numpy/pandas/random/math 等常用库；当前文件顶部未显式导入它们，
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

# 8 类情绪候选集合（FERPlus 的常见设置包含 contempt）
emos = ['neutral', 'happiness', 'surprise', 'sadness', 'anger', 'disgust', 'fear', 'contempt']

# 3589 - 15 (no face) = 3574 samples
# ferplus 提供了更加好的标签，对一些错误数据进行了删除
def select_samples_for_ferplus(data_root, save_root):
    """
    从 FERPlus 数据中构建测试集评测子集，并生成 `label.csv`。

    输入假设（由 FERPlus 目录结构决定）：
    - `data_root/fer+/fer+`：图片根目录（测试集在 `FER2013Test/` 子目录）
    - `data_root/fer+/fer+/fer2013new.csv`：包含 `Usage`、`Image name` 与 8 类得票列

    输出：
    - `save_root/image/`：拷贝后的测试图片
    - `save_root/label.csv`：字段包含
      - gt: 单标签 GT（取 8 类得票最大者）
      - gpt4v: 占位列（后续写入预测）

    备注：
    - 仅选择 `Usage == PrivateTest`（FERPlus 对应的测试集）。
    """
    
    # save path
    save_csv = os.path.join(save_root, 'label.csv')
    save_video = os.path.join(save_root, 'image')
    if not os.path.exists(save_video): os.makedirs(save_video)

    # read data
    names, labels, gpt4vs = [], [], []
    video_root = os.path.join(data_root, 'fer+/fer+')
    label_path = os.path.join(data_root, 'fer+/fer+/fer2013new.csv')
    df = pd.read_csv(label_path)
    for _, row in df.iterrows():
        datatype = row['Usage']
        name = row['Image name']
        if pd.isna(name): continue
        # FERPlus 提供每类得票/分布，这里按 argmax 取单标签用于 top1 评测
        emovals  = [row['neutral'], row['happiness'], row['surprise'], row['sadness'], row['anger'], row['disgust'], row['fear'], row['contempt']]
        label = emos[np.argmax(emovals)]

        # only save test set
        if datatype != 'PrivateTest': continue
        frame_path = os.path.join(video_root, 'FER2013Test', name)
        save_path = os.path.join(save_video, name)
        shutil.copy(frame_path, save_path)

        # for label
        names.append(name)
        labels.append(label)
        gpt4vs.append('')

    name2key = {}
    for ii, name in enumerate(names):
        name2key[name] = [labels[ii], gpt4vs[ii]]
    keynames = ['gt', 'gpt4v']
    func_write_key_to_csv(save_csv, names, name2key, keynames)


# 30 images may excceed the max token number of GPT-4V -> reduce to 20
def evaluate_performance_using_gpt4v(image_root, save_root, save_order, bsize=20, batch_flag=True):
    """
    批量调用 GPT-4V 对 FERPlus 测试图片进行情绪预测，并保存中间结果（npz）。

    参数：
    - `image_root`: 输入图片目录（`select_samples_for_ferplus` 生成的 `image/`）
    - `save_root`: 输出目录（保存 batch_*.npz）
    - `save_order`: 保存/读取图片顺序的 `.npz`，用于保证可复现的 batch 划分
    - `bsize`: batch 大小（注释提示 batch 太大会超 token；默认 20）
    - `batch_flag`:
      - True: 正常按 batch 请求
      - False: 当 batch 请求容易失败时，退化为逐样本请求（更稳但更慢/更贵）

    保存格式（npz）：
    - `names`: 本次请求的图片路径列表
    - `gpt4v`: 原始响应文本
    """
    if not os.path.exists(save_root):
        os.makedirs(save_root)
    
    # shuffle image orders
    if not os.path.exists(save_order):
        image_paths = glob.glob(image_root + '/*')
        indices = np.arange(len(image_paths))
        # 保存顺序以便复现实验（避免每次随机打乱导致指标波动）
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
    for ii, batch in tqdm.tqdm(enumerate(batches)):
        save_path = os.path.join(save_root, f'batch_{ii+1}.npz')
        if os.path.exists(save_path): continue
        if batch_flag:
            response = get_image_emotion_batch(batch, emos)
            np.savez_compressed(save_path, gpt4v=response, names=batch)
        else: # error when batch process, then process for each sample
            # 当批处理经常失败时，改为逐样本调用以降低单次请求 token 与失败概率
            for jj, item in enumerate(batch):
                save_path = os.path.join(save_root, f'batch_{ii+1}_sample_{jj+1}.npz')
                if os.path.exists(save_path): continue
                response = get_image_emotion_batch([item], emos)
                np.savez_compressed(save_path, gpt4v=response, names=[item])


def func_analyze_gpt4v_outputs(gpt_path):
    """
    从单个 `.npz`（batch 输出）中解析出逐样本预测序列（字符串形式）。

    约定：
    - `npz['gpt4v']` 是文本，其中包含形如 `[a, b, c, ...]` 的 top-k 预测片段；
    - 通过简单字符串切分提取中括号内容作为预测序列的原始字符串。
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

    - 若对齐失败：打印并删除该文件（便于后续重跑），该函数有副作用。
    - 若对齐成功：汇总到 `whole_names/whole_gpt4vs`。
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
    - `gpt4v_root`: 推理输出目录（batch_*.npz）
    - `label_path`: GT 标签 CSV（`select_samples_for_ferplus` 生成的 label.csv）
    - `store_path`: 输出 CSV（gt + gpt4v）

    解析约定：
    - 每个样本预测应返回 top5（`len(pred) != 5` 会打印原始输出便于排查）
    - 仅使用 top1 计算准确率；top-k 序列会以逗号拼接写入 CSV 便于后续分析
    """
    ## read label_path
    names  = func_read_key_from_csv(label_path, 'name')
    labels = func_read_key_from_csv(label_path, 'gt')
    print (f'sample number: {len(names)}') # 3573
    name2label = {}
    for ii in range(len(names)):
        name2label[names[ii]] = labels[ii]
    
    ## read prediction
    whole_names, whole_gpt4vs = check_gpt4_performance(gpt4v_root)
    print (f'sample number: {len(whole_names)}') # 3572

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
    绘制 8 类情绪的混淆矩阵。

    备注：
    - 若 top1 预测不在 `emos` 列表中，会被跳过（避免异常预测污染混淆矩阵）。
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
    # main 区域更像实验运行示例/记录，包含数据预处理、推理、对齐评测与可视化的步骤。

    ## step1: pre-process for dataset
    # data_root = 'F:\\FERPlus'
    # save_root = 'E:\\Dataset\\gpt4v-evaluation\\ferplus'
    # select_samples_for_ferplus(data_root, save_root)

    ## step2: gain prediction results [ok Kang's machine]
    # save_root = '/root/dataset/ferplus'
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
    # 3573 => 3572 => gtp4v performance: 64.25
    # refuse item: /root/dataset/ferplus/image/fer0033856.png => [so strange]

    ## 进一步分析结果并得到更多统计信息
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\ferplus\\label-gpt4v.csv'
    # further_report_results(gpt4v_path)
    '''
    sample number: 3572
    gpt4v acc: 64.25
    random guess acc: 12.61
    frequent guess acc: 35.75
    '''
    
    ## 绘制混淆矩阵图，进一步分析GPT4V的预测结果
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\ferplus\\label-gpt4v.csv'
    # save_path  = 'E:\\Dataset\\gpt4v-evaluation\\ferplus\\ferplus-cm.png'
    # plot_confusion_matrix(gpt4v_path, save_path)

    