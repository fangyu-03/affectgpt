"""
CASME（微表情）数据集上的 GPT-4V 评测工具脚本（toolkit.gptv）。

该脚本用于“基于 GPT-4V 的（微表情）图像情绪识别”实验与分析，整体模式与 `gptv/abstract.py` 类似：

1) **数据预处理**：读取原始 `label.csv`，过滤到目标标签集合（本文件当前配置为 4 类），拷贝图片并生成统一 `label.csv`
2) **批量推理**：按 batch 调用 `get_micro_emotion_batch()`，并将响应保存为 `.npz`（支持按 segment 分段重试）
3) **结果解析/清洗/对齐评测**：解析 GPT 输出、去重、过滤空预测，与 GT 对齐计算准确率，并可输出混淆矩阵与类准确率
4) **误差分析**：导出预测正确/错误样本、拒识样本等用于人工分析

注意：
- 这是“研究脚本/工具脚本”，包含与本地路径、调用成本、失败重试相关的工程细节；
  与 AffectGPT 主框架（`my_affectgpt/`）无直接依赖关系。
- 该文件中部分 `np.savez_compressed(...)` 行被注释掉：意味着你可能仅在调试/打印阶段使用，
  如需真正落盘中间结果，请按你的实验需求恢复这些保存语句（此处不改动原逻辑）。
- 本文件运行时依赖若干常用库（如 numpy/pandas/random/math 等）；当前文件顶部未显式导入它们，
  但在注释与函数中被使用。这里仅添加注释，不补充导入，以避免改变代码行为。
"""

import os
import re
import glob
import tqdm
import shutil
from sklearn.metrics import confusion_matrix

from toolkit.utils.read_files import *
from toolkit.utils.chatgpt import get_micro_emotion_batch
from toolkit.utils.functions import func_label_distribution, func_plot_confusion_matrix

# emos = ['happiness', 'disgust', 'sadness', 'surprise', 'fear', 'tenseness', 'repression', 'contempt']
# fouremos = ['tenseness', 'disgust', 'repression', 'surprise']
# 当前脚本默认只评测 4 类（将 CASME 的标签空间收缩到更稳定/可比的子集）
emos = ['tense', 'disgust', 'repression', 'surprise']

# 统一的情绪到索引映射（用于将字符串标签转为混淆矩阵/可视化所需的整数编码）
emo2idx = {}
for ii, emo in enumerate(emos):
    emo2idx[emo] = ii

def preprocess_dataset(data_root, save_root):
    """
    预处理 CASME 数据集：筛选目标类别并生成评测用文件结构。

    输入：
    - `data_root`: 原始数据根目录（期望包含 `image/` 与 `label.csv`）
      - label.csv 需至少包含列：`jpg_name`（文件名）与 `emotion`（字符串标签）
    - `save_root`: 输出根目录（会生成 `label.csv` 与 `image/`）

    输出：
    - `save_root/image/`: 拷贝后的图片
    - `save_root/label.csv`: 字段包含：
      - gt: ground-truth 情绪标签（在 `emos` 内）
      - gpt4v: 预留字段（后续写入 GPT-4V 输出）
    """
    # save path
    save_csv = os.path.join(save_root, 'label.csv')
    save_image = os.path.join(save_root, 'image')
    if not os.path.exists(save_image): os.makedirs(save_image)

    # read datat
    names, labels, gpt4vs = [], [], []
    image_root = os.path.join(data_root, 'image')
    label_path = os.path.join(data_root, 'label.csv')
    df = pd.read_csv(label_path)
    for _, row in df.iterrows():
        name = row['jpg_name']
        label = row['emotion']
        if label not in emos:
            continue

        # get video_path
        image_path = os.path.join(image_root, name)
        save_path = os.path.join(save_image, name)
        shutil.copy(image_path, save_path)
        
        # for label
        names.append(name)
        labels.append(label)
        gpt4vs.append('')

    print ('candidate labels: ', set(labels))
    '''
    {'tense': 71, 'repression': 40, 'disgust': 46, 'surprise': 21}
    '''
    print (func_label_distribution(labels))
    name2key = {}
    for ii, name in enumerate(names):
        name2key[name] = [labels[ii], gpt4vs[ii]]
    keynames = ['gt', 'gpt4v']
    func_write_key_to_csv(save_csv, names, name2key, keynames)


def func_get_segment_batch(batch, savename, xishu=2):
    """
    将一个 batch 切分成多个 segment（用于降低单次请求 token/图片数量）。

    参数：
    - `batch`: 图片路径列表（或单个路径）
    - `savename`: 原始 batch 的保存名（如 `batch_*.npz`），segment 会在其基础上改名
    - `xishu`: 切分段数（例如 2 表示拆成 2 段）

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
    批量调用 GPT-4V 对 CASME 图片进行情绪预测（4 类），并将中间结果保存为 `.npz`（若启用保存语句）。

    参数：
    - `image_root`: 图片目录
    - `save_root`: 保存推理结果的目录（存 `.npz`）
    - `save_order`: 保存/读取图片顺序的 `.npz`（用于保证可复现的 batch 划分）
    - `bsize`: 每个 batch 的图片数量
    - `batch_flag`: 控制失败时的“分段重试策略”
      - flag1: 不分段，整批请求（bsize）
      - flag2/3/4: 逐级分段（配合 xishus），以减少单次请求规模
    - `sleeptime`: 每次请求的间隔（用于限流/控制 token per minute）
    - `xishus`: 分段系数列表；其乘积必须等于 bsize

    保存格式（npz，若启用）：
    - `names`: 本次请求包含的图片路径列表
    - `gpt4v`: GPT-4V 原始响应文本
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
        # 这里依赖随机打乱；若保存 save_order，可用于后续复现实验时保持相同的 batch 划分
        random.shuffle(indices)
        image_paths = np.array(image_paths)[indices]
        # np.savez_compressed(save_order, image_paths=image_paths)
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
            response = get_micro_emotion_batch(batch, emos, sleeptime)
            # np.savez_compressed(save_path, gpt4v=response, names=batch)
        elif batch_flag == 'flag2': # split and process # 10
            stores = func_get_segment_batch(batch, save_path, xishu=xishus[0])
            for (segbatch, segsave) in stores:
                if os.path.exists(segsave): continue
                response = get_micro_emotion_batch(segbatch, emos, sleeptime)
                # np.savez_compressed(segsave, gpt4v=response, names=segbatch)
        elif batch_flag == 'flag3': # split and process # 5
            stores = func_get_segment_batch(batch, save_path, xishu=xishus[0])
            for (segbatch, segsave) in stores:
                if os.path.exists(segsave): continue
                newstores = func_get_segment_batch(segbatch, segsave, xishu=xishus[1])
                for (newbatch, newsave) in newstores:
                    if os.path.exists(newsave): continue
                    response = get_micro_emotion_batch(newbatch, emos, sleeptime)
                    # np.savez_compressed(newsave, gpt4v=response, names=newbatch)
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
                        response = get_micro_emotion_batch(new2batch, emos, sleeptime)
                        # np.savez_compressed(new2save, gpt4v=response, names=new2batch)
                            

def func_analyze_gpt4v_outputs(gpt_path):
    """
    从单个 `.npz`（batch 或 segment）中解析出预测列表。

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

def func_convert_to_index(test_labels, test_preds):
    """
    将字符串标签/预测转换为整数索引，并过滤掉不在 `emo2idx` 中的预测。

    用途：
    - 计算混淆矩阵与类准确率时需要整数编码
    """
    
    print (f'old number: {len(test_labels)}')
    new_labels, new_preds = [], []
    for ii in range(len(test_labels)):
        if test_preds[ii] in emo2idx:
            new_preds.append(emo2idx[test_preds[ii]])
            new_labels.append(emo2idx[test_labels[ii]])
    print (f'new number: {len(new_labels)}')
    return new_labels, new_preds

# test on three cases
def get_results_and_update_label(gpt4v_root, label_path, store_path, fourclass=False):
    """
    将 GPT-4V 预测与 GT 对齐，计算 top-1 accuracy，并写出一个带预测列的新 CSV；
    同时输出混淆矩阵与每类准确率（便于分析哪个类别最难）。

    参数：
    - `gpt4v_root`: 推理输出目录（含 batch_*.npz / segment_*.npz）
    - `label_path`: `preprocess_dataset` 生成的 GT 标签 CSV
    - `store_path`: 输出 CSV（包含 gt + gpt4v 两列）
    - `fourclass`: 预留参数（本文件当前默认即 4 类；参数本身在函数内未使用）

    解析约定：
    - 预测序列期望返回 top4（`len(pred) != 4` 会打印原始输出便于排查）
    - top1 用于计算准确率；其余用于写入 CSV 便于后续分析
    """
    
    ## read prediction
    whole_names, whole_gpt4vs = check_gpt4_performance(gpt4v_root)
    whole_names = [name[:-4] for name in whole_names]
    whole_names, whole_gpt4vs = func_remove_dulpicate(whole_names, whole_gpt4vs) # remove multiple predicted
    whole_names, whole_gpt4vs = func_remove_falsepreds(whole_names, whole_gpt4vs) # remove remove false preds
    print (f'pred sample number: {len(set(whole_names))}') # 589
    assert len(whole_names) == len(set(whole_names))
    name2gpt4v = {}
    for ii in range(len(whole_names)):
        name2gpt4v[whole_names[ii]] = whole_gpt4vs[ii]

    ## read label_path
    names = func_read_key_from_csv(label_path, 'name')
    names = [name[:-4] for name in names]
    labels = func_read_key_from_csv(label_path, 'gt')
    print (f'gt sample number: {len(names)}') # 603
    name2gt = {}
    for ii in range(len(names)):
        name2gt[names[ii]] = labels[ii]

    ## gain acc
    acc = 0
    name2key = {}
    test_labels, test_preds = [], []
    for name in name2gpt4v:
        gt = name2gt[name]
        pred = name2gpt4v[name]
        # gain acc
        pred = [item for item in re.split('[\'\"]', pred) if item.strip() not in ['', ',']]
        if len(pred) != 4: # only print for error cases
            print (name2gpt4v[name])
        top1pred = pred[0]
        if top1pred == gt:
            acc += 1
        test_labels.append(gt)
        test_preds.append(top1pred)
        name2key[name] = [gt, ",".join(pred)]
    print ('gtp4v performance: %.2f' %(acc/len(name2key)*100))
    print (func_label_distribution(test_labels))
    keynames = ['gt', 'gpt4v']
    save_names = [name for name in name2key]
    func_write_key_to_csv(store_path, save_names, name2key, keynames)

    # using Sun's Metric
    test_labels, test_preds = func_convert_to_index(test_labels, test_preds)
    conf_mat = confusion_matrix(y_pred=test_preds, y_true=test_labels)
    print(f'Confusion Matrix:\n{conf_mat}')
    class_acc = conf_mat.diagonal() / conf_mat.sum(axis=1)
    print(f"Class Accuracies: {[f'{i:.2%}' for i in class_acc]}")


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
    绘制 4 类情绪的混淆矩阵（tense/disgust/repression/surprise）。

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
        pred = gpt4vs[ii].split(',')[0]
        labels.append(gt)
        preds.append(pred)
    print (f'whole sample number: {len(names)}')
    print (f'process sample number: {len(labels)}')

    emos = ['tense', 'disgust', 'repression', 'surprise']
    emo2idx = {}
    for idx, emo in enumerate(emos): emo2idx[emo] = idx
    labels = [emo2idx[label] for label in labels]
    preds = [emo2idx[pred] for pred in preds]
    target_names = emos
    func_plot_confusion_matrix(labels, preds, target_names, save_path, fontsize, cmap)


# 将所有样本划分为预测正确和预测错误的情况，并在文件名称中体现 gt and pred 情况
def func_find_correct_samples(gpt4v_csv, image_root, store_root):
    """
    将样本按“预测正确/错误”分别拷贝到不同目录，并在文件名中写入 gt 与预测序列，方便人工排查。

    输出：
    - `{store_root}/true/` 与 `{store_root}/false/`
    """
    names  = func_read_key_from_csv(gpt4v_csv, 'name')
    names  = [name+'.jpg' for name in names]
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
    
if __name__ == '__main__':
    # main 区域更像“实验运行示例/笔记”，包含 Windows 与 Linux 路径示例，
    # 以及按步骤运行的注释（step1/step2/step3/step4/...）。

    ## step1: rename for all samples
    # data_root = 'G:\\casme1'
    # save_root = 'E:\\Dataset\\gpt4v-evaluation\\casme1'
    # preprocess_dataset(data_root, save_root)

    ## step2: gain prediction results [ok Kang's machine]
    # bsize, xishus = 20, [2, 2, 5] # reduce cost
    # save_root = '/root/dataset/casme1'
    # image_root = os.path.join(save_root, 'image')
    # gpt4v_root = os.path.join(save_root, 'gpt4v')
    # save_order = os.path.join(save_root, 'order.npz')
    # for flag in ['flag1', 'flag1', 'flag1', 'flag2', 'flag2', 'flag3', 'flag4']:
    #     evaluate_performance_using_gpt4v(image_root, gpt4v_root, save_order, bsize=bsize, batch_flag=flag, sleeptime=20, xishus=xishus)
    #     check_gpt4_performance(gpt4v_root)

    ## step4: 比较 gpt4v outputs 与 labels.cvs 的结果差异
    # label_path = os.path.join(save_root, 'label.csv')
    # store_path = os.path.join(save_root, 'label-gpt4v.csv')
    # get_results_and_update_label(gpt4v_root, label_path, store_path)
    '''
    197 -> 197 -> gtp4v performance: 22.84
    {'tenseness': 71, 'disgust': 46, 'repression': 40, 'surprise': 21, 'fear': 2, 'happiness': 9, 'comtempt': 2, 'sadness': 6}
    '''

    # get_results_and_update_label(gpt4v_root, label_path, store_path, fourclass=True)
    '''
    pred sample number: 197
    gt sample number: 197
    gtp4v performance: 24.16
    {'tenseness': 71, 'disgust': 46, 'repression': 40, 'surprise': 21}

    Confusion Matrix:
    [[ 4  2 60  0]
    [21  8 14  0]
    [ 5  0 31  0]
    [ 4  1 10  0]]
    Class Accuracies: ['6.06%', '18.60%', '86.11%', '0.00%']
    UAR: 27.69%, WAR: 26.88%
    '''

    # --------- 直接将数据转成four-emo case下进行分析呢？ --------- # 
    # data_root = 'G:\\casme1'
    # save_root = 'E:\\Dataset\\gpt4v-evaluation\\casme1-four'
    # preprocess_dataset(data_root, save_root)

    ## step2: gain prediction results [ok Kang's machine]
    # bsize, xishus = 20, [2, 2, 5] # reduce cost
    bsize, xishus = 2, [2] # reduce cost
    save_root = '/root/dataset/casme1-four'
    image_root = os.path.join(save_root, 'image')
    gpt4v_root = os.path.join(save_root, 'gpt4v')
    save_order = os.path.join(save_root, 'order.npz')
    for flag in ['flag1', 'flag1', 'flag1', 'flag2', 'flag2', 'flag3', 'flag4']:
        evaluate_performance_using_gpt4v(image_root, gpt4v_root, save_order, bsize=bsize, batch_flag=flag, sleeptime=20, xishus=xishus)
        check_gpt4_performance(gpt4v_root)

    ## step3: 比较 gpt4v outputs 与 labels.cvs 的结果差异
    # label_path = os.path.join(save_root, 'label.csv')
    # store_path = os.path.join(save_root, 'label-gpt4v.csv')
    # get_results_and_update_label(gpt4v_root, label_path, store_path)

    '''
    pred sample number: 176
    gt sample number: 178
    gtp4v performance: 36.93
    {'tense': 71, 'disgust': 46, 'repression': 39, 'surprise': 20}
    old number: 176
    new number: 176
    Confusion Matrix:
    [[32  2 37  0]
    [31  5 10  0]
    [12  0 27  0]
    [10  1  8  1]]
    Class Accuracies: ['45.07%', '10.87%', '69.23%', '5.00%']
    '''

    ## 进一步分析结果并得到更多统计信息
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\casme1-four\\label-gpt4v.csv'
    # further_report_results(gpt4v_path)
    '''
    sample number: 176
    gpt4v acc: 36.93
    random guess acc: 24.09
    frequent guess acc: 40.34
    '''

    ## 绘制混淆矩阵图，进一步分析GPT4V的预测结果
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\casme1-four\\label-gpt4v.csv'
    # save_path  = 'E:\\Dataset\\gpt4v-evaluation\\casme1-four\\casme1-four-cm.png'
    # plot_confusion_matrix(gpt4v_path, save_path)

    ## 找到拒识样本，并分析拒识case
    # from toolkit.utils.functions import func_find_refused_samples
    # label_path = 'E:\\Dataset\\gpt4v-evaluation\\casme1-four\\label.csv'
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\casme1-four\\label-gpt4v.csv'
    # store_root = 'E:\\Dataset\\gpt4v-evaluation\\casme1-four\\refuse_samples'
    # image_root = 'E:\\Dataset\\gpt4v-evaluation\\casme1-four\\image'
    # func_find_refused_samples(label_path, gpt4v_path, image_root, store_root)

    ## 找到识别正确和识别错误样本并进行结果展示
    # gpt4v_path = 'E:\\Dataset\\gpt4v-evaluation\\casme1-four\\label-gpt4v.csv'
    # store_root = 'E:\\Dataset\\gpt4v-evaluation\\casme1-four\\correct_samples'
    # image_root = 'E:\\Dataset\\gpt4v-evaluation\\casme1-four\\image'
    # func_find_correct_samples(gpt4v_path, image_root, store_root)