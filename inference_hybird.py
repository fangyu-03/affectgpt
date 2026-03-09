"""
批量推理入口（AffectGPT，hybird 版本）。

用途：
- 对 MER-UniBench（或指定数据集列表）进行批量推理；
- 支持对一个或多个 checkpoint（单 epoch / 自动最后 / 范围采样）循环推理；
- 将每条样本的生成结果保存为 `.npz`（`name2reason`），供后续 `evaluation-scoreonly.py` / `evaluation.py` 计算指标。

输出结构（与项目评估脚本约定一致）：
- `output/results-{dataset}/{ckpt_run_name}/checkpoint_******.npz`
  - 其中 `name2reason[name] = response_text`

对应论文（AffectGPT 推理阶段）的代码落点：
- 读取多模态输入（frame/face/audio + subtitle）并编码成特征 tokens
- 将特征 tokens 注入 LLM prompt（占位符 `<FrameHere>/<AudioHere>/<MultiHere>...`）
- LLM 生成开放词汇情感标签或情感描述文本

注意事项：
- `face_or_frame` 必须与训练时保持一致，否则 token 布局与特征不匹配。
- 推理成本高：脚本内通过“若 `.npz` 已存在则跳过”实现断点续跑。
"""

import os
import sys
import types
import time
import glob
import traceback
import argparse
import importlib.abc
import importlib.machinery
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path

# PyTorch/transformers 兼容性补丁（避免 Replicate/flex_attention 导入报错）
def _runtime_patch_for_pytorch():
    """
    对部分 PyTorch 版本做“导入期”兜底，避免 transformers/依赖库在导入时因符号缺失而报错。

    - `torch.distributed.tensor.Replicate`：某些版本符号位置不同，按需回填
    - `torch.nn.attention.flex_attention`：部分环境不存在该模块，这里用占位模块防止 ImportError
    """
    import torch
    try:
        import torch.distributed.tensor as _dt
        if not getattr(_dt, "Replicate", None):
            try:
                from torch.distributed.tensor.parallel import Replicate
                _dt.Replicate = Replicate
            except ImportError:
                class _ReplicatePlaceholder:
                    pass
                _dt.Replicate = _ReplicatePlaceholder
    except Exception:
        pass
    _flex = types.ModuleType("torch.nn.attention.flex_attention")
    _flex.flex_attention = None
    _attn = types.ModuleType("torch.nn.attention")
    _attn.flex_attention = _flex
    class _FALoader(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path=None, target=None):
            if fullname in ("torch.nn.attention", "torch.nn.attention.flex_attention"):
                return importlib.machinery.ModuleSpec(fullname, self, origin="<patch>")
            return None
        def create_module(self, spec):
            return _attn if spec.name == "torch.nn.attention" else _flex
        def exec_module(self, module):
            pass
    sys.meta_path.insert(0, _FALoader())
    sys.modules["torch.nn.attention"] = _attn
    sys.modules["torch.nn.attention.flex_attention"] = _flex

_runtime_patch_for_pytorch()

import torch
import torch.backends.cudnn as cudnn

import decord
decord.bridge.set_bridge('torch')

from my_affectgpt.tasks import *
from my_affectgpt.models import *
from my_affectgpt.runners import *
from my_affectgpt.processors import *
from my_affectgpt.datasets.builders import *
from my_affectgpt.common.config import Config
from my_affectgpt.common.dist_utils import get_rank
from my_affectgpt.common.registry import registry
from my_affectgpt.conversation.conversation_video import Chat
from my_affectgpt.datasets.builders.image_text_pair_builder import * # 加载所有dataset cls

import config
from toolkit.utils.read_files import *


# 采用的是这个文件下存储数量最多的 root
def search_for_ckpt_root(root_candidates):
    if len(root_candidates) == 0:
        return ''
    
    # 找到 files 最多的 root
    maxcount = 0
    targetroot = ''
    for root in root_candidates:
        count = len([path for path in os.listdir(root) if path.startswith('checkpoint_')])
        print (root, '==>', count)
        if count > maxcount:
            maxcount = count
            targetroot = root
    print ('================================================')
    print (f'Targetroot: epoch range: 0-{maxcount-1}')
    
    # 打印最后一个文件的创建时间 for targetroot
    last_file = sorted(glob.glob(targetroot + '/checkpoint*'))[-1]
    file_stat = Path(last_file).stat()
    creation_time = file_stat.st_ctime
    print("Targetroot: Last ckpt creation time:", datetime.fromtimestamp(creation_time))
    print ('================================================')
    return targetroot


# case1: 默认 => last epoch
# case2: 指定 inference_cfg.test_epoch == a; 那就只跑这个 epoch 下的结果
# case3: 指定 inference_cfg.test_epochs == a-b; 跑最后一个
def get_ckpt3_candidates(ckpt3_root, inference_cfg):
    
    if inference_cfg.test_epoch != 'xxx':
        cur_epoch = inference_cfg.test_epoch
        ckpts = glob.glob("%s/*%06d*.pth" %(ckpt3_root, int(cur_epoch)))
        assert len(ckpts) == 1, 'Error: (ckpt, epoch) combination is not exists or contain multiple candidates!'
        return [ckpts[0]]
    
    elif inference_cfg.test_epochs == 'xxx-xxx':
        pths = [p for p in glob.glob("%s/*.pth" %(ckpt3_root)) if 'checkpoint_' in os.path.basename(p) and 'best' not in os.path.basename(p)]
        assert len(pths) > 0, f'Error: no checkpoint found in {ckpt3_root}'
        last_ckpt = sorted(pths)[-1]
        return [last_ckpt]
    
    else:
        start_epoch, end_epoch = inference_cfg.test_epochs.split('-')
        skip_epoch = int(inference_cfg.skip_epoch) 
        whole_ckpts = []
        for cur_epoch in range(int(start_epoch), int(end_epoch)+1):
            if cur_epoch % skip_epoch == 0:
                ckpts = glob.glob("%s/*%06d*.pth" %(ckpt3_root, int(cur_epoch)))
                if len(ckpts) == 0:
                    continue  # 该 epoch 无 checkpoint（如续训时未保存 31），跳过
                if len(ckpts) > 1:
                    ckpts = [sorted(ckpts)[-1]]  # 多文件时取按路径排序最后一个
                whole_ckpts.append(ckpts[0])
        return whole_ckpts


# 因为我们目前只处理 merbench，这些是 video 的，需要和原始训练数据中的 video 数据对应的 face_or_frame 一致
def get_face_or_frame(datasets_cfg, outside_face_or_frame):
    if outside_face_or_frame is not None:
        return outside_face_or_frame
    
    face_or_frame_candidates = []
    if 'mercaptionplus' in datasets_cfg:
        face_or_frame_candidates.append(datasets_cfg['mercaptionplus'].face_or_frame)
    if 'ovmerd' in datasets_cfg:
        face_or_frame_candidates.append(datasets_cfg['ovmerd'].face_or_frame)
    assert len(set(face_or_frame_candidates)) == 1, f'must has the unified face_or_frame type'
    face_or_frame = list(set(face_or_frame_candidates))[0]
    return face_or_frame


def get_name2cls(dataset):
    if dataset == 'MER2023':          return MER2023_Dataset()
    if dataset == 'MER2024':          return MER2024_Dataset()
    if dataset == 'MELD':             return MELD_Dataset()
    if dataset == 'IEMOCAPFour':      return IEMOCAPFour_Dataset()
    if dataset == 'CMUMOSI':          return CMUMOSI_Dataset()
    if dataset == 'CMUMOSEI':         return CMUMOSEI_Dataset()
    if dataset == 'SIMS':             return SIMS_Dataset()
    if dataset == 'SIMSv2':           return SIMSv2_Dataset()
    if dataset == 'MER2025OV':        return MER2025OV_Dataset()
    if dataset == 'OVMERDPlus':       return OVMERDPlus_Dataset()
    print ('dataset cls not provided!')
    return None


# 优先级：zeroshot > dataset specific
def get_user_message(dataset_cls, zeroshot, outside_user_message):
    if outside_user_message is not None:
        user_message = outside_user_message
    elif zeroshot: # predict ov labels
        user_message = dataset_cls.func_get_qa_ovlabel(sample=None, question_only=True)
    else:
        # 非 zeroshot 且没有外部消息时，也使用 OV label prompt（与训练时保持一致）
        user_message = dataset_cls.func_get_qa_ovlabel(sample=None, question_only=True)
    return user_message


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AffectGPT Inference Process")
    parser.add_argument("--cfg-path", default='xxx', help="path to configuration file.")
    parser.add_argument("--options",  nargs="+", help="override some settings in the used config, format: --option xx=xx yy=yy zz=zz")
    parser.add_argument("--dataset", default='merbench', help="evaluate dataset")
    parser.add_argument('--zeroshot', action='store_true', default=False, help='whether testing on zeroshot performance?')
    parser.add_argument('--outside_user_message',  default=None, help="we use the outside user message, rather than dataset dependent.")
    parser.add_argument('--outside_face_or_frame', default=None, help="we use the outside face_or_frame, rather than dataset dependent.")
    parser.add_argument("--max_samples", type=int, default=None, help="仅推理前 N 条样本（试跑），结果存 xxx_maxsamplesN.npz")
    args = parser.parse_args()
    print(f'[inference_hybird] 当前脚本路径: {os.path.abspath(__file__)}', flush=True)
    cfg = Config(args)
    model_cfg = cfg.model_cfg
    datasets_cfg = cfg.datasets_cfg
    inference_cfg = cfg.inference_cfg
    device = 'cuda:{}'.format(inference_cfg.gpu)
    # 默认批量推理的 MER-UniBench 全量 9 个数据集；若某数据集已推理过（save_path 存在）会自动跳过
    inference_datasets = ['MER2023', 'MER2024', 'MELD', 'IEMOCAPFour', 'CMUMOSI', 'CMUMOSEI', 'SIMS', 'SIMSv2', 'OVMERDPlus']
    

    print ('======== Step1: cfg pre-analysis ========')
    # 支持 ckpt_root / ckpt_name 两种类型输入 => (ckpt3_root)
    # 默认情况是依据 os.path.basename(args.cfg_path) 找到 => (ckpt3_root)
    if inference_cfg.ckpt_root not in ['', 'xxx']:
        ckpt3_root = inference_cfg.ckpt_root
    elif inference_cfg.ckpt_name not in ['', 'xxx']:
        cfg_name = os.path.basename(args.cfg_path)[:-len('.yaml')]
        ckpt3_root = os.path.join('output', cfg_name, inference_cfg.ckpt_name)
        assert inference_cfg.ckpt_name.startswith(cfg_name) # 这块和 train 部分是相互配合下的结果
    else:
        print ('strat searching for suitable ckpt_root')
        cfg_name = os.path.basename(args.cfg_path)[:-len('.yaml')]
        root_candidates = glob.glob(os.path.join('output', cfg_name, cfg_name+'*'))
        ckpt3_root = search_for_ckpt_root(root_candidates)
    print ('processed ckpt3 root:')
    print (ckpt3_root)

    # (ckpt3_root) => processed epochs
    print ('processed ckpt3 epochs:')
    whole_ckpt3s = get_ckpt3_candidates(ckpt3_root, inference_cfg)
    for item in whole_ckpt3s: print (os.path.basename(item))

    # => (face_or_frame) (这个需要与训练数据采用的 face_or_frame 相同)
    face_or_frame = get_face_or_frame(datasets_cfg, args.outside_face_or_frame)
    print (f'Read data type: {face_or_frame}')
    print ('=======================================')


    ## main process for each ckpt3 candidates
    for ii, ckpt_3 in enumerate(whole_ckpt3s):

        ##############################################################
        print (f'======== Step2: initial model; using ckpt_3: {os.path.basename(ckpt_3)} ========')
        # 约定：`ckpt_3` 是最高优先级 checkpoint（会覆盖配置里其他 ckpt 字段）
        model_cfg.ckpt_3 = ckpt_3 # ckpt_3 has the highest priority
        if ii == 0: # first-round: initialize models
            model_cls = registry.get_model_class(model_cfg.arch) # affectgpt
            model = model_cls.from_config(model_cfg)
        if ii > 0:  # second-round: update trainable params (用新的 ckpt_3 参数覆盖)
            ckpt = torch.load(model_cfg.ckpt_3, map_location="cpu", weights_only=True)
            model.load_state_dict(ckpt['model'], strict=False)
        # eval()：推理阶段关闭 dropout 等随机性；同时减少不必要的梯度/显存开销
        model = model.to(device).eval() # !! reduce randomness during the inference
        # Chat 封装：prompt 拼装、停止词、以及“把多模态特征 embeddings 替换进 token 序列”的关键逻辑
        chat = Chat(model, model_cfg, device=device)
        ##############################################################


        print ('======== Step3: Inferece ========')
        # 支持两种模式：
        # - `--dataset=inferenceData`：按预设 MER-UniBench 列表推理
        # - `--dataset=a,b,c`：仅推理指定数据集（逗号分隔）
        if args.dataset == 'inferenceData':
            process_datasets = inference_datasets
        else:
            names = args.dataset.split(',')
            process_datasets = names
        print ('process datasets: ', process_datasets)

        ## for each dataset
        for dataset in process_datasets:
            print (f'current dataset: {dataset}')
            # 为不同数据集初始化对应 Dataset：复用其路径规则、subtitle 读取、prompt 模板等
            dataset_cls = get_name2cls(dataset)
            # needed_data 由 face_or_frame 决定（例如：只 frame+audio，或 face+audio+multi 等）
            dataset_cls.needed_data = dataset_cls.get_needed_data(face_or_frame)
            dataset_cls.vis_processor = BaseProcessor()
            dataset_cls.img_processor = BaseProcessor()
            vis_processor_cfg = inference_cfg.get("vis_processor") # read vis processor
            img_processor_cfg = inference_cfg.get("img_processor") # read img processor
            if vis_processor_cfg is not None:
                dataset_cls.vis_processor = registry.get_processor_class(vis_processor_cfg.train.name).from_config(vis_processor_cfg.train)
            if img_processor_cfg is not None:
                dataset_cls.img_processor = registry.get_processor_class(img_processor_cfg.train.name).from_config(img_processor_cfg.train)
            # n_frms：与训练保持一致的帧采样数量（影响视觉 token 的信息量与形状）
            dataset_cls.n_frms = model_cfg.vis_processor.train.n_frms


            # 读取评测集样本列表与字幕映射（Dataset 内部通常会提前构建 name2subtitle）
            print(f'  [debug] 开始读取 test_names...', flush=True)
            test_names = dataset_cls.read_test_names()
            print(f'  [debug] test_names 读取完成，共 {len(test_names)} 条', flush=True)
            if args.max_samples is not None:
                test_names = test_names[: args.max_samples]
                print(f'[max_samples] 仅推理前 {len(test_names)} 条样本', flush=True)
            print(f'  [debug] 开始访问 name2subtitle...', flush=True)
            name2subtitle = dataset_cls.name2subtitle
            print(f'  [debug] name2subtitle 访问完成，共 {len(name2subtitle)} 条', flush=True)

            # 结果存储：按数据集分目录；同一 ckpt_run（ckpt3_root 的 basename）下按 epoch 文件名存一个 .npz
            # 断点续跑：若 save_path 已存在则直接跳过该 epoch+dataset 组合
            save_root = os.path.join(inference_cfg.base_root + f'-{dataset.lower()}', # output/results-{dataset}/ckpt3_name
                                    os.path.basename(ckpt3_root)) 
            if not os.path.exists(save_root): os.makedirs(save_root)
            epoch = os.path.basename(cfg.model_cfg.ckpt_3)[:-4]
            if args.max_samples is not None:
                save_path = '%s/%s_maxsamples%d.npz' % (save_root, epoch, args.max_samples)
            else:
                save_path = '%s/%s.npz' % (save_root, epoch)  # output/result-{dataset}/ckpt3_name/epochname
            if os.path.exists(save_path):
                print(f'  [skip] 结果文件已存在，跳过推理: {save_path}', flush=True)
                continue

            # 主循环（最耗时）：逐样本读取多模态输入 → 编码成特征 tokens → 构造 prompt → LLM 生成文本
            name2reason = {}
            print(f'  starting sample loop (save_path={save_path})', flush=True)
            for ii, name in enumerate(test_names):
                subtitle = name2subtitle[name]
                print (f'process on {ii}|{len(test_names)}: {name} | {subtitle}', flush=True)

                try:
                    # 用 dataset_cls 的路径规则拿到各模态路径（不同数据集可能只有部分模态）
                    sample = {'name': name}
                    video_path, image_path, audio_path, face_npy = None, None, None, None
                    if hasattr(dataset_cls, '_get_video_path'): video_path = dataset_cls._get_video_path(sample)
                    if hasattr(dataset_cls, '_get_audio_path'): audio_path = dataset_cls._get_audio_path(sample)
                    if hasattr(dataset_cls, '_get_face_path'):  face_npy   = dataset_cls._get_face_path(sample)
                    if hasattr(dataset_cls, '_get_image_path'): image_path = dataset_cls._get_image_path(sample)
                    # 读取并采样对应模态，返回包含 tensor 的字典（缺失模态通常为 None）
                    sample_data = dataset_cls.read_frame_face_audio_text(video_path, face_npy, audio_path, image_path)
                    # print (sample_data['face'].shape)

                    # 将各模态张量编码成“可注入 LLM 的特征 tokens”（命名沿用历史：img_list）
                    audio_llms, frame_llms, face_llms, image_llms, multi_llms = None, None, None, None, None
                    audio_hiddens, audio_llms = chat.postprocess_audio(sample_data)  
                    frame_hiddens, frame_llms = chat.postprocess_frame(sample_data)
                    face_hiddens,  face_llms  = chat.postprocess_face(sample_data)
                    _,             image_llms = chat.postprocess_image(sample_data)
                    # multi：把（video/face）与 audio 在模型内部做一次融合（对应论文的 pre-fusion/multi-fusion 设计）
                    if face_or_frame.startswith('multiface'):
                        _, multi_llms = chat.postprocess_multi(face_hiddens, audio_hiddens)
                    elif face_or_frame.startswith('multiframe'):
                        _, multi_llms = chat.postprocess_multi(frame_hiddens, audio_hiddens)

                    img_list = {}
                    img_list['audio'] = audio_llms
                    img_list['frame'] = frame_llms
                    img_list['face']  = face_llms
                    img_list['image'] = image_llms
                    img_list['multi'] = multi_llms

                    # 构造 prompt：模板里包含 <FrameHere>/<AudioHere>/<MultiHere> 等占位符，
                    # Chat.answer_sample() 会把这些占位符对应位置的 embeddings 替换成上面的特征 tokens。
                    user_message = get_user_message(dataset_cls, args.zeroshot, args.outside_user_message)
                    prompt = dataset_cls.get_prompt_for_multimodal(face_or_frame, subtitle, user_message)
                    
                    # 生成参数说明：
                    # - max_new_tokens：限制输出长度（情绪识别通常较短，512 可减少跑题）
                    # - temperature：越低越确定，0.7 比 1.0 更稳定
                    max_new_tokens = int(inference_cfg.get("max_new_tokens", 1200))
                    temperature = float(inference_cfg.get("temperature", 1.0))
                    response = chat.answer_sample(prompt=prompt, img_list=img_list,
                                                num_beams=1, temperature=temperature, do_sample=True, top_p=0.9, 
                                                max_new_tokens=max_new_tokens, max_length=2000)
                    name2reason[name] = response
                    print (response)
                except Exception as e:
                    print (f'Warning: skip sample {name} due to: {e}', flush=True)
                    traceback.print_exc()
                    # 兜底策略：遇到坏样本（例如 face .npy 损坏）时，用占位标签继续，避免整轮推理中断
                    name2reason[name] = 'neutral'  # face .npy 损坏等，用占位标签继续

                # if ii == 0: break # for debug

            print ('save results')
            np.savez_compressed(save_path, name2reason=name2reason)
