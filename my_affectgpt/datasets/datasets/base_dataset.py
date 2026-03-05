"""
多模态情感数据集基类（my_affectgpt.datasets.datasets）。

提供：路径与处理器配置、帧/人脸/音频/图像读取与 tokenizer 配置、多种 QA 形式（描述/开放标签/onehot/valence/sentiment/偏好等）、
多模态 prompt 模板与占位符替换、单样本 __getitem__ 与 batch collater。子类需提供 annotation 及 _get_*_path，并设置 dataset、face_or_frame、label_type 等。
"""

import os
import tqdm
import copy
import random
import pandas as pd
from typing import Dict, Optional, Sequence, Iterable

import torch
from torch.utils.data import Dataset, ConcatDataset
from my_affectgpt.models.tokenizer import load_tokenizer_from_LLM

import torch
from PIL import Image
import numpy as np

import transformers
from my_affectgpt.processors.video_processor import load_video, load_face
from my_affectgpt.models.ImageBind.data import load_audio, transform_audio
import config


class BaseDataset():
    """多模态情感数据基类：统一管理 vis/txt/img 处理器、路径、tokenizer、QA 形式与多模态 prompt；__getitem__ 返回 frame/face/audio/image 与 text_input/label。"""

    def __init__(self, vis_processor=None, txt_processor=None, img_processor=None, model_cfg=None, dataset_cfg=None,
                vis_root=None, ann_path=None, wav_root=None, face_root=None, img_root=None):
        # part1: 通用路径与处理器
        self.vis_root = vis_root
        self.img_root = img_root
        self.wav_root = wav_root
        self.ann_path = ann_path
        self.face_root = face_root
        self.vis_processor = vis_processor
        self.txt_processor = txt_processor
        self.img_processor = img_processor
        self.model_cfg = model_cfg
        self.dataset_cfg = dataset_cfg

        self.image_caption_prompt_candidates = ["Describe this image in detail.",
                                                "Take a look at this image and describe what you notice.",
                                                "Please provide a detailed description of the picture.",
                                                "Could you describe the contents of this image for me?"]

        self.audio_caption_prompt_candidates = ["Describe this audio in detail.",
                                                "Listen to this audio and describe what you hear.",
                                                "Please provide a detailed description of this audio.",
                                                "Could you describe the contents of this audio for me?"]

        # part2: 由 model_cfg / dataset_cfg 决定的配置（token 与 affectgpt 一致，此处用全局 config）
        if model_cfg is None or dataset_cfg is None:
            return

        self.max_length = model_cfg.max_length
        self.num_video_query_token = model_cfg.num_video_query_token
        self.num_audio_query_token = model_cfg.num_audio_query_token
        self.num_multi_query_token = model_cfg.num_multi_query_token
        self.num_image_query_token = model_cfg.num_image_query_token

        self.n_frms = model_cfg.vis_processor.train.n_frms

        self.tokenizer = load_tokenizer_from_LLM(model_cfg.llama_model)
        self.IMAGE_PATCH_TOKEN_ID = self.tokenizer.get_vocab()[config.DEFAULT_IMAGE_PATCH_TOKEN]
        self.AUDIO_PATCH_TOKEN_ID = self.tokenizer.get_vocab()[config.DEFAULT_AUDIO_PATCH_TOKEN]
        self.FRAME_PATCH_TOKEN_ID = self.tokenizer.get_vocab()[config.DEFAULT_FRAME_PATCH_TOKEN]
        self.FACE_PATCH_TOKEN_ID  = self.tokenizer.get_vocab()[config.DEFAULT_FACE_PATCH_TOKEN]
        self.MULTI_PATCH_TOKEN_ID = self.tokenizer.get_vocab()[config.DEFAULT_MULTI_PATCH_TOKEN]
        
        if "ratio" in dataset_cfg and dataset_cfg.ratio < 1:
            if hasattr(self, "annotation"):
                self.annotation = self.func_random_sample_subset(self.annotation, ratio=dataset_cfg.ratio)
                print(f"after sampled sample number: {len(self.annotation)}")

        # part3: 初始化时抽样 3 个样本做可视化与 collater 检查（需子类已设置 self.annotation）
        if not hasattr(self, "annotation"):
            self.annotation = []
        n_ann = len(self.annotation)
        if n_ann > 0:
            sample1 = self.__getitem__(random.randint(0, n_ann - 1))
            sample2 = self.__getitem__(random.randint(0, n_ann - 1))
            sample3 = self.__getitem__(random.randint(0, n_ann - 1))
            self.func_visualize_samples(sample1)
            self.func_visualize_samples(sample2)
            self.func_visualize_samples(sample3)
            samples = [sample1, sample2, sample3]
            self.collater(samples)
        print("training sample number: ", n_ann)

    def __len__(self):
        return len(self.annotation)

    def func_visualize_samples(self, sample):
        """将 sample 的 text_input 与 label 解码并打印，用于调试。"""
        text_input = copy.deepcopy(sample["text_input"])
        input_convert = self.tokenizer.decode(text_input)
        print (input_convert)

        label = copy.deepcopy(sample["label"])
        label[label == config.IGNORE_INDEX] = self.tokenizer.bos_token_id
        output_convert = self.tokenizer.decode(label)
        print(output_convert)

    def to_token_ids(self, text, max_length):
        """将文本转为 token ids，不添加特殊符号，截断至 max_length。"""
        input_ids = self.tokenizer(text, return_tensors="pt", padding="longest", max_length=max_length,
                                   truncation=True, add_special_tokens=False).input_ids[0]
        return input_ids

    def func_map_valence_to_emotion(self, valence):
        """将价态标量映射为 positive/negative/neutral。"""
        if valence > 0:
            return "positive"
        elif valence < 0:
            return "negative"
        else:
            return "neutral"

    def get_cur_label_type(self, label_type_candidates, label_type):
        """label_type 为 'hybird' 时从 candidates 中随机取一个，否则必须命中 candidates。"""
        if label_type == "hybird":
            index = random.randint(0, len(label_type_candidates) - 1)
            return label_type_candidates[index]
        assert label_type in label_type_candidates, f"error label type: {label_type} not in {label_type_candidates}"
        return label_type

    def func_random_prompts(self, candidates):
        """从 candidates 中随机取一条作为 prompt。"""
        index = random.randint(0, len(candidates) - 1)
        return candidates[index]

    def func_random_sample_subset(self, annotations, ratio=0.1):
        """按 ratio 随机采样 annotations 子集。"""
        return random.sample(annotations, int(len(annotations) * ratio))

    def get_needed_data(self, face_or_frame):
        """根据 face_or_frame 返回本样本需要加载的模态列表，如 ['audio','frame','face']。"""
        if face_or_frame == "faceframe":
            needed_data = ['audio', 'frame', 'face']
        elif face_or_frame == 'face': # (face, audio, text)
            needed_data = ['audio', 'face']
        elif face_or_frame == 'frame': # (frame, audio, text)
            needed_data = ['audio', 'frame']
        elif face_or_frame == 'audioonly': # (audio)
            needed_data = ['audio']
        elif face_or_frame == 'textonly':  # (text)
            needed_data = []
        elif face_or_frame == 'faceonly':  # (face)
            needed_data = ['face']
        elif face_or_frame == 'frameonly': # (frame)
            needed_data = ['frame']
        elif face_or_frame == 'multiface_text': # (multi, text)
            needed_data = ['face', 'audio']
        elif face_or_frame == 'multiface_audio_face_text': # (multi, face, audio, text)
            needed_data = ['face', 'audio']
        elif face_or_frame == 'image': # (image)
            needed_data = ['image']
        elif face_or_frame == 'multiframe_audio_frame_text': # (multi, face, audio, text)
            needed_data = ['frame', 'audio']
        elif face_or_frame == 'multiface_audio_face_frame_text': # (multi, face, audio, text)
            needed_data = ['frame', 'face', 'audio']
        elif face_or_frame == 'audio_text': # (audio, text)
            needed_data = ['audio']
        elif face_or_frame == 'face_text': # (face, text)
            needed_data = ['face']
        elif face_or_frame == 'frame_text': # (frame, text)
            needed_data = ['frame']
        return needed_data

    def read_frame_face_audio_text(self, video_path=None, face_npy=None, audio_path=None, image_path=None):
        """按 self.needed_data 从路径读取 frame/face/audio/image，做 vis/img 变换后放入 sample_data 返回。"""
        sample_data = {}

        frame, raw_frame = None, None
        if video_path is not None and "frame" in self.needed_data:
            raw_frame, msg = load_video(
                video_path=video_path,
                n_frms = self.n_frms,
                height = 224,
                width  = 224,
                sampling ="uniform",
                return_msg = True
            )
            frame = self.vis_processor.transform(raw_frame)
        sample_data["frame"] = frame
        sample_data["raw_frame"] = raw_frame

        face, raw_face = None, None
        if face_npy is not None and "face" in self.needed_data:
            raw_face, msg = load_face(
                face_npy=face_npy,
                n_frms = self.n_frms,
                height = 224,
                width  = 224,
                sampling ="uniform",
                return_msg=True
            )
            face = self.vis_processor.transform(raw_face)
        sample_data["face"] = face
        sample_data["raw_face"] = raw_face

        audio, raw_audio = None, None
        if audio_path is not None and "audio" in self.needed_data:
            raw_audio = load_audio([audio_path], "cpu", clips_per_video=8)[0]
            audio = transform_audio(raw_audio, "cpu")
        sample_data["audio"] = audio
        sample_data["raw_audio"] = raw_audio

        image, raw_image = None, None
        if image_path is not None and "image" in self.needed_data:
            raw_image = image_path if isinstance(image_path, Image.Image) else Image.open(image_path)
            image = self.img_processor(raw_image.convert("RGB"))
            image = image.unsqueeze(dim=1)
            raw_image = torch.from_numpy(np.array(raw_image.resize((224, 224))))
            raw_image = raw_image.permute(2, 0, 1).unsqueeze(dim=1).float()
        sample_data["image"] = image
        sample_data["raw_image"] = raw_image

        return sample_data

        """返回描述类 QA：推理情感状态并给出理由。question_only 为 True 时只返回问题。"""
        question = "Please infer the person's emotional state and provide your reasoning process."
        if question_only:
            return question
        return {"question": question, "answer": sample["description"]}

        """返回开放词汇情感标签 QA。"""
        question = "Please recognize all possible emotional states of the character."
        if question_only:
            return question
        return {"question": question, "answer": f"The character's emotional state is {sample['ovlabel']}."}

        """从候选标签中选最符合情感的 onehot QA。"""
        question = f"Please select the label that can best describe the person's emotional state from the provided candidate labels: {self.candidate_labels}."
        if question_only:
            return question
        return {"question": question, "answer": f"The most likely label is {sample['onehot']}."}

    def func_get_qa_onehot_wo_candidates(self, sample, question_only=False):
        """不提供候选的情感 onehot QA。"""
        question = "Please recognize the character's most likely emotional state."
        if question_only:
            return question
        return {"question": question, "answer": f"The character's emotional state is {sample['onehot']}."}

        """价态（valence）连续值 QA，数值范围 minval～maxval。"""
        question = (
            f"Please identify the overall positive or negative emotional polarity of the main characters. "
            f"The output should be a ﬂoating-point number ranging from {self.minval} to {self.maxval}. "
            f"Here, {self.minval} indicates extremely negative emotions, 0 indicates neutral emotions, and {self.maxval} indicates extremely positive emotions. "
            f"Please provide your judgment as a ﬂoating-point number."
        )
        if question_only:
            return question
        return {"question": question, "answer": "The valence score is %.2f." % (sample["valence"])}

    def func_get_qa_sentiment(self, sample, question_only=False):
        """positive/negative/neutral 三分类情感 QA。"""
        question = "Please select the most likely sentiment label that can best describe the person's emotional state: positive, negative, neutral."
        if question_only:
            return question
        return {"question": question, "answer": f"The character's sentiment state is {sample['sentiment']}."}

    def func_get_qa_direct(self, sample):
        """直接使用样本中的 question/answer。"""
        return {"question": sample["question"], "answer": sample["answer"]}

        """图像或音频的 caption QA，按模态随机选 prompt。"""
        if modality == "image":
            return {"question": self.func_random_prompts(self.image_caption_prompt_candidates), "answer": sample["caption"]}
        elif modality == "audio":
            return {"question": self.func_random_prompts(self.audio_caption_prompt_candidates), "answer": sample["caption"]}

        """偏好 QA：两条描述 a1/a2，选择更匹配视频的一条；p 为 'a1'/'a2'/'same'。"""
        a1, a2 = sample["preference"]["a1"], sample["preference"]["a2"]
        p = sample["preference"]["p"]
        question = f"We provide two descriptions. a1: {a1} \t\t\t a2: {a2} Please select the one that best matches the video content."
        assert p in ["a1", "a2", "same"]
        answer = f"The best one is {p}." if p in ["a1", "a2"] else "These two sentences describe the content of the video with the same accuracy."
        return {"question": question, "answer": answer}

    def func_get_description_reward(self, sample):
        """描述-奖励 QA：根据描述与视频一致性给出 accept/reject。"""
        question = f"We have provided a description: {sample['description']} \t\t\t Please evaluate and decide whether to accept or reject this description based on its alignment with the video content."
        reward = sample["reward"]
        assert reward in ["accept", "reject"]
        return {"question": question, "answer": f"{reward} this sentence."}

    def get_qa_pairs(self, dataset, label_type, sample):
        """根据数据集名与 label_type 从 sample 中取对应的 QA 对（question + answer）。"""
        if dataset in ["EMERCoarse", "EMERFine"]:
            candidates = {
                'description': self.func_get_qa_description(sample),
                'ovlabel':     self.func_get_qa_ovlabel(sample),
            }
        
        elif dataset in ['EMERCoarseFilter']:
            candidates = {
                'description': self.func_get_qa_description(sample),
                'ovlabel':     self.func_get_qa_ovlabel(sample),
                'sentiment':   self.func_get_qa_sentiment(sample),
                'valence':     self.func_get_qa_valence(sample),
            }
        
        elif dataset in ['MERCaptionPlus', 'OVMERD', 'OVMERDPlus']:
            candidates = {
                'description': self.func_get_qa_description(sample),
                'ovlabel':     self.func_get_qa_ovlabel(sample),
            }
        
        elif dataset in ['Preference']: # 带 preference 优化
            candidates = {
                'description': self.func_get_qa_description(sample),
                'ovlabel':     self.func_get_qa_ovlabel(sample),
                'sentiment':   self.func_get_qa_sentiment(sample),
                'valence':     self.func_get_qa_valence(sample),
                'preference':  self.func_get_qa_preference(sample),
            }

        elif dataset in ['Preference2', 'Preference4']: # 不带 preference 优化
            candidates = {
                'description': self.func_get_qa_description(sample),
                'ovlabel':     self.func_get_qa_ovlabel(sample),
                'sentiment':   self.func_get_qa_sentiment(sample),
                'valence':     self.func_get_qa_valence(sample),
            }
        
        elif dataset in ['Preference3']: # 不带 preference 优化
            candidates = {
                'reward': self.func_get_description_reward(sample),
            }
        
        ## case1: Zebang's labels
        elif dataset in ['MERRCoarse', 'MERRFine', 'MAFW']:
            candidates = {
                'description': self.func_get_qa_description(sample),
            }

        ## case2: onehot labels
        elif dataset in ['MER2023', 'MER2024', 'MELD', 'IEMOCAPFour']:
            candidates = {
                'onehot_w_candidates':  self.func_get_qa_onehot_w_candidates(sample),
                'onehot_wo_candidates': self.func_get_qa_onehot_wo_candidates(sample),
            }

        ## case3: valence scores
        elif dataset in ['CMUMOSI', 'CMUMOSEI', 'SIMS', 'SIMSv2']:
            candidates = {
                'valence':   self.func_get_qa_valence(sample),
                'sentiment': self.func_get_qa_sentiment(sample),
            }

        ## case4: instruction dataset
        elif dataset in ['VideoChat', 'LLaVA', 'EmoVIT']:
            candidates = {
                'qa':  self.func_get_qa_direct(sample),
            }

        elif dataset in ['MiniGPT4']:
            candidates = {
                'caption': self.func_get_qa_caption(sample, 'image'),
            }

        elif dataset in ['WavCaps', 'TextrolSpeech', 'PromptSpeech']:
            candidates = {
                'caption': self.func_get_qa_caption(sample, 'audio'),
            }

        return candidates[label_type]

    def get_prompt_for_multimodal(self, face_or_frame, subtitle, user_message):
        """根据 face_or_frame 与 subtitle 组装多模态 Human/Assistant 模板，user_message 为具体问题。"""
        if face_or_frame == "faceframe":
            assert subtitle is not None
            prompt = f"###Human: The audio content is as follows: <Audio><AudioHere></Audio>. " \
                    + f"Meanwhile, we uniformly sample raw frames from the video: <Video><FrameHere></Video>. "  \
                    + f"Additionally, we uniformly sample raw frames from the video and extract faces from these frames: <Video><FaceHere></Video>. "  \
                    + f"The subtitle of this video is: <Subtitle>{subtitle}</Subtitle>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
        elif face_or_frame == 'face': # (face, audio, text)
            assert subtitle is not None
            prompt = f"###Human: The audio content is as follows: <Audio><AudioHere></Audio>. " \
                    + f"Meanwhile, we uniformly sample raw frames from the video and extract faces from these frames: <Video><FaceHere></Video>. "  \
                    + f"The subtitle of this video is: <Subtitle>{subtitle}</Subtitle>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
        elif face_or_frame == 'frame': # (frame, audio, text)
            assert subtitle is not None
            prompt = f"###Human: The audio content is as follows: <Audio><AudioHere></Audio>. " \
                    + f"Meanwhile, we uniformly sample raw frames from the video: <Video><FrameHere></Video>. "  \
                    + f"The subtitle of this video is: <Subtitle>{subtitle}</Subtitle>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
        elif face_or_frame == 'audioonly': # (audio)
            prompt = f"###Human: The audio content is as follows: <Audio><AudioHere></Audio>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
        elif face_or_frame == 'textonly':  # (text)
            assert subtitle is not None
            prompt = f"###Human: The subtitle of this video is: <Subtitle>{subtitle}</Subtitle>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
        elif face_or_frame == 'faceonly':  # (face)
            prompt = f"###Human: We uniformly sample raw frames from the video and extract faces from these frames: <Video><FaceHere></Video>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
        elif face_or_frame == 'frameonly': # (frame)
            prompt = f"###Human: We uniformly sample raw frames from the video: <Video><FrameHere></Video>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
        elif face_or_frame == 'image': # (image)
            prompt = f"###Human: The image content is as follows: <Image><ImageHere></Image>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
        
        ## 这部分是为了和其他 MLLM 进行公平比较，所进行的 ablation study 部分
        elif face_or_frame == 'audio_text': # (audio, text)
            assert subtitle is not None
            prompt =  f"The audio content is as follows: <Audio><AudioHere></Audio>. " \
                    + f"The subtitle of this video is: <Subtitle>{subtitle}</Subtitle>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
        elif face_or_frame == 'face_text': # (audio, text)
            assert subtitle is not None
            prompt =  f"We uniformly sample raw frames from the video and extract faces from these frames: <Video><FaceHere></Video>. "  \
                    + f"The subtitle of this video is: <Subtitle>{subtitle}</Subtitle>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
        elif face_or_frame == 'frame_text': # (audio, text)
            assert subtitle is not None
            prompt =  f"we uniformly sample raw frames from the video: <Video><FrameHere></Video>. "  \
                    + f"The subtitle of this video is: <Subtitle>{subtitle}</Subtitle>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
            
        ## 后面都是增加 <Multi> token 后的结果    
        elif face_or_frame == 'multiface_text': # (multi, text)
            assert subtitle is not None
            prompt = f"###Human: The audio and video merged info is: <Multi><MultiHere></Multi>. " \
                    + f"The subtitle of this video is: <Subtitle>{subtitle}</Subtitle>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
        elif face_or_frame == 'multiface_audio_face_text': # (multi, face, audio, text)
            assert subtitle is not None
            prompt = f"###Human: The audio and video merged info is: <Multi><MultiHere></Multi>. " \
                    + f"The audio content is as follows: <Audio><AudioHere></Audio>. " \
                    + f"Meanwhile, we uniformly sample raw frames from the video and extract faces from these frames: <Video><FaceHere></Video>. "  \
                    + f"The subtitle of this video is: <Subtitle>{subtitle}</Subtitle>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
        elif face_or_frame == 'multiframe_audio_frame_text': # (multi, face, audio, text)
            assert subtitle is not None
            prompt = f"###Human: The audio and video merged info is: <Multi><MultiHere></Multi>. " \
                    + f"The audio content is as follows: <Audio><AudioHere></Audio>. " \
                    + f"Meanwhile, we uniformly sample raw frames from the video: <Video><FrameHere></Video>. "  \
                    + f"The subtitle of this video is: <Subtitle>{subtitle}</Subtitle>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
        elif face_or_frame == 'multiface_audio_face_frame_text': # (multi, frame, face, audio, text)
            assert subtitle is not None
            prompt = f"###Human: The audio and video merged info is: <Multi><MultiHere></Multi>. " \
                    + f"The audio content is as follows: <Audio><AudioHere></Audio>. " \
                    + f"Meanwhile, we uniformly sample raw frames from the video and extract faces from these frames: <Video><FaceHere></Video>. "  \
                    + f"Meanwhile, we uniformly sample raw frames from the video: <Video><FrameHere></Video>. "  \
                    + f"The subtitle of this video is: <Subtitle>{subtitle}</Subtitle>. " \
                    + f"Now, please answer my question based on all the provided information. {user_message} ###Assistant: "
        return prompt

    def replace_token_for_multimodal(self, prompt):
        """将 prompt 中的占位符替换为对应数量的 patch token（Frame/Face/Audio/Image/Multi）。"""
        replace_token = config.DEFAULT_FRAME_PATCH_TOKEN * self.num_video_query_token
        prompt = prompt.replace(config.DEFAULT_FRAME_PATCH_TOKEN, replace_token)
        replace_token = config.DEFAULT_FACE_PATCH_TOKEN * self.num_video_query_token
        prompt = prompt.replace(config.DEFAULT_FACE_PATCH_TOKEN, replace_token)
        replace_token = config.DEFAULT_AUDIO_PATCH_TOKEN * self.num_audio_query_token
        prompt = prompt.replace(config.DEFAULT_AUDIO_PATCH_TOKEN, replace_token)
        replace_token = config.DEFAULT_MULTI_PATCH_TOKEN * self.num_multi_query_token
        prompt = prompt.replace(config.DEFAULT_MULTI_PATCH_TOKEN, replace_token)
        replace_token = config.DEFAULT_IMAGE_PATCH_TOKEN * self.num_image_query_token
        prompt = prompt.replace(config.DEFAULT_IMAGE_PATCH_TOKEN, replace_token)
        return prompt

    def __getitem__(self, index):
        """取一条样本：读多模态数据、取 QA、拼 prompt 与 target、做 token 替换与截断；失败则重试随机索引，最多 10 次。"""
        num_retries = 10
        for _ in range(num_retries):
            try:
                sample = self.annotation[index]
                cur_label_type = self.get_cur_label_type(self.label_type_candidates, self.label_type)

                video_path, image_path, audio_path, face_npy = None, None, None, None
                if hasattr(self, '_get_video_path'): video_path = self._get_video_path(sample)
                if hasattr(self, '_get_image_path'): image_path = self._get_image_path(sample)
                if hasattr(self, '_get_audio_path'): audio_path = self._get_audio_path(sample)
                if hasattr(self, "_get_face_path"):
                    face_npy = self._get_face_path(sample)
                sample_data = self.read_frame_face_audio_text(video_path, face_npy, audio_path, image_path)

                qa_pair = self.get_qa_pairs(self.dataset, cur_label_type, sample)

                if "subtitle" not in sample:
                    sample["subtitle"] = None
                prompt = self.get_prompt_for_multimodal(self.face_or_frame, sample["subtitle"], qa_pair["question"])
                prompt = self.replace_token_for_multimodal(prompt)

                prompt_id = self.to_token_ids(prompt, self.max_length)
                target = qa_pair["answer"] + "###"
                target_id = self.to_token_ids(target, self.max_length)

                text_input = torch.cat([prompt_id, target_id])
                label = torch.cat([torch.ones([len(prompt_id)], dtype=text_input.dtype) * -100, target_id])
                assert len(text_input) == len(label)
                if len(text_input) > self.max_length:
                    raise RuntimeError("too long text_input")
            except Exception as error:
                print(f"Error: {error}")
                print(f"Failed to load data {self.dataset} {sample['name']}. We will randomly sample an example as a replacement.")
                index = random.randint(0, len(self) - 1)
                continue
            break
        else:
            raise RuntimeError(f"Failed to fetch video after {num_retries} retries.")
        return {
            "face": sample_data["face"],
            "raw_face": sample_data["raw_face"],
            "frame": sample_data["frame"],
            "raw_frame": sample_data["raw_frame"],
            "audio": sample_data["audio"],
            "raw_audio": sample_data["raw_audio"],
            "image": sample_data["image"],
            "raw_image": sample_data["raw_image"],
            "label": label,
            "text_input": text_input,
            "dataset": self.dataset.lower(),
            "face_or_frame": self.face_or_frame,
        }

    def collater(self, instances):
        """将多条样本组成 batch：input_ids/labels 前加 bos、后加 eos 并 pad 到等长；仅当所有样本均含某模态且 shape 一致时 stack 进 batch。"""
        labels = []
        input_ids = []
        for instance in instances:
            label = instance['label']
            input_id = instance['text_input']
            label    = torch.cat([torch.ones([1], dtype=input_id.dtype) * config.IGNORE_INDEX, label,
                                  torch.ones([1], dtype=input_id.dtype) * self.tokenizer.eos_token_id]) # (-100  xxx <eos>)
            input_id = torch.cat([torch.ones([1], dtype=input_id.dtype) * self.tokenizer.bos_token_id, input_id,
                                  torch.ones([1], dtype=input_id.dtype) * self.tokenizer.eos_token_id]) # (<bos> xxx <eos>)
            labels.append(label)
            input_ids.append(input_id)

        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, 
                                                    batch_first=True, 
                                                    padding_value=self.tokenizer.pad_token_id)
        labels    = torch.nn.utils.rnn.pad_sequence(labels,    
                                                    batch_first=True, 
                                                    padding_value=config.IGNORE_INDEX)
        batch = dict(
            labels=labels,
            input_ids=input_ids,
            attention_masks=input_ids.ne(self.tokenizer.pad_token_id),
        )

        for sample_type in ["face", "raw_face", "frame", "raw_frame", "audio", "raw_audio", "image", "raw_image"]:
            batch_type = sample_type + "s"
            if sample_type in instances[0]:
                datas = [instance[sample_type] for instance in instances]
                if all(x is not None and x.shape == datas[0].shape for x in datas):
                    batch[batch_type] = torch.stack(datas)

        batch["dataset"] = instances[0]["dataset"]
        batch["face_or_frame"] = instances[0]["face_or_frame"]
        return batch


class ConcatDataset(ConcatDataset):
    """拼接多个 Dataset；collater 时只保留各样本共有 key，再交给第一个子数据集的 collater。"""

    def __init__(self, datasets: Iterable[Dataset]) -> None:
        super().__init__(datasets)

    def collater(self, samples):
        """取样本交集 key，用第一个子数据集的 collater 做 batch。"""
        all_keys = set()
        for s in samples:
            all_keys.update(s)

        shared_keys = all_keys
        for s in samples:
            shared_keys = shared_keys & set(s.keys())

        samples_shared_keys = []
        for s in samples:
            samples_shared_keys.append({k: s[k] for k in s.keys() if k in shared_keys})

        return self.datasets[0].collater(samples_shared_keys)
