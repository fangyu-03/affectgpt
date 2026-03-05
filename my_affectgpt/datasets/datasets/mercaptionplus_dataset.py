"""
MERCaption+ 多模态情感数据集（my_affectgpt.datasets.datasets）。

仅使用 config 中的 audio、video、face 三个根目录，不使用 audio2/face2/video2 等。
从 DATA_DIR 下 track2_train_mercaptionplus.csv（开放集标签）、track3_train_mercaptionplus.csv（描述/reason）、
PATH_TO_TRANSCRIPTIONS（字幕）构建 annotation；按三目录实际文件过滤样本，支持 CSV 名与本地名的映射（如 samplenew3_* -> sample_* / samplenew_*）。
label_type_candidates 为 ['description', 'ovlabel']。
"""

import os
import pandas as pd

from toolkit.utils.functions import string_to_list
from my_affectgpt.datasets.datasets.base_dataset import BaseDataset
import config


class MERCaptionPlus_Dataset(BaseDataset):
    """MERCaption+ 数据集：仅使用 audio/video/face 三目录，由 CSV 构建 description/ovlabel 与字幕，再按三目录文件存在性过滤。"""

    def __init__(
        self,
        dataset_cfg=None,
        split="train",
        model_cfg=None,
        vis_processor=None,
        txt_processor=None,
        img_processor=None,
    ):
        self.dataset = "MERCaptionPlus"
        self.split = split

        self.label_type = getattr(dataset_cfg, "label_type", "hybird")
        self.face_or_frame = getattr(dataset_cfg, "face_or_frame", "multiface_audio_face_text")
        self.needed_data = self.get_needed_data(self.face_or_frame)

        print(f"[MERCaptionPlus] split={self.split} label_type={self.label_type} face_or_frame={self.face_or_frame}")
        print(f"[MERCaptionPlus] needed_data={self.needed_data}")

        vis_root = config.PATH_TO_RAW_VIDEO[self.dataset]
        wav_root = config.PATH_TO_RAW_AUDIO[self.dataset]
        face_root = config.PATH_TO_RAW_FACE[self.dataset]

        ov_path = os.path.join(config.DATA_DIR[self.dataset], "track2_train_mercaptionplus.csv")
        df_ov = pd.read_csv(ov_path)
        name2openset = {}
        for _, row in df_ov.iterrows():
            name = row["name"]
            openset = string_to_list(row["openset"])
            if len(openset) == 0:
                openset = ["neutral"]
            name2openset[name] = ", ".join(openset)

        desc_path = os.path.join(config.DATA_DIR[self.dataset], "track3_train_mercaptionplus.csv")
        df_desc = pd.read_csv(desc_path)
        name2reason = {row["name"]: row["reason"] for _, row in df_desc.iterrows()}

        subtitle_csv = config.PATH_TO_TRANSCRIPTIONS[self.dataset]
        df_sub = pd.read_csv(subtitle_csv)
        name2subtitle = {}
        for _, row in df_sub.iterrows():
            name = row["name"]
            subtitle = row["english"]
            if pd.isna(subtitle):
                subtitle = ""
            name2subtitle[name] = subtitle

        self.annotation = []
        for name in name2openset:
            self.annotation.append(
                {
                    "name": name,
                    "subtitle": name2subtitle.get(name, ""),
                    "description": name2reason.get(name, ""),
                    "ovlabel": name2openset.get(name, "neutral"),
                }
            )

        self.label_type_candidates = ["description", "ovlabel"]

        video_names = self._scan_video_names(vis_root)
        audio_names = self._scan_audio_names(wav_root)
        face_names = self._scan_face_names(face_root)

        print(f"[MERCaptionPlus] scan video={len(video_names)} audio={len(audio_names)} face={len(face_names)}")

        def mapped_video_name(csv_name: str) -> str:
            return csv_name

        def mapped_audio_candidates(csv_name: str):
            """CSV 名为 samplenew3_* 时同时尝试 sample_*。"""
            cands = [csv_name]
            if csv_name.startswith("samplenew3_"):
                cands.append(csv_name.replace("samplenew3_", "sample_", 1))
            return cands

        def mapped_face_candidates(csv_name: str):
            """CSV 名为 samplenew3_* 时同时尝试 samplenew_*。"""
            cands = [csv_name]
            if csv_name.startswith("samplenew3_"):
                cands.append(csv_name.replace("samplenew3_", "samplenew_", 1))
            return cands

        def any_in(cands, name_set) -> bool:
            return any(c in name_set for c in cands)

        def keep(sample_name: str) -> bool:
            """按 needed_data 检查 video/audio/face 三目录中是否均存在对应文件（含名称映射）。"""
            if "frame" in self.needed_data:
                v = mapped_video_name(sample_name)
                if v not in video_names:
                    return False

            if "audio" in self.needed_data:
                if not any_in(mapped_audio_candidates(sample_name), audio_names):
                    return False

            if "face" in self.needed_data:
                if not any_in(mapped_face_candidates(sample_name), face_names):
                    return False

            return True

        before = len(self.annotation)
        self.annotation = [s for s in self.annotation if keep(s["name"])]
        after = len(self.annotation)
        print(f"[MERCaptionPlus] filtered samples: {before} -> {after}")

        if after == 0:
            raise RuntimeError(
                "0 samples left after filtering.\n"
                "说明：CSV(name) 与本地 audio/video/face 三个目录的命名仍不匹配。\n"
                "请检查：\n"
                "  1) config.PATH_TO_RAW_VIDEO/AUDIO/FACE 是否分别指向 video/audio/face（不是 video2/audio2/face2）\n"
                "  2) 命名规则是否符合：video=samplenew3_*, audio=sample_*, face=samplenew_*（或调整映射函数）"
            )

        super().__init__(
            vis_processor=vis_processor,
            txt_processor=txt_processor,
            img_processor=img_processor,
            vis_root=vis_root,
            ann_path="",
            face_root=face_root,
            wav_root=wav_root,
            model_cfg=model_cfg,
            dataset_cfg=dataset_cfg,
        )

    def _scan_video_names(self, vis_root: str):
        """扫描 vis_root 下所有 .mp4 的文件名（不含扩展名）集合。"""
        names = set()
        if os.path.isdir(vis_root):
            for fn in os.listdir(vis_root):
                if fn.endswith(".mp4"):
                    names.add(os.path.splitext(fn)[0])
        return names

    def _scan_audio_names(self, wav_root: str):
        """扫描 wav_root 下所有 .wav 的文件名（不含扩展名）集合。"""
        names = set()
        if os.path.isdir(wav_root):
            for fn in os.listdir(wav_root):
                if fn.endswith(".wav"):
                    names.add(os.path.splitext(fn)[0])
        return names

    def _scan_face_names(self, face_root: str):
        """扫描 face_root：支持 face/<name>/<name>.npy、face/<name>.npy，或 face/<name>/ 下任意 .npy 兜底。"""
        names = set()
        if not os.path.isdir(face_root):
            return names

        for fn in os.listdir(face_root):
            p = os.path.join(face_root, fn)
            if fn.endswith(".npy") and os.path.isfile(p):
                names.add(os.path.splitext(fn)[0])
            elif os.path.isdir(p):
                name = fn
                npy1 = os.path.join(face_root, name, name + ".npy")
                if os.path.exists(npy1):
                    names.add(name)
                else:
                    try:
                        for sub in os.listdir(p):
                            if sub.endswith(".npy"):
                                names.add(name)
                                break
                    except Exception:
                        pass

        return names

    def _get_video_path(self, sample):
        """返回样本视频路径：vis_root / {name}.mp4。"""
        name = sample["name"]
        return os.path.join(self.vis_root, name + ".mp4")

    def _get_audio_path(self, sample):
        """优先 name.wav；若不存在且 name 为 samplenew3_ 前缀则尝试 sample_*.wav。"""
        name = sample["name"]

        cands = [os.path.join(self.wav_root, f"{name}.wav")]
        if name.startswith("samplenew3_"):
            n2 = name.replace("samplenew3_", "sample_", 1)
            cands.append(os.path.join(self.wav_root, f"{n2}.wav"))

        for p in cands:
            if os.path.exists(p):
                return p

        return cands[0]

    def _get_face_path(self, sample):
        """优先 face/<name>/<name>.npy 或 face/<name>.npy；若 name 为 samplenew3_ 前缀则再尝试 samplenew_ 映射。"""
        name = sample["name"]

        def cand_paths(n):
            return [
                os.path.join(self.face_root, n, n + ".npy"),
                os.path.join(self.face_root, n + ".npy"),
            ]

        for p in cand_paths(name):
            if os.path.exists(p):
                return p

        if name.startswith("samplenew3_"):
            n2 = name.replace("samplenew3_", "samplenew_", 1)
            for p in cand_paths(n2):
                if os.path.exists(p):
                    return p

        return os.path.join(self.face_root, name, name + ".npy")

    def func_get_qa_description(self, sample, question_only=False):
        """返回描述类 QA：推理情感状态并给出理由。"""
        question = "Please infer the person's emotional state and provide your reasoning process."
        if question_only:
            return question
        return {"question": question, "answer": sample.get("description", "")}

    def func_get_qa_ovlabel(self, sample, question_only=False):
        """返回开放词汇情感标签 QA。"""
        question = "Please recognize all possible emotional states of the character."
        if question_only:
            return question
        return {"question": question, "answer": f"The character's emotional state is {sample.get('ovlabel', 'neutral')}."}
