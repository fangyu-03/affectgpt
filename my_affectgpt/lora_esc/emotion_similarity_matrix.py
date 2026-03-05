# -*- coding: utf-8 -*-
"""
方向一 (LoRA-ESC)：情绪标签语义相似度矩阵。
从情感词典（HowNet/知网等）预计算所有情绪标签的相似度矩阵，供对比损失使用。
数据文件可放在：当前项目下 lora_esc/data/emotion_similarity_matrix.json
"""

import os
import json
from typing import List, Dict, Optional, Tuple

import torch


# 默认数据目录（相对本文件所在包）；也可通过环境变量 LORA_ESC_DATA_DIR 覆盖
def _default_data_dir() -> str:
    base = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "data")


def load_emotion_similarity_matrix(
    path: Optional[str] = None,
) -> Tuple[List[str], torch.Tensor]:
    """
    从 JSON 文件加载情绪标签列表与相似度矩阵。

    JSON 格式示例：
    {
        "labels": ["欣慰", "狂喜", "悲伤", "委屈", "中性", ...],
        "matrix": [[1.0, 0.6, 0.1, ...], [0.6, 1.0, ...], ...]
    }
    或使用 pairwise 格式：
    {
        "labels": ["欣慰", "狂喜", ...],
        "pairwise": {"欣慰-狂喜": 0.6, "欣慰-悲伤": 0.1, ...}
    }

    返回:
        labels: 情绪标签列表，与矩阵行列顺序一致
        matrix: [N, N] 的相似度矩阵，取值 [0, 1]，对角线为 1
    """
    if path is None:
        data_dir = os.environ.get("LORA_ESC_DATA_DIR", _default_data_dir())
        path = os.path.join(data_dir, "emotion_similarity_matrix.json")

    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"未找到情绪相似度矩阵文件: {path}\n"
            "请从情感词典（HowNet/知网等）预计算后保存为该 JSON，或使用 build_placeholder_similarity_matrix 生成占位矩阵。"
        )

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    labels = data["labels"]
    n = len(labels)
    label2idx = {w: i for i, w in enumerate(labels)}

    if "matrix" in data:
        matrix = data["matrix"]
        if len(matrix) != n or (matrix and len(matrix[0]) != n):
            raise ValueError("matrix 行/列数需与 labels 长度一致")
        out = torch.tensor(matrix, dtype=torch.float32)
    elif "pairwise" in data:
        out = torch.eye(n, dtype=torch.float32)
        for key, val in data["pairwise"].items():
            parts = key.split("-")
            if len(parts) != 2:
                continue
            a, b = parts[0].strip(), parts[1].strip()
            if a in label2idx and b in label2idx:
                i, j = label2idx[a], label2idx[b]
                out[i, j] = out[j, i] = float(val)
    else:
        raise ValueError("JSON 需包含 'matrix' 或 'pairwise'")

    return labels, out


def build_placeholder_similarity_matrix(
    labels: List[str],
    same_label_sim: float = 1.0,
    other_sim: float = 0.0,
) -> Tuple[List[str], torch.Tensor]:
    """
    构建占位情绪相似度矩阵（无情感词典时可先用此）。
    对角线为 same_label_sim，其余为 other_sim；后续可替换为 HowNet/知网 预计算矩阵。

    Args:
        labels: 情绪标签列表（如 mercaptionplus 的开放集标签去重）
        same_label_sim: 同一标签相似度，默认 1.0
        other_sim: 不同标签相似度，默认 0.0

    Returns:
        labels, matrix [N, N]
    """
    n = len(labels)
    matrix = torch.full((n, n), other_sim, dtype=torch.float32)
    matrix.fill_diagonal_(same_label_sim)
    return labels, matrix


def get_label_to_index(labels: List[str]) -> Dict[str, int]:
    """标签到下标的映射。"""
    return {w: i for i, w in enumerate(labels)}
