"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

"""
通用工具函数（my_affectgpt.common）。

提供：URL 判断（is_url）、基于 registry 的缓存/库路径（get_cache_path、get_abs_path）、
JSON 加载、目录创建（makedir）、带协议前缀的绝对路径（abspath）、目录清理（cleanup_dir）、文件大小（get_file_size）等。
"""

import io
import json
import logging
import os
import pickle
import re
import shutil
import urllib
import urllib.error
import urllib.request
from typing import Optional
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import yaml
from iopath.common.download import download
from iopath.common.file_io import file_lock, g_pathmgr
from my_affectgpt.common.registry import registry
from torch.utils.model_zoo import tqdm


def is_url(url_or_filename):
    """判断字符串是否为 http/https URL（依 urlparse 的 scheme）。"""
    parsed = urlparse(url_or_filename)
    return parsed.scheme in ("http", "https")


def get_cache_path(rel_path):
    """将相对路径拼到 registry 中 cache_root 路径下并做 expanduser。"""
    return os.path.expanduser(os.path.join(registry.get_path("cache_root"), rel_path))


def get_abs_path(rel_path):
    """将相对路径拼到 registry 中 library_root 路径下。"""
    return os.path.join(registry.get_path("library_root"), rel_path)


def load_json(filename):
    """从文件读取并解析 JSON，返回 Python 对象。"""
    with open(filename, "r") as f:
        return json.load(f)


def makedir(dir_path):
    """若目录不存在则创建（g_pathmgr.mkdirs）；异常时打印错误并返回 False。"""
    is_success = False
    try:
        if not g_pathmgr.exists(dir_path):
            g_pathmgr.mkdirs(dir_path)
        is_success = True
    except BaseException:
        print(f"Error creating directory: {dir_path}")
    return is_success


def abspath(resource_path: str):
    """若路径不含协议前缀（\\w+://）则转为 os.path.abspath，否则原样返回。"""
    regex = re.compile(r"^\w+://")
    if regex.match(resource_path) is None:
        return os.path.abspath(resource_path)
    else:
        return resource_path


def makedir(dir_path):
    """若目录不存在则创建（g_pathmgr.mkdirs）；异常时 logging 记录并返回 False。"""
    is_success = False
    try:
        if not g_pathmgr.exists(dir_path):
            g_pathmgr.mkdirs(dir_path)
        is_success = True
    except BaseException:
        logging.info(f"Error creating directory: {dir_path}")
    return is_success


def is_url(input_url):
    """判断字符串是否为 http(s):// URL（忽略大小写）。"""
    is_url = re.match(r"^(?:http)s?://", input_url, re.IGNORECASE) is not None
    return is_url


def cleanup_dir(dir):
    """若目录存在则递归删除（shutil.rmtree），并打日志。"""
    if os.path.exists(dir):
        logging.info(f"Deleting directory: {dir}")
        shutil.rmtree(dir)
    logging.info(f"Deleted contents of directory: {dir}")


def get_file_size(filename):
    """返回文件大小（MB）。"""
    size_in_mb = os.path.getsize(filename) / float(1024**2)
    return size_in_mb
