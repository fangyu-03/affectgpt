"""
视频-文本预训练任务（改编自 salesforce@LAVIS）。
注册为 "video_text_pretrain"，继承 BaseTask；evaluation 在此任务中不实现（直接 pass），
实际评估由子任务或外部流程完成。

Copyright (c) 2022, salesforce.com, inc.
All rights reserved.
SPDX-License-Identifier: BSD-3-Clause
For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

from my_affectgpt.common.registry import registry
from my_affectgpt.tasks.base_task import BaseTask


@registry.register_task("video_text_pretrain")
class VideoTextPretrainTask(BaseTask):
    """视频-文本预训练任务基类：继承 BaseTask，evaluation 为空实现。"""

    def __init__(self):
        super().__init__()

    def evaluation(self, model, data_loader, cuda_enabled=True):
        """本任务不做 dataloader 遍历评估，直接 pass。"""
        pass
