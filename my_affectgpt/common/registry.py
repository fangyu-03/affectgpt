"""
 Copyright (c) 2022, salesforce.com, inc.
 All rights reserved.
 SPDX-License-Identifier: BSD-3-Clause
 For full license text, see the LICENSE_Lavis file in the repo root or https://opensource.org/licenses/BSD-3-Clause
"""

"""
全局注册表（my_affectgpt.common）。

统一管理 builder/task/model/processor/visual_encoder/acoustic_encoder/lr_scheduler/runner 等名称到类或路径的映射，
以及 state（如 configuration）、paths；提供各 register_* 装饰器、get_*/list_* 查询、get/unregister 等。
"""


class Registry:
    """类属性 mapping 存各类 name -> 类或对象；通过 register_* 注册、get_*/list_* 查询。"""

    mapping = {
        "builder_name_mapping": {},
        "task_name_mapping": {},
        "processor_name_mapping": {},
        "model_name_mapping": {},
        "lr_scheduler_name_mapping": {},
        "runner_name_mapping": {},
        "visual_encoder_mapping": {},
        "acoustic_encoder_mapping": {},
        "state": {},
        "paths": {},
    }

    @classmethod
    def register_builder(cls, name):
        r"""Register a dataset builder to registry with key 'name'

        Args:
            name: Key with which the builder will be registered.

        Usage:

            from affectgpt.common.registry import registry
            from affectgpt.datasets.base_dataset_builder import BaseDatasetBuilder
        """

        def wrap(builder_cls):
            from my_affectgpt.datasets.builders.base_dataset_builder import BaseDatasetBuilder

            assert issubclass(
                builder_cls, BaseDatasetBuilder
            ), "All builders must inherit BaseDatasetBuilder class, found {}".format(
                builder_cls
            )
            if name in cls.mapping["builder_name_mapping"]:
                raise KeyError(
                    "Name '{}' already registered for {}.".format(
                        name, cls.mapping["builder_name_mapping"][name]
                    )
                )
            cls.mapping["builder_name_mapping"][name] = builder_cls
            return builder_cls

        return wrap

    @classmethod
    def register_task(cls, name):
        r"""Register a task to registry with key 'name'

        Args:
            name: Key with which the task will be registered.

        Usage:

            from affectgpt.common.registry import registry
        """

        def wrap(task_cls):
            from my_affectgpt.tasks.base_task import BaseTask

            assert issubclass(
                task_cls, BaseTask
            ), "All tasks must inherit BaseTask class"
            if name in cls.mapping["task_name_mapping"]:
                raise KeyError(
                    "Name '{}' already registered for {}.".format(
                        name, cls.mapping["task_name_mapping"][name]
                    )
                )
            cls.mapping["task_name_mapping"][name] = task_cls
            return task_cls

        return wrap

    @classmethod
    def register_model(cls, name):
        r"""Register a task to registry with key 'name'

        Args:
            name: Key with which the task will be registered.

        Usage:

            from affectgpt.common.registry import registry
        """

        def wrap(model_cls):
            from my_affectgpt.models.base_model import BaseModel

            assert issubclass(
                model_cls, BaseModel
            ), "All models must inherit BaseModel class"
            if name in cls.mapping["model_name_mapping"]:
                raise KeyError(
                    "Name '{}' already registered for {}.".format(
                        name, cls.mapping["model_name_mapping"][name]
                    )
                )
            cls.mapping["model_name_mapping"][name] = model_cls
            return model_cls

        return wrap

    @classmethod
    def register_processor(cls, name):
        r"""Register a processor to registry with key 'name'

        Args:
            name: Key with which the task will be registered.

        Usage:

            from affectgpt.common.registry import registry
        """

        def wrap(processor_cls):
            from my_affectgpt.processors import BaseProcessor

            assert issubclass(
                processor_cls, BaseProcessor
            ), "All processors must inherit BaseProcessor class"
            if name in cls.mapping["processor_name_mapping"]:
                raise KeyError(
                    "Name '{}' already registered for {}.".format(
                        name, cls.mapping["processor_name_mapping"][name]
                    )
                )
            cls.mapping["processor_name_mapping"][name] = processor_cls
            return processor_cls

        return wrap


    @classmethod
    def register_visual_encoder(cls, name):
        """注册视觉编码器类到 visual_encoder_mapping；重复 name 会 KeyError。"""

        def wrap(encoder_cls):
            if name in cls.mapping["visual_encoder_mapping"]:
                raise KeyError(
                    "Name '{}' already registered for {}.".format(
                        name, cls.mapping["visual_encoder_mapping"][name]
                    )
                )
            cls.mapping["visual_encoder_mapping"][name] = encoder_cls
            return encoder_cls

        return wrap


    @classmethod
    def register_acoustic_encoder(cls, name):
        """注册声学编码器类到 acoustic_encoder_mapping；重复 name 会 KeyError。"""

        def wrap(encoder_cls):
            if name in cls.mapping["acoustic_encoder_mapping"]:
                raise KeyError(
                    "Name '{}' already registered for {}.".format(
                        name, cls.mapping["acoustic_encoder_mapping"][name]
                    )
                )
            cls.mapping["acoustic_encoder_mapping"][name] = encoder_cls
            return encoder_cls

        return wrap


    @classmethod
    def register_lr_scheduler(cls, name):
        r"""Register a model to registry with key 'name'

        Args:
            name: Key with which the task will be registered.

        Usage:

            from affectgpt.common.registry import registry
        """

        def wrap(lr_sched_cls):
            if name in cls.mapping["lr_scheduler_name_mapping"]:
                raise KeyError(
                    "Name '{}' already registered for {}.".format(
                        name, cls.mapping["lr_scheduler_name_mapping"][name]
                    )
                )
            cls.mapping["lr_scheduler_name_mapping"][name] = lr_sched_cls
            return lr_sched_cls

        return wrap

    @classmethod
    def register_runner(cls, name):
        r"""Register a model to registry with key 'name'

        Args:
            name: Key with which the task will be registered.

        Usage:

            from affectgpt.common.registry import registry
        """

        def wrap(runner_cls):
            if name in cls.mapping["runner_name_mapping"]:
                raise KeyError(
                    "Name '{}' already registered for {}.".format(
                        name, cls.mapping["runner_name_mapping"][name]
                    )
                )
            cls.mapping["runner_name_mapping"][name] = runner_cls
            return runner_cls

        return wrap

    @classmethod
    def register_path(cls, name, path):
        r"""Register a path to registry with key 'name'

        Args:
            name: Key with which the path will be registered.

        Usage:

            from affectgpt.common.registry import registry
        """
        assert isinstance(path, str), "All path must be str."
        if name in cls.mapping["paths"]:
            raise KeyError("Name '{}' already registered.".format(name))
        cls.mapping["paths"][name] = path

    @classmethod
    def register(cls, name, obj):
        """将 obj 存入 state；name 可为点分路径（如 'a.b.c'），会按路径创建嵌套 dict 并写入最后一键。"""
        path = name.split(".")
        current = cls.mapping["state"]

        for part in path[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]

        current[path[-1]] = obj

    @classmethod
    def get_builder_class(cls, name):
        """按名称取 dataset builder 类，不存在返回 None。"""
        return cls.mapping["builder_name_mapping"].get(name, None)

    @classmethod
    def get_visual_encoder_class(cls, name):
        """按名称取视觉编码器类，不存在返回 None。"""
        return cls.mapping["visual_encoder_mapping"].get(name, None)

    @classmethod
    def get_acoustic_encoder_class(cls, name):
        """按名称取声学编码器类，不存在返回 None。"""
        return cls.mapping["acoustic_encoder_mapping"].get(name, None)

    @classmethod
    def get_model_class(cls, name):
        """按名称取模型类，不存在返回 None。"""
        return cls.mapping["model_name_mapping"].get(name, None)

    @classmethod
    def get_task_class(cls, name):
        """按名称取 task 类，不存在返回 None。"""
        return cls.mapping["task_name_mapping"].get(name, None)

    @classmethod
    def get_processor_class(cls, name):
        """按名称取 processor 类，不存在返回 None。"""
        return cls.mapping["processor_name_mapping"].get(name, None)

    @classmethod
    def get_lr_scheduler_class(cls, name):
        """按名称取学习率调度器类，不存在返回 None。"""
        return cls.mapping["lr_scheduler_name_mapping"].get(name, None)

    @classmethod
    def get_runner_class(cls, name):
        """按名称取 runner 类，不存在返回 None。"""
        return cls.mapping["runner_name_mapping"].get(name, None)

    @classmethod
    def list_runners(cls):
        """返回已注册 runner 名称的排序列表。"""
        return sorted(cls.mapping["runner_name_mapping"].keys())

    @classmethod
    def list_models(cls):
        """返回已注册 model 名称的排序列表。"""
        return sorted(cls.mapping["model_name_mapping"].keys())

    @classmethod
    def list_tasks(cls):
        """返回已注册 task 名称的排序列表。"""
        return sorted(cls.mapping["task_name_mapping"].keys())

    @classmethod
    def list_processors(cls):
        """返回已注册 processor 名称的排序列表。"""
        return sorted(cls.mapping["processor_name_mapping"].keys())

    @classmethod
    def list_lr_schedulers(cls):
        """返回已注册 lr_scheduler 名称的排序列表。"""
        return sorted(cls.mapping["lr_scheduler_name_mapping"].keys())

    @classmethod
    def list_datasets(cls):
        """返回已注册 dataset builder 名称的排序列表。"""
        return sorted(cls.mapping["builder_name_mapping"].keys())

    @classmethod
    def get_path(cls, name):
        """按名称取路径，不存在返回 None。"""
        return cls.mapping["paths"].get(name, None)

    @classmethod
    def get(cls, name, default=None, no_warning=False):
        """按点分键名（如 'a.b.c'）从 state 中取值；不存在则返回 default，非 no_warning 且存在 writer 时会打 warning。"""
        original_name = name
        name = name.split(".")
        value = cls.mapping["state"]
        for subname in name:
            value = value.get(subname, default)
            if value is default:
                break

        if (
            "writer" in cls.mapping["state"]
            and value == default
            and no_warning is False
        ):
            cls.mapping["state"]["writer"].warning(
                "Key {} is not present in registry, returning default value "
                "of {}".format(original_name, default)
            )
        return value

    @classmethod
    def unregister(cls, name):
        """从 state 中移除并返回指定键对应的项，不存在则返回 None。"""
        return cls.mapping["state"].pop(name, None)


registry = Registry()
