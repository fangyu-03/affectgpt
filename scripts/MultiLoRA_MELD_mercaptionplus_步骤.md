# MultiLoRA（MELD + MERCaptionPlus）从解压到评估 — 每一步命令

所有命令均在**项目根目录**执行：`/data2/zxd/AffectGPT/AffectGPT/AffectGPT/`（即 `train.py` 所在目录）。

---

## 步骤 0：确认环境与路径

```bash
cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT
pwd   # 应输出项目根
ls dataset/dataset/meld-process/MELD.Raw.tar.gz   # 确认压缩包存在
```

---

## 步骤 1：解压 MELD.Raw.tar.gz

```bash
cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT/dataset/dataset/meld-process
tar -xzf MELD.Raw.tar.gz
ls
```

解压后应看到目录 `MELD.Raw/`。若其下还有 `train.tar.gz` 等，需继续解压出视频：

```bash
cd MELD.Raw
# 若有 train.tar.gz / dev.tar.gz / test.tar.gz，逐个解压
[ -f train.tar.gz ] && tar -xzf train.tar.gz
[ -f dev.tar.gz ]   && tar -xzf dev.tar.gz
[ -f test.tar.gz ]  && tar -xzf test.tar.gz
ls
```

确认存在 `train_sent_emo.csv`、`dev_sent_emo.csv`、`test_sent_emo.csv` 以及 `train/`、`dev/`、`test/` 三个目录（内含 `.mp4` 文件）。然后回到项目根：

```bash
cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT
```

---

## 步骤 2：运行 MELD 预处理（生成 subvideo、label.npz、transcription.csv）

在项目根下执行（**把 `data_root` 改成你本机解压后的实际路径**，若解压到 `meld-process/MELD.Raw` 则用下面即可）：

```bash
cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT

python -c "
import os
import sys
sys.path.insert(0, '.')
import config
from toolkit.preprocess.meld import normalize_dataset_format

# 原始 MELD 根目录（含 train_sent_emo.csv 和 train/dev/test 文件夹）
data_root = 'dataset/dataset/meld-process/MELD.Raw'
# 预处理输出目录（与 config.DATA_DIR['MELD'] 一致）
save_root = 'dataset/dataset/meld-process'

normalize_dataset_format(data_root, save_root)
print('MELD 预处理完成。请检查:')
print('  -', os.path.join(save_root, 'subvideo'), '(应有 train_*.mp4, dev_*.mp4, test_*.mp4)')
print('  -', os.path.join(save_root, 'label.npz'))
print('  -', os.path.join(save_root, 'transcription.csv'))
"
```

若脚本要求使用 `transcription-engchi-polish.csv`，可从 `transcription.csv` 复制或按项目流程生成翻译后再放同目录：

```bash
cp dataset/dataset/meld-process/transcription.csv dataset/dataset/meld-process/transcription-engchi-polish.csv
# 如有翻译/润色流程，再替换 transcription-engchi-polish.csv 内容
```

**subaudio、openface_face** 需用项目内已有工具按同一 `name` 生成到 `dataset/dataset/meld-process/subaudio/` 和 `openface_face/`（具体命令见项目 README 或 toolkit 下对应脚本）。

---

## 步骤 3：训练 MultiLoRA（mercaptionplus + MELD）

在项目根下执行：

```bash
cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT

python train.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora.yaml
```

训练结束后，权重与日志在类似目录下：

- `output/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora_<时间戳>/`
- 其中包含 `checkpoint_******.pth`，记下该**时间戳目录名**（例如 `emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora_20250222123456`），后面推理和评估会用到。

---

## 步骤 4：对 MultiLoRA 做推理（生成各数据集的 .npz）

用**同一份** MultiLoRA 配置 + 上一步的 checkpoint 目录做推理。推理脚本会自动在 `output/` 下按配置名找最新或指定时间戳目录；若需指定 checkpoint 目录，可用 `--options` 覆盖配置中的路径。

**方式 A：自动找最新 MultiLoRA 目录（推荐）**

```bash
cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT

python inference_hybird.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora.yaml --dataset merbench
```

**方式 B：明确指定 checkpoint 所在目录名**

若自动找到的不是你要的，可在配置里写死 `ckpt_name`，或通过 options 覆盖。例如指定时间戳目录为 `emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora_20250222123456`：

```bash
python inference_hybird.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora.yaml --dataset merbench \
  --options inference.ckpt_name=emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora_20250222123456
```

推理结果会写入：

- `output/results-{数据集名}/{上一步的「时间戳目录名」}/checkpoint_******.npz`

例如：`output/results-meld/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora_20250222123456/checkpoint_000030_*.npz`。  
评估时用的 **MultiLoRA 目录名** 就是该时间戳目录名。

---

## 步骤 5：评估并生成「AffectGPT + MultiLoRA (meld+mercaptionplus)」表格

在项目根下执行（**将 `<MultiLoRA目录名>` 替换为步骤 4 中实际使用的目录名**，即 `output/results-{dataset}/` 下的那一层目录名）：

```bash
cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT

python evaluation-scoreonly.py --unibench --save_table unibench_multilora_meld_mercaptionplus.csv \
  --multilora_model '<MultiLoRA目录名>' \
  --multilora_label ' (meld+mercaptionplus)'
```

示例（目录名为 `emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora_20250222123456` 时）：

```bash
python evaluation-scoreonly.py --unibench --save_table unibench_multilora_meld_mercaptionplus.csv \
  --multilora_model 'emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora_20250222123456' \
  --multilora_label ' (meld+mercaptionplus)'
```

生成的表格中会有一行：**「AffectGPT + MultiLoRA (meld+mercaptionplus)」**，并保存到 `unibench_multilora_meld_mercaptionplus.csv`。

---

## 步骤汇总（复制用）

```bash
# 0. 进入项目根
cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT

# 1. 解压 MELD
cd dataset/dataset/meld-process && tar -xzf MELD.Raw.tar.gz && cd MELD.Raw && for f in train.tar.gz dev.tar.gz test.tar.gz; do [ -f "$f" ] && tar -xzf "$f"; done && cd /data2/zxd/AffectGPT/AffectGPT/AffectGPT

# 2. MELD 预处理（生成 subvideo、label.npz、transcription.csv）
python -c "
import sys; sys.path.insert(0, '.')
from toolkit.preprocess.meld import normalize_dataset_format
normalize_dataset_format('dataset/dataset/meld-process/MELD.Raw', 'dataset/dataset/meld-process')
"
cp dataset/dataset/meld-process/transcription.csv dataset/dataset/meld-process/transcription-engchi-polish.csv

# 3. 训练 MultiLoRA
python train.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora.yaml

# 4. 推理（把下面目录名换成你训练输出的时间戳目录名）
python inference_hybird.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora.yaml --dataset merbench

# 5. 评估（把 <MultiLoRA目录名> 换成步骤4结果目录名）
python evaluation-scoreonly.py --unibench --save_table unibench_multilora_meld_mercaptionplus.csv --multilora_model '<MultiLoRA目录名>' --multilora_label ' (meld+mercaptionplus)'
```

按顺序执行并替换其中的 `<MultiLoRA目录名>` 即可完成从解压到评估的全流程。
