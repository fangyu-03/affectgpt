# AffectGPT + MultiLoRA（mercaptionplus + meld）混合训练与评估

## 1. 训练

```bash
cd /home/zxd/AffectGPT/AffectGPT/AffectGPT
python train.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora.yaml
```

- 输出目录：`output/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora/<时间戳>/`
- 时间戳目录名形如：`emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora_202502241200`
- 训练结束后记下该**时间戳目录名**，后面推理和评估要用。

## 2. 推理（生成 .npz 供评估用）

对 MER-UniBench 默认列表（含 MELD）推理，或只对 MELD 推理：

```bash
# 用默认列表（MELD, IEMOCAPFour, CMUMOSI, CMUMOSEI, SIMS, SIMSv2, OVMERDPlus）
python inference_hybird.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora.yaml --dataset=inferenceData

# 或只推理 MELD
python inference_hybird.py --cfg-path train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora.yaml --dataset=meld
```

- 若 YAML 里 `inference.ckpt_name` 为 `xxx`，脚本会自动在 `output/emercoarse_..._lora_multilora/` 下找最新时间戳目录作为 checkpoint 根目录。
- 若需指定某一轮训练：  
  `--options inference.ckpt_name=emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora_<时间戳>`
- 结果写入：`output/results-meld/<时间戳目录名>/checkpoint_*.npz` 等。

## 3. 评估（看结果是否变好）

在**仅读已有 .npz** 的前提下，做对比表（含「AffectGPT + MultiLoRA」一行）：

```bash
# 指定要对比的数据集（如 meld），并指定 MultiLoRA 模型目录名
python evaluation-scoreonly.py --save_table output/multilora_mercaptionplus_meld.csv --datasets meld --multilora_model emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora_<时间戳> --multilora_label " (mercaptionplus+meld)"
```

- 将 `<时间戳>` 换成你训练得到的时间戳目录名（与 `output/results-meld/` 下目录名一致）。
- 表格会包含：AffectGPT (原生)、AffectGPT + LoRA (基线)、AffectGPT + MultiLoRA (mercaptionplus+meld)，便于看混合训练后 MELD 是否变好。

若要跑 MER-UniBench 全表（9 个数据集）：

```bash
python evaluation-scoreonly.py --save_table output/mer_unibench_multilora.csv --unibench --models "AffectGPT (原生):emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz,AffectGPT+LoRA:emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora,AffectGPT+MultiLoRA:emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora_<时间戳>"
```

同样把 `<时间戳>` 换成实际目录名。

## 配置说明

- 当前 MultiLoRA 配置：`train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lora_multilora.yaml`
- 已包含数据集：`mercaptionplus` + `meld`（meld 为 `label_type: onehot_wo_candidates`）。
- 无需改库或版本，按上述顺序执行即可完成「训练 → 推理 → 评估」并对比结果是否变好。
