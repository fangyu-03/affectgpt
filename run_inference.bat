@echo off
REM AffectGPT 推理脚本 (Windows)
REM 使用方法: run_inference.bat

REM 设置 GPU
set CUDA_VISIBLE_DEVICES=0

REM 设置配置文件
set CFG_PATH=train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz.yaml

REM 推理生成 OV labels
echo ========== 开始推理: 生成 OV Labels ==========
python -u inference_hybird.py --zeroshot --dataset=inferenceData --cfg-path=%CFG_PATH% --options "inference.test_epochs=30-60" "inference.skip_epoch=5"

echo ========== 推理完成 ==========

REM 评估结果
echo ========== 开始评估 ==========
python evaluation-scoreonly.py

echo ========== 评估完成 ==========

pause

