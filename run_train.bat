@echo off
REM AffectGPT 训练脚本 (Windows)
REM 使用方法: run_train.bat

REM 设置 GPU
set CUDA_VISIBLE_DEVICES=0

REM 设置配置文件
set CFG_PATH=train_configs/emercoarse_highlevelfilter4_outputhybird_bestsetup_bestfusion_lz.yaml

REM 开始训练
echo ========== 开始训练 ==========
python -u train.py --cfg-path=%CFG_PATH%

echo ========== 训练完成 ==========

pause

