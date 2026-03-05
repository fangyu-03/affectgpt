@echo off
REM AffectGPT 单样本推理脚本 (Windows)
REM 使用方法: run_inference_sample.bat

REM 设置 GPU
set CUDA_VISIBLE_DEVICES=0

REM 设置配置文件
set CFG_PATH=train_configs/mercaptionplus_outputhybird_bestsetup_bestfusion_frame_lz.yaml

REM 设置视频、音频和字幕路径
set VIDEO_PATH=demo/sample_00000000.mp4
set AUDIO_PATH=demo/sample_00000000.wav
set SUBTITLE=I don't know! I, I, I don't have experience in this area.

REM 单样本推理
echo ========== 开始单样本推理 ==========
python -u inference_sample.py --zeroshot --video_path=%VIDEO_PATH% --audio_path=%AUDIO_PATH% --subtitle="%SUBTITLE%" --cfg-path=%CFG_PATH% --options "inference.test_epoch=30"

echo ========== 推理完成 ==========

pause

