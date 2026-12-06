@echo off
rem Phase 2 fallback: robust YOLO11s (seeds 0-2) on the laptop, same settings as the Kaggle runs.
rem Each run resumes automatically (up to 3 attempts) if Windows runs out of memory; finished runs are skipped.
setlocal
cd /d "%~dp0yolov5"
call "%~dp0venv\Scripts\activate"
set WANDB_MODE=disabled
for %%K in (0 1 2) do call :train %%K
goto :end

:train
set NAME=yolo11s_seed%1_rob_all
set LAST=runs\train\%NAME%\weights\last.pt
for /L %%T in (1,1,3) do (
  if exist "%LAST%" (
    echo === %NAME%: resuming from last.pt, attempt %%T ===
    yolo detect train resume model=%LAST%
  ) else (
    echo === %NAME%: starting, attempt %%T ===
    yolo detect train model=yolo11s.pt data=..\data\robust\cw12_seed%1_train_all.yaml epochs=300 imgsz=640 batch=16 device=0 seed=%1 optimizer=SGD lr0=0.01 momentum=0.937 weight_decay=0.0005 warmup_epochs=3 cos_lr=True patience=100 workers=2 project=runs/train name=%NAME% exist_ok=True
  )
  if not errorlevel 1 goto :eof
)
goto :eof

:end
endlocal
