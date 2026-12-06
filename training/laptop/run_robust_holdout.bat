@echo off
rem Phase 2 ablation: YOLOv5s on seed 0, trained with one corruption held out each time.
rem Each run restarts or resumes automatically (up to 3 attempts) if Windows runs out of memory.
rem Runs that already finished are skipped (YOLOv5 reports 'nothing to resume').
setlocal
cd /d "%~dp0yolov5"
call "%~dp0venv\Scripts\activate"
for %%V in (hold_blur hold_light hold_lowres) do call :train s 0 %%V
goto :end

:train
rem %1 = model size (n/s/m), %2 = split seed, %3 = training variant (all, hold_blur, ...)
set NAME=%1_seed%2_rob_%3
set LAST=runs\train\%NAME%\weights\last.pt
for /L %%T in (1,1,3) do (
  if exist "%LAST%" (
    echo === %NAME%: resuming from last.pt, attempt %%T ===
    python train.py --resume %LAST%
  ) else (
    echo === %NAME%: starting, attempt %%T ===
    python train.py --data ..\data\robust\cw12_seed%2_train_%3.yaml --weights yolov5%1.pt --img 640 --batch 16 --epochs 300 --workers 2 --cos-lr --seed %2 --name %NAME% --exist-ok
  )
  if not errorlevel 1 goto :eof
)
goto :eof

:end
endlocal
