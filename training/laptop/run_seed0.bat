@echo off
rem Train YOLOv5n, s and m on split seed 0, then test each on that split's held-out test set.
rem Run from anywhere: paths are relative to this file's folder.
setlocal
cd /d "%~dp0yolov5"
call "%~dp0venv\Scripts\activate"
for %%M in (n s m) do (
  python train.py --data ..\data\cw12_seed0.yaml --weights yolov5%%M.pt --img 640 --batch 16 --epochs 300 --workers 2 --cos-lr --seed 0 --name %%M_seed0
  python val.py --data ..\data\cw12_seed0.yaml --weights runs\train\%%M_seed0\weights\best.pt --img 640 --batch 16 --task test --workers 2 --name %%M_seed0_test
)
endlocal
