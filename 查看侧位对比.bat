@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\benchmark_pose_matrix.py --glob "raw_capture/pose_*" %*
) else (
    python scripts\benchmark_pose_matrix.py --glob "raw_capture/pose_*" %*
)
pause
