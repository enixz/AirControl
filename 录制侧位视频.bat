@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\record_pose_matrix.py %*
) else (
    python scripts\record_pose_matrix.py %*
)
pause
