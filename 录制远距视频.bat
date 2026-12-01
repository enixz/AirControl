@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" scripts\record_pose_matrix.py --segments yaw000_far,yaw045_far,yaw090_far,yaw135_far,yaw180_far %*
) else (
    python scripts\record_pose_matrix.py --segments yaw000_far,yaw045_far,yaw090_far,yaw135_far,yaw180_far %*
)
pause
