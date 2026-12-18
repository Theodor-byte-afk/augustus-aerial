@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Augustus Aerial - Modell 2 (Head) + Modell 3 (PTZ Pose)
echo ============================================================
echo [1/2] Generating 144 Head-PointCloud images (fast DMD2 4-step)...
".venv\Scripts\python.exe" "03_batch_generate_comfy.py" --prompts "prompts\head_pointcloud_144_prompts.json" --mode fast --images-out "output_head\images" --meta-out "output_head\meta" --resume

echo [2/2] Generating 144 PTZ-Zoom Skeleton/Pose images (fast DMD2 4-step)...
".venv\Scripts\python.exe" "03_batch_generate_comfy.py" --prompts "prompts\pose_ptz_zoom_144_prompts.json" --mode fast --images-out "output_pose\images" --meta-out "output_pose\meta" --resume
pause
