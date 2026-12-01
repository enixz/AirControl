# -*- mode: python ; coding: utf-8 -*-
import os
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = os.path.abspath(SPECPATH)
CONSOLE_BUILD = os.environ.get("AIRCONTROL_BUILD_CONSOLE") == "1"

# build.py 从 app/version.py 生成合法的 Windows VSVersionInfo 临时文件。
# 显式要求该文件，避免把普通版本字符串误当成资源文件路径。
VERSION_FILE = os.environ.get("AIRCONTROL_VERSION_FILE")
if not VERSION_FILE or not os.path.isfile(VERSION_FILE):
    raise RuntimeError("请通过 python build.py 构建，以生成 Windows 版本资源")


def add_data_if_present(items, source, destination):
    path = os.path.join(ROOT, source)
    if os.path.exists(path):
        items.append((path, destination))


datas = []
binaries = []

for package in ("mediapipe", "sherpa_onnx"):
    datas += collect_data_files(package)
    binaries += collect_dynamic_libs(package)

add_data_if_present(datas, "config.defaults.json", ".")
add_data_if_present(datas, "gesture_recognizer.task", ".")
add_data_if_present(datas, os.path.join("models", "hand_landmarker.task"), "models")
# hand_yolov8n.onnx 不打包：其 ONNX 元数据标为 AGPL-3.0，与仓库 Apache-2.0
# 许可证冲突。用户如需 hagrid_yolo 引擎或 engine_auto_switch 远距自动切换，
# 请参考 README 中的说明自行下载并放入 models/ 目录。
for kws_file in (
    "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
    "decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
    "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx",
    "tokens.txt",
):
    add_data_if_present(
        datas,
        os.path.join("models", "kws-zh-wenetspeech", kws_file),
        os.path.join("models", "kws-zh-wenetspeech"),
    )
add_data_if_present(
    datas,
    os.path.join("app", "voice_keywords", "keywords.txt"),
    os.path.join("app", "voice_keywords"),
)
# Silero VAD（MIT 许可，629KB）：智能指令端点检测，可安全随包分发。
# 模型不入 git（.gitignore），构建机缺失时打包跳过、运行时退回能量 VAD。
add_data_if_present(datas, os.path.join("models", "silero_vad.onnx"), "models")

# Allow the UI to select an installed handwriting font on the user's machine.
for filename in ("encoder.int8.onnx", "decoder.onnx", "joiner.int8.onnx", "tokens.txt"):
    path = os.path.join(ROOT, "models", "x-asr", filename)
    if not os.path.isfile(path):
        raise RuntimeError("Missing X-ASR model. Run python scripts/fetch_xasr.py before building.")
    datas.append((path, "models/x-asr"))
datas += [(os.path.join(ROOT, name), ".") for name in ("LICENSE", "MODEL_PROVENANCE.md")]

add_data_if_present(datas, "ESPCN_x2.pb", ".")
add_data_if_present(datas, "Real-ESRGAN_x2plus.onnx", ".")

a = Analysis(
    [os.path.join(ROOT, "app", "main_ui.py")],
    pathex=[os.path.join(ROOT, "app")],
    binaries=binaries,
    datas=datas,
    hiddenimports=[
        "mediapipe.tasks.python.vision",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "IPython",
        "jupyter",
        "pandas",
        "pytest",
        "scipy",
        "torch",
        "torchvision",
        "ultralytics",
    ],
    noarchive=False,
)

# A machine with both opencv-python and opencv-contrib-python installed can
# leave multiple versioned FFmpeg DLLs in cv2/. Keep only the newest one.
opencv_ffmpeg = [
    entry for entry in a.binaries
    if os.path.basename(entry[0]).lower().startswith("opencv_videoio_ffmpeg")
]
if len(opencv_ffmpeg) > 1:
    newest_ffmpeg = max(opencv_ffmpeg, key=lambda entry: os.path.basename(entry[0]))
    a.binaries = [
        entry for entry in a.binaries
        if entry not in opencv_ffmpeg or entry == newest_ffmpeg
    ]

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AirControl",
    version=VERSION_FILE,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=CONSOLE_BUILD,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="AirControl",
)
