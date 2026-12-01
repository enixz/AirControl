# person_pose 多手诊断工具

2026-11-26 从旧 `D:\AC-trae` 工作区保留两个离线工具。工具不会改变应用默认引擎，也不会启动摄像头或写入运行配置。

## 用法

在仓库根目录使用 Python 3.10+ 和开发依赖：

```powershell
.venv\Scripts\python.exe scripts/diagnose_multihand.py --help
.venv\Scripts\python.exe scripts/diagnose_multihand.py D:/AC-trae/raw_capture/pose_yaw180_far D:/AC-trae/raw_capture/pose_yaw000_far
.venv\Scripts\python.exe scripts/dump_multihand_frames.py D:/AC-trae/raw_capture/pose_yaw180_far --count 3
```

录像目录必须显式提供，且包含 `frames.mp4` 或 `frames.mkv`。默认读取仓库 `config.json`，可用 `--config` 指定其它配置。需准备 `models/yolov8n-pose.onnx`（或引擎支持的 pose 候选）、HaGRID YOLO 与 HandLandmarker 模型，见 [模型说明](../MODEL_PROVENANCE.md)。缺少 pose 模型时工具报错，避免把回退引擎误当作 pose 结果。`--help` 不加载推理依赖或模型。

诊断结果默认写到 `artifacts/person_pose_multihand/diagnosis.json`；抽帧默认写到 `artifacts/person_pose_multihand/frames/`，可分别用 `--output` / `--output-dir` 修改。输出属于忽略的本地实验产物。诊断依次设置 crop context 1.0 与 1.5；结束或异常后恢复模块全局值并释放资源。

## 历史结果与限制

原有 12 张 JPG 和统计 JSON 保存在本地 `artifacts/person_pose_multihand/reference-20260825/`，原 `D:\AC-trae` 保持不动。历史数据仅来自两段各 99 帧录像：外扩 crop 后第二只真实手更稳定，预测补帧也放大了多手帧数量；000° 样本切换邻域主手位移 P95 从 254.6 px 降到 32.1 px，180° 样本约维持 35.9 px。

这些结果不构成当前版本的完整验收；主手身份连续性、GPU 串行门等实现此后有变更。三态闭环远距真实体验测试仍需单独记录，默认引擎与实验开关不因此改变。完整历史记录见 [handoff](handoff_person_pose.md)。
