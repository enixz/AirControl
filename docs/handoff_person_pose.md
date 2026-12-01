# Handoff — person_pose_hand 侧位/远距手部识别引擎

> 2026-07-27 初始记录，2026-08-25 历史实验补记；2026-11-26 合并迁移。
> 下列检出率和延迟为当时录像与代码结果，不代表当前版本实机验收已通过。
> **2026-07-27 二次更新：135° 短板已修复 + 延迟降 ~2.5×。见「实测数字」。**
> **2026-08-25 三次更新：多手率上升已排查完毕，结论是"不是缺陷"。见「多手率排查（2026-08-25）」。**

## 一句话现状

新引擎 `person_pose_hand` 已完成并验证：**远距+侧位手部识别比 mediapipe 强很多，误检率最低**。引擎代码现已集成到本地主线；`detection_engine` 默认仍为 `mediapipe`，自动切换默认关闭。历史离线样本不替代实机体验验收。

## 在哪

- **历史分支**：`experiment/person-pose-hand-crop`；该实现已包含在主线历史中，不能通过切回 master 移除。
- **当前启用方式**：显式选 `detection_engine=person_pose_hand`；三态自动切换仍须显式开启，不因本文自动更改默认值。
- **核心文件**：
  - `app/services/person_pose_hand_tracker.py` — 引擎本体
  - `scripts/record_pose_matrix.py` — 录制助手（双击 `录制侧位视频.bat` / `录制远距视频.bat`）
  - `scripts/benchmark_pose_matrix.py` — 对比脚本（双击 `查看侧位对比.bat`）

## 引擎是什么（没训练新模型）

`框人(yolov8n-pose) → 拿手腕坐标 → 以手腕框手 → 小手超分 → MediaPipe HandLandmarker 出21点`
两个模型都是 2023 年的现成货，提升来自"先定位人再定位手"的策略，不是模型新。
- `models/yolov8n-pose.onnx` **不入 git**（Ultralytics AGPL），本地导出，见 MODEL_PROVENANCE.md

## 实测数字

**近距**：三引擎检出都 100%，无差距。但背对(180°)时 mediapipe/yolo 误检率 38%，person_pose **0%**。

**远距（检出率）**：
| 角度 | mediapipe | hagrid_yolo | person_pose |
|---|---|---|---|
| 0° | 60.6% | 98.0% | 100% |
| 90°侧 | 76.8% | 96.0% | **100%** |
| 135° | 35.4% | 100% | **100%**（原 91.9%，已修） |
| 180°背 | 68.7% | 93.9% | **100%** |

**结论**：mediapipe 远距崩；person_pose 全角度远距检出 100%（near 段 97–100%）。
**代价**：仍比 yolo 慢，但已大幅改善。P95 从 280–360ms 降到 **~100–130ms**（GPU DirectML）。

## 2026-07-27 二次改进（依据矩阵测试结果）

诊断（推翻了原"135° 是 pose 置信度掉"的猜测）：
- 135° 时 pose 层完全正常：人检出 100%、手腕关键点 conf 0.57–0.96、pose 仅 16ms。
- 真正根因：**小手提点前的 crop 太紧**。手腕框只包到腕/掌根，直接放大喂
  HandLandmarker 它看不到整只手 → 135°背侧位检出 48%。
- 延迟根因：Real-ESRGAN 每只远距小手都跑（框<96px 全触发），~55ms/手，占大头。

两处改动（都在 `person_pose_hand_tracker.py`）：
1. **crop 外扩上下文**：`_extract_landmarks_from_bboxes` 的小手路径，crop 前先以手腕
   框为中心外扩 `_HAND_CROP_CONTEXT=1.5` 倍再放大提点。135° 91.9%→100%。
2. **默认关掉 Real-ESRGAN**：新增 `person_pose_sr_engine`，默认 `"none"`（普通插值）。
   实测在外扩 crop 上 SR 与插值检出率完全一致（090/135/180/000 全平）但每帧省 ~54ms。
   要在极小手上试 SR：config 设 `person_pose_sr_engine="auto"`。

副作用（已知、待评估）：远距**多手率上升**（180_far 9%→36%）——外扩 crop 偶尔带进
第二只手/另一只腕。若双影/误锁影响体验需排查。

测试：504+180 全通过。A/B 结果存 `raw_capture/_improved_person_pose.json`（基线 `_baseline_person_pose.json`）。

## 多手率排查（2026-08-25）

用 `scripts/diagnose_multihand.py`在 000/180 远距录像上做受控 A/B：
同一代码、仅改 `_HAND_CROP_CONTEXT` 1.0（基线紧 crop）vs 1.5（当前外扩），
逐帧记录每只手的腕点/面积/handedness/是否幽灵补帧。数据在
`artifacts/person_pose_multihand/reference-20260825/_diagnose_multihand.json`，抽帧证据也保留在该目录（本地产物，不入 Git）。
当前可用 `scripts/dump_multihand_frames.py` 重跑，路径与模型要求见 [使用说明](person_pose_multihand.md)。

**Q1 第二只手是什么？——真·另一只手，不是误检/重影。**
- 000°远距：第二只手在主手下方 ~180–200px、面积为主手 0.4–0.6 —— 就是垂在
  胯部的那只手（抽帧可见，tag: REAL Right area=767 vs 主手 REAL Left area=1487）。
- 180°远距：另一只手举在腰部附近，与演示手同高、面积 0.69 —— 也是真手。
- 父类每个 wrist crop 只取 `hand_landmarks[0]`，不存在单框出双手的重复路径。

**Q2 多手率 9%→36% 怎么来的？——两部分：**
1. 真第二只手检出变稳定（180°远距 2%→18%）：紧 crop 时垂下的手常检不出，
   外扩 1.5 后稳定检出。**检出另一只手是正确行为**（app 本来就是
   "Auto Dominant Hand" 双手工作模式）。
2. 幽灵补帧放大（180°远距 6→38 帧含幽灵输出）：第二只手偶发丢失时，
   `hand_prediction_enabled` 会补 5 帧幽灵手，把"2 手输出"的帧数放大。
   幽灵手带 `predicted=True`/score 0，不参与手势判定，主要是统计口径问题。

**Q3 伤不伤主手稳定性？——不伤，反而更稳（关键反转）。**
切换邻域（1↔2 手数变化 ±2 帧内）的 hands[0] jerk 对比：

| 段 | context=1.0 | context=1.5 |
|---|---|---|
| 000_far 切换邻域 jerk P95 | **254.6px**（换手 3/5 回合，最大 301px） | **32.1px**（换手 1/4） |
| 180_far 切换邻域 jerk P95 | 35.9px | 35.9px |

紧 crop 下第二只手闪烁进出 → 主手选择抖动 → 光标大跳；外扩后第二只手
稳定在场 → `_priority_score` 稳定选举起的那只 → 反而更平滑。
**"multi_hand_rate" 这个指标在 person_pose_hand 语境下应重新解读为
"另一只手检出率"，不构成回退理由。**

**Q4 残余风险（小，记录备查）：**
- 1→2→1 回合中主手疑似换手仍偶发（180° 1 次 139px；000° 1 次 101px，
  后者在 21 帧跨度内，可能只是真人换手演示）。
- 若将来要进一步压换手：可考虑主手位置滞回（新手需持续显著更优才切换），
  但这属于 Phase 2.5–2.10 踩过坑的架构敏感区，**必须 A/B 实测才能动**。

**对当时决策的影响**：在这两段各 99 帧的历史样本中，多手率上升主要来自第二只真手及预测补帧，不能单凭该指标判定回退。
**当前验收状态**：三态闭环远距真实体验门槛仍未在本记录中完成；合并代码不代表该验收通过，当前追踪实现还包含后续改动，应另做回放与实机验证。

## 已完成

1. ✅ 引擎骨架 + 工厂 + config 白名单（默认关闭）
2. ✅ yolov8n-pose.onnx 导出 + manifest
3. ✅ 9+5 项测试，全套 504+180 通过
4. ✅ 远距 A/B（91.6% 追平 yolo，误检 58%→30%）
5. ✅ CAPTURE 态可切：`engine_auto_switch_capture_engine=person_pose_hand`（orchestrator 已接好）
6. ✅ A4000/DirectML 修复（卸了冲突的标准 onnxruntime，重装 directml 1.24.4）
7. ✅ 录制助手（鼠标控制：左键开始/停止，右键下一段，C 切换摄像头）
8. ✅ 近距+远距姿态矩阵 A/B（数字见上）

## 下一步（你定，尚未做）

- **决定是否设为 CAPTURE 态默认引擎**：历史样本中的多手率已排查（见上节；不代表当前完整验收通过），选项：
  a) 设为默认（改 `engine_auto_switch_capture_engine` 默认值并补 CHANGELOG）
  b) 只作可选项，不动默认
  前置条件：三态闭环远距真实体验测试通过（见下）。
- **真实体验测试**：实际用三态闭环远距演示一遍手感。这是启用新默认值前仍须完成的
  体验门槛；本记录未记载当前版本通过真机连续使用验收。建议测试点：
  1. 3–5m 距离开启远距，确认 MediaPipe→YOLO/pose 抓手切换无明显卡顿/黑屏
  2. 侧身/背身演示，确认抓手成功率和主手锁定
  3. 另一只手垂下/举起切换，确认光标不跳
  4. 连续 10 分钟观察延迟手感（P95 ~100–130ms 的体感）
- ~~多手率上升排查~~ → 已完成（2026-08-25），结论"不是缺陷"，见专节
- **速度进一步优化**（可选）：历史 P95 ~100–130ms 与 yolo(125ms) 接近，需同一环境复测。可减 pose 输入
  分辨率（_POSE_INPUT_SIZE 640→416）、或跳帧推理（adaptive_skip_enabled）

~~135° 偏低(91.9%)排查~~ → 已修复（见上「二次改进」），现 100%。
~~速度优化 P95 300ms~~ → 已降到 ~100–130ms。

## 环境注意

- 已把 `onnxruntime` 标准版卸了，只留 `onnxruntime-directml 1.24.4`（对齐 requirements.lock）。别再装标准版，会覆盖 DML。
- GPU 走 DirectML（A4000）。benchmark 报的延迟含 MediaPipe CPU 部分，实时使用更快。
