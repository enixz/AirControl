"""诊断 person_pose_hand 远距多手率上升（9%→36%）的来源与影响。

同一录像分别在 _HAND_CROP_CONTEXT=1.0（基线紧 crop）与 1.5（当前外扩）下
跑 person_pose_hand 引擎，逐帧记录每只手的腕点/面积/分数/handedness/
是否幽灵补帧，回答四个问题：

  Q1 多手帧里第二只手是什么：真·第二只手（垂下那只）还是幽灵补帧？
  Q2 第二只手的几何：位置/面积 vs 主手（判断"垂下的手"还是"同一只手的重影"）
  Q3 hands[0]（主光标）在 1↔2 手数切换前后是否跳到另一只手上（翻转）
  Q4 多手对主手稳定性的量化伤害：切换帧邻域 vs 稳定段的 jerk 对比

用法：
  python scripts/diagnose_multihand.py D:/AC-trae/raw_capture/pose_yaw180_far
  python scripts/diagnose_multihand.py --help
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "app"))

# hands[0] 腕点跳变超过此像素视为"疑似换手/大跳"（约等于远距手长的 1/3）
_FLIP_DIST = 60.0
# 1↔2 手数切换前后的观察窗口（帧）
_TRANSITION_WINDOW = 2


def run_once(video, cfg, context):
    """以指定 crop 外扩系数跑一遍；异常时也恢复全局配置并释放资源。"""
    import cv2
    import services.person_pose_hand_tracker as ppht
    from services.hand_tracker_factory import create_hand_tracker

    previous_context = ppht._HAND_CROP_CONTEXT
    tracker = cap = None
    try:
        ppht._HAND_CROP_CONTEXT = context
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise OSError(f"无法打开录像: {video}")
        tracker = create_hand_tracker(
            engine="person_pose_hand",
            max_num_hands=2,
            min_detection_confidence=cfg.get("hand_detection_confidence", 0.5),
            min_presence_confidence=cfg.get("hand_presence_confidence", 0.5),
            min_tracking_confidence=cfg.get("hand_tracking_confidence", 0.5),
            preferred_model_type=cfg.get("model_type"),
            dominant_hand=cfg.get("dominant_hand", "Right"),
            config=cfg,
        )
        if tracker._pose_session is None:
            raise FileNotFoundError(
                "缺少 yolov8-pose 模型，不能将 HaGRID 回退结果作为 person_pose A/B；"
                "请按 MODEL_PROVENANCE.md 准备 models/yolov8n-pose.onnx。"
            )
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            _, hands, gestures = tracker.find_hands(frame, draw=False)
            rec = []
            for lms, g in zip(hands, gestures, strict=False):
                wrist = lms[0]
                rec.append({
                    "x": float(wrist[1]),
                    "y": float(wrist[2]),
                    "area": float(g.get("bbox_area", 0.0)),
                    "score": float(g.get("score", 0.0)),
                    "handedness": g.get("handedness", "Unknown"),
                    "predicted": bool(g.get("predicted", False)),
                })
            frames.append(rec)
        if not frames:
            raise OSError(f"录像不含可解码帧: {video}")
        return frames
    finally:
        ppht._HAND_CROP_CONTEXT = previous_context
        try:
            if cap is not None:
                cap.release()
        finally:
            if tracker is not None:
                tracker.close()


def percentile(values, q):
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(len(s) * q))]


def analyze(label, frames):
    n_total = len(frames)
    n_real2 = n_ghost2 = n_one = n_zero = 0
    second_hand_deltas = []      # 第二只手相对主手：(dy, area_ratio)
    jerks = []                   # hands[0] 腕点逐帧位移
    transition_jerks = []        # 手数 1↔2 切换邻域内的 jerk
    flips = []                   # 1→2→1 回合中主手疑似换手事件
    n_seq = [len([h for h in rec if not h["predicted"]]) for rec in frames]
    prev_primary = None
    for i, rec in enumerate(frames):
        real = [h for h in rec if not h["predicted"]]
        ghost = [h for h in rec if h["predicted"]]
        if len(real) == 0:
            n_zero += 1
        elif len(real) == 1:
            n_one += 1
        else:
            n_real2 += 1
        if len(rec) >= 2 and ghost:
            n_ghost2 += 1
        if len(rec) >= 2 and len(real) >= 2:
            p, s = real[0], real[1]
            second_hand_deltas.append((s["y"] - p["y"], s["area"] / max(p["area"], 1e-6)))
        primary = rec[0] if rec else None
        if primary is not None and prev_primary is not None:
            d = ((primary["x"] - prev_primary["x"]) ** 2 +
                 (primary["y"] - prev_primary["y"]) ** 2) ** 0.5
            near_trans = any(
                abs(i - j) <= _TRANSITION_WINDOW
                for j in range(max(0, i - 1 - _TRANSITION_WINDOW),
                               min(n_total, i + 1 + _TRANSITION_WINDOW))
                if j >= 1 and n_seq[j] != n_seq[j - 1]
            )
            (transition_jerks if near_trans else jerks).append(d)
        prev_primary = primary

    # 1→2→1 回合：比较回合前后的主手位置（同一物理手应几乎没动）
    i = 1
    episodes = 0
    while i < n_total:
        if n_seq[i] == 2 and n_seq[i - 1] == 1:
            j = i
            while j < n_total and n_seq[j] >= 1 and not (n_seq[j] == 1 and j > i):
                j += 1
            if j < n_total and n_seq[j] == 1 and j - i <= 30:
                before = frames[i - 1][0] if frames[i - 1] else None
                after = frames[j][0] if frames[j] else None
                if before and after:
                    d = ((before["x"] - after["x"]) ** 2 +
                         (before["y"] - after["y"]) ** 2) ** 0.5
                    if d > _FLIP_DIST:
                        flips.append((i, j, round(d, 1)))
                    episodes += 1
            i = j
        else:
            i += 1

    dy = [d for d, _ in second_hand_deltas]
    ar = [a for _, a in second_hand_deltas]
    print(f"\n=== {label} ===")
    print(f"  总帧 {n_total} | 0手 {n_zero} | 1手 {n_one} | 2真手 {n_real2} "
          f"({n_real2 / max(n_total, 1):.1%}) | 含幽灵≥2手 {n_ghost2}")
    if dy:
        dy_mean = sum(dy) / len(dy)
        ar_mean = sum(ar) / len(ar)
        print(f"  第二只手 vs 主手: Δy均值 {dy_mean:+.0f}px "
              f"({'下方(垂手)' if dy_mean > 30 else '上方' if dy_mean < -30 else '同高'}), "
              f"面积比均值 {ar_mean:.2f}")
    print(f"  主手 jerk: 稳定段 mean {sum(jerks) / max(len(jerks), 1):.1f}px / "
          f"P95 {percentile(jerks, 0.95):.1f}px | "
          f"切换邻域 mean {sum(transition_jerks) / max(len(transition_jerks), 1):.1f}px / "
          f"P95 {percentile(transition_jerks, 0.95):.1f}px (n={len(transition_jerks)})")
    print(f"  1→2→1 回合 {episodes} 次, 其中主手疑似换手(>{_FLIP_DIST:.0f}px) {len(flips)} 次: {flips[:8]}")
    return {
        "label": label, "frames": n_total, "real2": n_real2, "ghost2": n_ghost2,
        "one": n_one, "zero": n_zero, "flips": len(flips), "episodes": episodes,
        "jerk_stable_p95": percentile(jerks, 0.95),
        "jerk_trans_p95": percentile(transition_jerks, 0.95),
        "second_dy_mean": sum(dy) / len(dy) if dy else None,
        "second_area_ratio_mean": sum(ar) / len(ar) if ar else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+", type=Path,
                        help="显式指定录像目录（包含 frames.mp4 或 frames.mkv）")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.json",
                        help="配置 JSON，默认使用仓库 config.json")
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "artifacts/person_pose_multihand/diagnosis.json",
                        help="结果 JSON 路径，默认写入 artifacts/person_pose_multihand/")
    args = parser.parse_args(argv)
    try:
        videos = []
        for recording in args.recordings:
            video = next((recording / name for name in ("frames.mp4", "frames.mkv")
                          if (recording / name).is_file()), None)
            if video is None:
                raise FileNotFoundError(f"录像目录缺少 frames.mp4/frames.mkv: {recording}")
            videos.append((recording.name, video))
        with args.config.open(encoding="utf-8") as stream:
            cfg = json.load(stream)
        all_results = []
        for name, video in videos:
            for context in (1.0, 1.5):
                print(f"\n>>> {name} @ _HAND_CROP_CONTEXT={context}", flush=True)
                frames = run_once(video, cfg, context)
                all_results.append(analyze(f"{name} context={context}", frames))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as stream:
            json.dump(all_results, stream, ensure_ascii=False, indent=2)
        print(f"\n结果已保存: {args.output}")
    except Exception as exc:
        parser.exit(1, f"诊断失败: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
