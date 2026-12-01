"""抽取至少两只真实手的帧，绘制关键点并输出本地诊断图。"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "app"))


def dump_frames(video, cfg, output_dir, want):
    import cv2
    from services.hand_tracker_factory import create_hand_tracker

    tracker = cap = None
    saved = 0
    try:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise OSError(f"无法打开录像: {video}")
        tracker = create_hand_tracker(
            engine="person_pose_hand", max_num_hands=2,
            min_detection_confidence=cfg.get("hand_detection_confidence", 0.5),
            min_presence_confidence=cfg.get("hand_presence_confidence", 0.5),
            min_tracking_confidence=cfg.get("hand_tracking_confidence", 0.5),
            preferred_model_type=cfg.get("model_type"),
            dominant_hand=cfg.get("dominant_hand", "Right"),
            config=cfg,
        )
        if tracker._pose_session is None:
            raise FileNotFoundError(
                "缺少 yolov8-pose 模型，请按 MODEL_PROVENANCE.md 准备 "
                "models/yolov8n-pose.onnx；此工具不会静默使用 HaGRID 回退结果。"
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        i = 0
        while saved < want:
            ok, frame = cap.read()
            if not ok:
                break
            _, hands, gestures = tracker.find_hands(frame, draw=False)
            real = [g for g in gestures if not g.get("predicted")]
            if len(hands) >= 2 and len(real) >= 2:
                for hi, (lms, g) in enumerate(zip(hands, gestures, strict=False)):
                    color = (0, 0, 255) if hi == 0 else (255, 0, 0)
                    for lm in lms:
                        cv2.circle(frame, (int(lm[1]), int(lm[2])), 4, color, -1)
                    wrist = lms[0]
                    tag = (f"{'GHOST' if g.get('predicted') else 'REAL'} "
                           f"{g.get('handedness', '?')} area={g.get('bbox_area', 0):.0f} "
                           f"score={g.get('score', 0):.2f}")
                    cv2.putText(frame, tag, (int(wrist[1]) + 8, int(wrist[2]) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                output = output_dir / f"{video.parent.name}_{i:04d}.jpg"
                if not cv2.imwrite(str(output), frame):
                    raise OSError(f"无法写入图像: {output}")
                print(f"saved {output} (frame {i}, {len(hands)} hands)")
                saved += 1
            i += 1
        if i == 0:
            raise OSError(f"录像不含可解码帧: {video}")
        print(f"已保存 {saved}/{want} 张双真实手图像（共处理 {i} 帧）。")
        return saved
    finally:
        try:
            if cap is not None:
                cap.release()
        finally:
            if tracker is not None:
                tracker.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path,
                        help="录像目录（包含 frames.mp4 或 frames.mkv）")
    parser.add_argument("--count", type=int, default=3, help="最多抽取帧数，默认 3")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config.json",
                        help="配置 JSON，默认使用仓库 config.json")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT_ROOT / "artifacts/person_pose_multihand/frames",
                        help="输出目录，默认写入 artifacts/person_pose_multihand/frames/")
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error("--count 必须大于 0")
    try:
        video = next((args.recording / name for name in ("frames.mp4", "frames.mkv")
                      if (args.recording / name).is_file()), None)
        if video is None:
            raise FileNotFoundError(f"录像目录缺少 frames.mp4/frames.mkv: {args.recording}")
        with args.config.open(encoding="utf-8") as stream:
            cfg = json.load(stream)
        dump_frames(video, cfg, args.output_dir, args.count)
    except Exception as exc:
        parser.exit(1, f"抽帧失败: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    sys.exit(main())
