"""
Real-time detection worker.

Pulls a YouTube live stream, runs YOLO + ByteTrack, counts each vehicle once as
its centroid crosses a horizontal line, and writes crossings to SQLite. Also
dumps the latest annotated frame + a small status file so the Streamlit dashboard
can display them without doing any video work itself.

Run standalone:
    python worker.py --url "https://www.youtube.com/watch?v=<live_id>"
The Streamlit app launches this same script as a subprocess.
"""

import argparse
import json
import os
import sys
import time

import cv2

import config
import db


def resolve_stream_url(youtube_url):
    """Use yt-dlp to turn a YouTube (live) URL into a direct stream URL."""
    import yt_dlp

    ydl_opts = {
        "quiet": True,
        "no_warnings": True,
        # Prefer a mid-res mp4/hls stream: good speed/quality balance for detection.
        "format": "best[height<=720]/best",
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(youtube_url, download=False)
    return info["url"]


def write_status(**kwargs):
    try:
        with open(config.STATUS_PATH, "w") as f:
            json.dump(kwargs, f)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True, help="YouTube live URL")
    ap.add_argument("--model", default=config.MODEL_PATH)
    ap.add_argument("--device", default=None, help="cuda:0 / cpu / mps (auto if unset)")
    args = ap.parse_args()

    from ultralytics import YOLO  # imported here so --help stays fast

    db.init_db()

    write_status(state="starting", url=args.url, model=os.path.basename(args.model))
    print(f"[worker] resolving stream: {args.url}")
    try:
        stream_url = resolve_stream_url(args.url)
    except Exception as e:
        write_status(state="error", error=f"could not resolve stream: {e}")
        sys.exit(f"[worker] failed to resolve YouTube stream: {e}")

    model = YOLO(args.model)
    model.model.names = config.CLASS_NAMES
    target_ids = set(config.CLASS_NAMES)

    cap = cv2.VideoCapture(stream_url, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        write_status(state="error", error="OpenCV could not open stream")
        sys.exit("[worker] OpenCV could not open the stream")

    # Per-track memory of which side of the line the centroid was last on.
    last_side = {}
    counted = set()  # (track_id) already counted, avoids double-count on jitter
    session_counts = {c: 0 for c in config.TARGET_CLASSES}

    conn = db.get_conn()
    frame_idx = 0
    t0 = time.time()
    print("[worker] running...")

    # model.track with stream=True yields one Results per frame and keeps IDs.
    for res in model.track(
        source=stream_url,
        stream=True,
        persist=True,
        tracker="bytetrack.yaml",
        conf=config.CONF_THRESHOLD,
        imgsz=config.IMG_SIZE,
        device=args.device,
        verbose=False,
    ):
        frame = res.orig_img
        h, w = frame.shape[:2]
        line_y = int(h * config.LINE_POSITION)

        if res.boxes is not None and res.boxes.id is not None:
            res.names = config.CLASS_NAMES
            ids = res.boxes.id.int().cpu().tolist()
            clss = res.boxes.cls.int().cpu().tolist()
            xyxy = res.boxes.xyxy.cpu().numpy()

            for tid, cid, box in zip(ids, clss, xyxy):
                if cid not in target_ids:
                    continue
                name = config.CLASS_NAMES[cid]
                cx = int((box[0] + box[2]) / 2)
                cy = int((box[1] + box[3]) / 2)
                side = "below" if cy > line_y else "above"
                prev = last_side.get(tid)
                last_side[tid] = side

                # Count on a genuine crossing, once per track.
                if prev and prev != side and tid not in counted:
                    direction = "down" if side == "below" else "up"
                    db.record_crossing(name, direction, tid, conn=conn)
                    counted.add(tid)
                    if name in session_counts:
                        session_counts[name] += 1

        # Annotate + save a frame for the dashboard (throttled to ~2 fps on disk).
        if frame_idx % 5 == 0:
            res.names = config.CLASS_NAMES
            annotated = res.plot()
            cv2.line(annotated, (0, line_y), (w, line_y), (0, 255, 255), 2)
            cv2.imwrite(config.FRAME_PATH, annotated)
            fps = frame_idx / max(time.time() - t0, 1e-6)
            write_status(
                state="running",
                fps=round(fps, 1),
                frames=frame_idx,
                session_counts=session_counts,
            )

        frame_idx += 1

    conn.close()
    write_status(state="stopped", frames=frame_idx)
    print("[worker] stream ended.")


if __name__ == "__main__":
    main()
