"""Local media helpers: load images, sample timestamped frames from videos with OpenCV."""
from __future__ import annotations

from pathlib import Path

try:
    import cv2  # opencv-python-headless (free, Apache-2.0)
except Exception:  # pragma: no cover - optional dependency
    cv2 = None


def fmt_ts(ms: float) -> str:
    s = int(round(ms / 1000.0))
    return f"{s // 60:02d}:{s % 60:02d}"


def _resize_jpeg(img, max_side: int = 768) -> bytes:
    h, w = img.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return buf.tobytes() if ok else b""


def image_frames(path: Path) -> list[dict]:
    """A still image as one frame."""
    if cv2 is None:
        return [{"label": path.name, "mime": "image/jpeg", "data": path.read_bytes()}]
    img = cv2.imread(str(path))
    if img is None:
        return []
    return [{"label": path.name, "mime": "image/jpeg", "data": _resize_jpeg(img)}]


def video_info(path: Path) -> dict:
    if cv2 is None:
        return {}
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    dur = (n / fps * 1000.0) if fps else 0
    return {"duration_ms": int(dur), "fps": round(fps, 2), "width": int(w), "height": int(h)}


def video_frames(path: Path, max_frames: int = 10, extra_ms: list[int] | None = None) -> list[dict]:
    """Sample frames roughly once per second (capped), always including 0s and any requested timestamps."""
    if cv2 is None:
        return []
    info = video_info(path)
    dur = info.get("duration_ms", 0)
    if dur <= 0:
        return []
    step = max(1000, int(dur / max_frames))
    stamps = sorted(set(list(range(0, int(dur), step)) + [int(x) for x in (extra_ms or []) if 0 <= x < dur]))
    cap = cv2.VideoCapture(str(path))
    frames = []
    for ms in stamps[: max_frames + len(extra_ms or [])]:
        cap.set(cv2.CAP_PROP_POS_MSEC, ms + 200)  # a little after the boundary so the shot has settled
        ok, img = cap.read()
        if not ok:
            continue
        frames.append({"label": f"frame at {fmt_ts(ms)} ({ms} ms)", "mime": "image/jpeg", "data": _resize_jpeg(img, 640)})
    cap.release()
    return frames
