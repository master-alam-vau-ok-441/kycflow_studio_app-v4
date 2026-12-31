import io
import math
import os
import sys
import threading
import time
import webbrowser
from typing import Optional

import barcode
from barcode.writer import ImageWriter
import cv2
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.templating import Jinja2Templates
import numpy as np
from PIL import Image
import qrcode


def get_base_dir() -> str:
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return sys._MEIPASS
    return os.path.dirname(os.path.abspath(__file__))


def get_runtime_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.join(os.path.expanduser("~"), "KYC_Flow_Studio_Data")
    return os.path.dirname(os.path.abspath(__file__))


BASE_DIR = get_base_dir()
RUNTIME_DIR = get_runtime_dir()
TEMPLATES_DIR = os.path.join(BASE_DIR, "templates")
UPLOADS_DIR = os.path.join(RUNTIME_DIR, "uploads")
OUTPUTS_DIR = os.path.join(RUNTIME_DIR, "outputs")

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

app = FastAPI(title="KYC Flow Studio v7")
templates = Jinja2Templates(directory=TEMPLATES_DIR)

cam_state = {
    "active": False,
    "mode": "webcam",
    "image_frame": None,
    "video_path": None,
    "mirror": False,
    "zoom": 1.0,
    "pan_x": 0.0,
    "pan_y": 0.0,
    "fit_mode": "contain",
}

ai_state = {
    "active": False,
    "image_frame": None,
    "motion": "center",
    "filter_style": "smooth",
    "intensity": 1.0,
    "zoom": 1.15,
}

obs_state = {
    "connected": False,
    "host": "localhost",
    "port": 4455,
    "password": "",
    "obs_version": None,
    "streaming_virtual_cam": False,
}


def fit_frame(frame: np.ndarray, target_w: int = 640, target_h: int = 480, fit_mode: str = "contain") -> np.ndarray:
    if frame is None or frame.size == 0:
        return np.zeros((target_h, target_w, 3), dtype=np.uint8)
    h, w = frame.shape[:2]
    if fit_mode == "stretch":
        return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    scale = (
        min(target_w / max(w, 1), target_h / max(h, 1))
        if fit_mode == "contain"
        else max(target_w / max(w, 1), target_h / max(h, 1))
    )
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    canvas[:] = (12, 9, 22)

    if fit_mode == "cover":
        x0 = max(0, (new_w - target_w) // 2)
        y0 = max(0, (new_h - target_h) // 2)
        cropped = resized[y0 : y0 + target_h, x0 : x0 + target_w]
        if cropped.shape[0] == target_h and cropped.shape[1] == target_w:
            return cropped
        canvas[: cropped.shape[0], : cropped.shape[1]] = cropped
        return canvas

    x_off = (target_w - new_w) // 2
    y_off = (target_h - new_h) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized
    return canvas


def warp_zoom_pan(frame: np.ndarray, zoom: float, pan_x: float, pan_y: float) -> np.ndarray:
    h, w = frame.shape[:2]
    z = max(0.35, min(4.0, float(zoom)))
    cx = w * 0.5 + float(pan_x) * (w * 0.35)
    cy = h * 0.5 + float(pan_y) * (h * 0.35)
    half_w = (w * 0.5) / z
    half_h = (h * 0.5) / z
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32([
        [cx - half_w, cy - half_h],
        [cx + half_w, cy - half_h],
        [cx + half_w, cy + half_h],
        [cx - half_w, cy + half_h],
    ])
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return cv2.warpPerspective(frame, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)


def apply_ai_motion_and_filter(
    frame: np.ndarray, t: float, motion: str, intensity: float, style: str, zoom: float
) -> np.ndarray:
    h, w = frame.shape[:2]
    yaw = 0.0
    pitch = 0.0
    smile_zoom = 0.0
    smile_lift = 0.0

    if motion == "turn_right":
        yaw = 0.14 * intensity * math.sin(t * 1.6)
    elif motion == "turn_left":
        yaw = -0.14 * intensity * math.sin(t * 1.6)
    elif motion == "look_up":
        pitch = -0.12 * intensity * math.sin(t * 1.5)
    elif motion == "smile":
        p = 0.5 + 0.5 * math.sin(t * 2.0)
        smile_zoom = 0.06 * intensity * p
        smile_lift = -0.025 * intensity * p
    elif motion == "liveness_auto":
        cycle = (t * 0.35) % 5.0
        if cycle < 1.0:
            yaw = 0.14 * intensity * math.sin(cycle * math.pi)
        elif cycle < 2.0:
            yaw = -0.14 * intensity * math.sin((cycle - 1.0) * math.pi)
        elif cycle < 3.0:
            pitch = -0.12 * intensity * math.sin((cycle - 2.0) * math.pi)
        elif cycle < 4.0:
            s = math.sin((cycle - 3.0) * math.pi)
            smile_zoom = 0.06 * intensity * s
            smile_lift = -0.025 * intensity * s
        else:
            smile_zoom = 0.02 * math.sin(t * 2.0)

    eff_zoom = max(0.5, zoom + smile_zoom)
    cx = w * 0.5 + yaw * (w * 0.45)
    cy = h * 0.5 + pitch * (h * 0.45) + smile_lift * h
    half_w = (w * 0.5) / eff_zoom
    half_h = (h * 0.5) / eff_zoom
    persp_x = yaw * w * 0.22
    persp_y = pitch * h * 0.18

    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32([
        [cx - half_w - persp_x * 0.4, cy - half_h - persp_y * 0.4],
        [cx + half_w - persp_x * 0.4, cy - half_h - persp_y * 0.4],
        [cx + half_w + persp_x * 0.4, cy + half_h + persp_y * 0.4],
        [cx - half_w + persp_x * 0.4, cy + half_h + persp_y * 0.4],
    ])
    matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
    out = cv2.warpPerspective(frame, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)

    if style == "smooth":
        out = cv2.bilateralFilter(out, 7, 55, 55)
    elif style == "enhance":
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        out = cv2.cvtColor(cv2.merge((clahe.apply(l_chan), a_chan, b_chan)), cv2.COLOR_LAB2BGR)

    if smile_zoom > 0.01:
        out = cv2.convertScaleAbs(out, alpha=1.0 + smile_zoom * 0.8, beta=int(smile_zoom * 140))
    return out


def stream_virtual_cam():
    cap = None
    vid_cap = None
    current_vid = None

    try:
        while cam_state["active"]:
            mode = cam_state["mode"]
            if mode == "image" and cam_state["image_frame"] is not None:
                base = fit_frame(cam_state["image_frame"], 640, 480, cam_state["fit_mode"])
                frame = warp_zoom_pan(base, cam_state["zoom"], cam_state["pan_x"], cam_state["pan_y"])
                if cam_state["mirror"]:
                    frame = cv2.flip(frame, 1)
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
                if ok:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
                time.sleep(0.04)

            elif mode == "video" and cam_state["video_path"] and os.path.exists(cam_state["video_path"]):
                path = cam_state["video_path"]
                if vid_cap is None or current_vid != path:
                    if vid_cap is not None:
                        vid_cap.release()
                    vid_cap = cv2.VideoCapture(path)
                    current_vid = path
                ok, raw = vid_cap.read()
                if not ok:
                    vid_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, raw = vid_cap.read()
                if ok and raw is not None:
                    base = fit_frame(raw, 640, 480, cam_state["fit_mode"])
                    frame = warp_zoom_pan(base, cam_state["zoom"], cam_state["pan_x"], cam_state["pan_y"])
                else:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                if cam_state["mirror"]:
                    frame = cv2.flip(frame, 1)
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
                time.sleep(0.033)

            else:
                if cap is None or not cap.isOpened():
                    cap = cv2.VideoCapture(0)
                ok, raw = cap.read()
                if not ok or raw is None:
                    raw = np.zeros((480, 640, 3), dtype=np.uint8)
                    raw[:] = (20, 14, 34)
                    cv2.putText(
                        raw,
                        "Virtual Camera Ready (Drop Image/Video)",
                        (95, 240),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (16, 185, 129),
                        2,
                    )
                    time.sleep(0.08)
                base = fit_frame(raw, 640, 480, cam_state["fit_mode"])
                frame = warp_zoom_pan(base, cam_state["zoom"], cam_state["pan_x"], cam_state["pan_y"])
                if cam_state["mirror"]:
                    frame = cv2.flip(frame, 1)
                ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if ok:
                    yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
    finally:
        if cap is not None:
            cap.release()
        if vid_cap is not None:
            vid_cap.release()


def stream_ai_motion():
    t0 = time.time()
    while ai_state["active"]:
        t = time.time() - t0
        if ai_state["image_frame"] is not None:
            base = fit_frame(ai_state["image_frame"], 640, 480, "contain")
            frame = apply_ai_motion_and_filter(
                base,
                t,
                ai_state["motion"],
                ai_state["intensity"],
                ai_state["filter_style"],
                ai_state["zoom"],
            )
        else:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            frame[:] = (24, 15, 42)
            cv2.putText(
                frame,
                "Drop a Portrait Photo for AI Motion",
                (110, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (167, 139, 250),
                2,
            )
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
        time.sleep(0.04)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health():
    return {"status": "ok", "templates_dir": TEMPLATES_DIR, "runtime_dir": RUNTIME_DIR}


@app.post("/api/cam/set-media")
async def cam_set_media(file: UploadFile = File(...)):
    try:
        content = await file.read()
        name = (file.filename or "").lower()
        ctype = (file.content_type or "").lower()
        is_video = ctype.startswith("video/") or name.endswith((".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"))

        if is_video:
            ext = os.path.splitext(name)[1] or ".mp4"
            path = os.path.join(UPLOADS_DIR, f"cam_video{ext}")
            with open(path, "wb") as f:
                f.write(content)
            probe = cv2.VideoCapture(path)
            ok, _ = probe.read()
            probe.release()
            if not ok:
                return JSONResponse({"status": "error", "message": "Unsupported or corrupted video codec."}, status_code=400)
            cam_state["video_path"] = path
            cam_state["mode"] = "video"
            cam_state["active"] = True
            return {"status": "ok", "mode": "video"}

        img = Image.open(io.BytesIO(content)).convert("RGB")
        bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        cam_state["image_frame"] = bgr
        cam_state["mode"] = "image"
        cam_state["active"] = True
        return {"status": "ok", "mode": "image"}
    except Exception as exc:
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=400)


@app.post("/api/cam/controls")
async def cam_controls(
    active: bool = Form(True),
    mode: Optional[str] = Form(None),
    zoom: Optional[float] = Form(None),
    pan_x: Optional[float] = Form(None),
    pan_y: Optional[float] = Form(None),
    fit_mode: Optional[str] = Form(None),
    mirror: Optional[bool] = Form(None),
):
    cam_state["active"] = active
    if mode in ("webcam", "image", "video"):
        cam_state["mode"] = mode
    if zoom is not None:
        cam_state["zoom"] = max(0.35, min(4.0, zoom))
    if pan_x is not None:
        cam_state["pan_x"] = max(-1.0, min(1.0, pan_x))
    if pan_y is not None:
        cam_state["pan_y"] = max(-1.0, min(1.0, pan_y))
    if fit_mode in ("contain", "cover", "stretch"):
        cam_state["fit_mode"] = fit_mode
    if mirror is not None:
        cam_state["mirror"] = mirror
    return {"status": "ok", "mode": cam_state["mode"], "active": cam_state["active"]}


@app.get("/api/cam/stream")
async def cam_stream():
    cam_state["active"] = True
    return StreamingResponse(stream_virtual_cam(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/ai/set-photo")
async def ai_set_photo(file: UploadFile = File(...)):
    try:
        content = await file.read()
        img = Image.open(io.BytesIO(content)).convert("RGB")
        ai_state["image_frame"] = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        ai_state["active"] = True
        return {"status": "ok"}
    except Exception as exc:
        return JSONResponse({"status": "error", "message": str(exc)}, status_code=400)


@app.post("/api/ai/controls")
async def ai_controls(
    active: bool = Form(True),
    motion: Optional[str] = Form(None),
    filter_style: Optional[str] = Form(None),
    intensity: Optional[float] = Form(None),
    zoom: Optional[float] = Form(None),
):
    ai_state["active"] = active
    if motion:
        ai_state["motion"] = motion
    if filter_style:
        ai_state["filter_style"] = filter_style
    if intensity is not None:
        ai_state["intensity"] = max(0.2, min(2.2, intensity))
    if zoom is not None:
        ai_state["zoom"] = max(0.6, min(3.0, zoom))
    return {"status": "ok"}


@app.get("/api/ai/stream")
async def ai_stream():
    ai_state["active"] = True
    return StreamingResponse(stream_ai_motion(), media_type="multipart/x-mixed-replace; boundary=frame")


def _get_obs_client():
    import obsws_python as obs

    return obs.ReqClient(
        host=obs_state["host"],
        port=int(obs_state["port"]),
        password=obs_state["password"] or None,
        timeout=3,
    )


@app.post("/api/obs/connect")
async def obs_connect(host: str = Form("localhost"), port: int = Form(4455), password: str = Form("")):
    obs_state["host"] = host.strip() or "localhost"
    obs_state["port"] = int(port)
    obs_state["password"] = password
    try:
        client = _get_obs_client()
        ver = client.get_version()
        obs_state["connected"] = True
        obs_state["obs_version"] = getattr(ver, "obs_version", "connected")
        return {"status": "connected", "obs_version": obs_state["obs_version"]}
    except Exception as exc:
        obs_state["connected"] = False
        return {"status": "error", "message": f"OBS WebSocket not reachable: {exc}"}


@app.post("/api/obs/virtualcam-toggle")
async def obs_virtualcam_toggle(enable: bool = Form(...)):
    try:
        client = _get_obs_client()
        if enable:
            client.start_virtual_cam()
        else:
            client.stop_virtual_cam()
        obs_state["streaming_virtual_cam"] = enable
        return {"status": "ok", "virtual_cam": enable}
    except Exception as exc:
        return {"status": "error", "message": f"OBS VirtualCam error: {exc}"}


@app.post("/api/doc/qr")
async def doc_qr(data: str = Form(...)):
    clean = data.strip()
    if not clean:
        return JSONResponse({"status": "error", "message": "Empty text"}, status_code=400)
    qr = qrcode.QRCode(version=1, box_size=10, border=3)
    qr.add_data(clean)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    out = os.path.join(OUTPUTS_DIR, "doc_qr.png")
    img.save(out)
    return FileResponse(out, media_type="image/png", filename="doc_qr.png")


@app.post("/api/doc/barcode")
async def doc_barcode(data: str = Form(...)):
    clean = data.strip()
    if not clean:
        return JSONResponse({"status": "error", "message": "Empty text"}, status_code=400)
    out_base = os.path.join(OUTPUTS_DIR, "doc_barcode")
    c128 = barcode.get("code128", clean, writer=ImageWriter())
    saved = c128.save(out_base)
    return FileResponse(saved, media_type="image/png", filename="doc_barcode.png")


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8000"))
    threading.Timer(1.2, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()
    uvicorn.run(app, host="127.0.0.1", port=port)
