"""
AutoGuardian Grid - Main Server
FastAPI backend with WebSocket for real-time sensor + video data streaming.
Video processing runs in a thread pool to avoid blocking the event loop.

All four safety checks run simultaneously every frame off the AI model:
  Child & Pet (thermal/air/behaviour), Driver (drowsiness/unattended),
  Women (harassment/molestation). The most severe becomes the primary alert.
"""

import asyncio
import json
import time
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

from sensors.simulator import SensorSimulator
from sensors.camera import CameraSimulator
from sensors.video_processor import VideoProcessor
from ai_engine.fusion import SensorFusionEngine
from ai_engine.safety_analyzer import DriverSafetyAnalyzer, WomenSafetyAnalyzer
from alerts.notifier import AlertManager

sensor_sim = SensorSimulator()
camera_sim = CameraSimulator()
video_proc = VideoProcessor()
fusion_engine = SensorFusionEngine()
driver_analyzer = DriverSafetyAnalyzer()
women_analyzer = WomenSafetyAnalyzer()
alert_manager = AlertManager()
connected_clients = set()
simulation_running = False
video_mode = False

# Severity ordering used to pick the primary (most dangerous) module.
_LEVEL_RANK = {"safe": 0, "low": 1, "moderate": 2, "high": 3, "critical": 4}

# Thread pool for CPU-heavy video processing (avoids blocking async loop)
_executor = ThreadPoolExecutor(max_workers=2)

BASE_DIR = Path(__file__).parent.parent
UPLOAD_DIR = BASE_DIR / "uploads"
DEMO_DIR = BASE_DIR / "demo_video"
UPLOAD_DIR.mkdir(exist_ok=True)
DEMO_DIR.mkdir(exist_ok=True)


@asynccontextmanager
async def lifespan(app):
    sensor_sim.set_scenario("normal", occupant_type=None)
    camera_sim.configure(occupant_type=None, scenario="normal")
    yield
    global simulation_running
    simulation_running = False
    video_proc.stop()
    _executor.shutdown(wait=False)


app = FastAPI(title="AI Powered Vehicle Safety System", version="2.3.0", lifespan=lifespan)

frontend_dir = BASE_DIR / "frontend"
app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


@app.middleware("http")
async def no_cache_static(request, call_next):
    """Disable caching for the dashboard + static assets so edits show on reload."""
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


@app.get("/")
async def serve_dashboard():
    return FileResponse(str(frontend_dir / "index.html"))


@app.get("/api/status")
async def get_status():
    return {
        "system": "AI Powered Vehicle Safety System",
        "version": "2.3.0",
        "simulation_running": simulation_running,
        "video_mode": video_mode,
        "video_running": video_proc.is_running,
        "connected_clients": len(connected_clients),
        "scenario": sensor_sim.scenario.value,
    }


@app.post("/api/scenario")
async def set_scenario(config: dict):
    scenario = config.get("scenario", "normal")
    occupant_type = config.get("occupant_type", None)
    occupant_seat = config.get("occupant_seat", "rear_left")
    sensor_sim.set_scenario(scenario, occupant_type=occupant_type, occupant_seat=occupant_seat)
    camera_sim.configure(occupant_type=occupant_type, scenario=scenario)
    driver_analyzer.reset()
    women_analyzer.reset()
    alert_manager.clear()
    return {"status": "ok", "scenario": scenario, "occupant_type": occupant_type}


@app.get("/api/alerts")
async def get_alerts():
    return alert_manager.get_history()


@app.post("/api/simulation/start")
async def start_simulation():
    global simulation_running
    simulation_running = True
    return {"status": "simulation started"}


@app.post("/api/simulation/stop")
async def stop_simulation():
    global simulation_running
    simulation_running = False
    video_proc.stop()
    return {"status": "simulation stopped"}


@app.post("/api/reset")
async def reset_all():
    """Full reset - called on every page load so a refresh clears everything."""
    global simulation_running, video_mode
    simulation_running = False
    video_mode = False
    video_proc.stop()
    sensor_sim.set_scenario("normal", occupant_type=None)
    camera_sim.configure(occupant_type=None, scenario="normal")
    driver_analyzer.reset()
    women_analyzer.reset()
    alert_manager.clear()
    return {"status": "reset"}


# --- Video Processing Endpoints ---

@app.post("/api/video/upload")
async def upload_video(file: UploadFile = File(...), occupant_type: str = Form("unknown")):
    allowed_ext = {'.mp4', '.avi', '.mkv', '.mov', '.webm'}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_ext:
        return JSONResponse({"error": "Invalid file type: " + ext}, status_code=400)

    safe_name = "".join(c for c in file.filename if c.isalnum() or c in ('.', '-', '_')).strip()
    if not safe_name:
        safe_name = "video_" + str(int(time.time())) + ext
    save_path = UPLOAD_DIR / safe_name

    content = await file.read()
    if len(content) > 200 * 1024 * 1024:
        return JSONResponse({"error": "File too large (max 200MB)"}, status_code=400)
    with open(save_path, "wb") as f:
        f.write(content)

    return {"status": "uploaded", "filename": safe_name, "path": str(save_path),
            "size_mb": round(len(content) / 1024 / 1024, 2)}


@app.post("/api/video/start")
async def start_video(config: dict):
    global video_mode
    source = config.get("source", "file")
    occupant_type = config.get("occupant_type", "unknown")

    if source == "file":
        path = config.get("path", "")
        if not os.path.isabs(path):
            path = str(UPLOAD_DIR / path)
        ok, msg = video_proc.start_file(path, occupant_type)
    elif source == "webcam":
        ok, msg = video_proc.start_webcam(config.get("camera_id", 0), occupant_type)
    elif source == "folder":
        folder = config.get("path", str(DEMO_DIR))
        if not os.path.isabs(folder):
            folder = str(BASE_DIR / folder)
        ok, msg = video_proc.load_video_folder(folder, occupant_type)
    elif source == "demo":
        ok, msg = video_proc.load_video_folder(str(DEMO_DIR), occupant_type)
    else:
        return JSONResponse({"error": "Unknown source: " + source}, status_code=400)

    if ok:
        video_mode = True
        return {"status": "started", "message": msg}
    return JSONResponse({"status": "error", "message": msg}, status_code=400)


@app.post("/api/video/stop")
async def stop_video():
    global video_mode
    video_proc.stop()
    video_mode = False
    return {"status": "stopped"}


@app.get("/api/video/list")
async def list_videos():
    uploads = video_proc.list_video_files(str(UPLOAD_DIR))
    demos = video_proc.list_video_files(str(DEMO_DIR))
    return {"uploads": uploads, "demos": demos}


@app.get("/api/video/browse")
async def browse_dir(path: str = ""):
    """List sub-directories and video files inside a server directory so the
    user can choose a video from any folder on the machine running the app."""
    base = Path(path).expanduser() if path else DEMO_DIR
    try:
        base = base.resolve()
    except Exception:
        return JSONResponse({"error": "Invalid path"}, status_code=400)
    if not base.exists() or not base.is_dir():
        return JSONResponse({"error": "Not a directory: " + str(base)}, status_code=400)

    exts = {'.mp4', '.avi', '.mkv', '.mov', '.webm', '.flv', '.wmv'}
    dirs, files = [], []
    try:
        for entry in sorted(base.iterdir(), key=lambda e: e.name.lower()):
            if entry.name.startswith('.'):
                continue
            if entry.is_dir():
                dirs.append({"name": entry.name, "path": str(entry)})
            elif entry.suffix.lower() in exts:
                files.append({"name": entry.name, "path": str(entry),
                              "size_mb": round(entry.stat().st_size / 1024 / 1024, 2)})
    except PermissionError:
        return JSONResponse({"error": "Permission denied"}, status_code=403)

    return {"path": str(base), "parent": str(base.parent), "dirs": dirs, "files": files}


@app.post("/api/video/mode")
async def set_video_mode(config: dict):
    global video_mode
    mode = config.get("mode", "simulator")
    video_mode = (mode == "video")
    if not video_mode:
        video_proc.stop()
    return {"video_mode": video_mode}


def _process_video_sync():
    """Run video frame processing in thread pool (CPU-heavy)."""
    return video_proc.process_frame()


def _estimate_seat_from_camera(sensor_dict, camera_data):
    """When no seat pressure sensor is available (live camera / uploaded video),
    derive seat occupancy from the AI camera detection. Returns the seat source
    label and mutates sensor_dict seat_* values in place."""
    seat_keys = ["seat_front_left", "seat_front_right", "seat_rear_left", "seat_rear_right"]
    if not camera_data.get("occupant_detected"):
        for k in seat_keys:
            sensor_dict[k] = 0.0
        return "none"

    otype = camera_data.get("occupant_type", "unknown")
    conf = camera_data.get("confidence", 0.6) or 0.6
    motion = camera_data.get("motion_level", 0) or 0
    # Estimated "virtual pressure" so the seat tab lights up as occupied
    est = round(28 + conf * 30 + min(motion, 100) * 0.1, 1)

    seat = "seat_front_left" if otype == "driver" else "seat_rear_left"
    for k in seat_keys:
        sensor_dict[k] = 0.0
    sensor_dict[seat] = est
    return "camera_estimated"


def _pick_primary(candidates):
    """Return (assessment_dict, subject) with the highest severity/score."""
    def key(item):
        a = item[0]
        return (_LEVEL_RANK.get(a.get("risk_level", "safe"), 0),
                a.get("overall_risk_score", 0))
    return max(candidates, key=key)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.add(websocket)
    loop = asyncio.get_event_loop()
    try:
        while True:
            if simulation_running:
                sensor_data = sensor_sim.read()
                sensor_dict = sensor_data.to_dict()

                if video_mode and video_proc.is_running:
                    # AI video pipeline -- runs in thread pool, won't block loop
                    vid_analysis = await loop.run_in_executor(_executor, _process_video_sync)
                    camera_data = vid_analysis.to_dict()
                else:
                    cam_result = camera_sim.analyze_frame()
                    camera_data = cam_result.to_dict()

                # Seat occupancy: use the seat pressure sensor when present; if it
                # is unavailable (live camera / uploaded video), estimate seat
                # occupancy from the AI camera detection.
                seat_keys = ["seat_front_left", "seat_front_right",
                             "seat_rear_left", "seat_rear_right"]
                max_pressure = max(sensor_dict.get(k, 0) for k in seat_keys)
                if video_mode and video_proc.is_running:
                    seat_source = _estimate_seat_from_camera(sensor_dict, camera_data)
                elif max_pressure > 5:
                    seat_source = "pressure_sensor"
                else:
                    seat_source = "none"

                # All safety modules run every frame off the same AI/camera data
                risk = fusion_engine.assess(sensor_dict, camera_data)
                driver_res = driver_analyzer.assess(camera_data, sensor_dict)
                women_res = women_analyzer.assess(camera_data, sensor_dict)

                # The most severe module drives the primary alert/banner
                primary, subject = _pick_primary([
                    (risk.to_dict(), "Occupant"),
                    (driver_res.to_dict(), "Driver"),
                    (women_res.to_dict(), "Person"),
                ])
                new_alerts = alert_manager.process_risk(primary, subject=subject)

                payload = {
                    "type": "update",
                    "timestamp": time.time(),
                    "sensors": sensor_dict,
                    "camera": camera_data,
                    "risk": risk.to_dict(),
                    "driver_safety": driver_res.to_dict(),
                    "women_safety": women_res.to_dict(),
                    "primary_subject": subject,
                    "seat_source": seat_source,
                    "alerts": [a.to_dict() for a in new_alerts],
                    "alert_history": alert_manager.get_history(10),
                    "video_mode": video_mode,
                }
                await websocket.send_text(json.dumps(payload))

            await asyncio.sleep(0.5 if video_mode else 2)

    except WebSocketDisconnect:
        connected_clients.discard(websocket)
    except Exception:
        connected_clients.discard(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True,
                ws_ping_interval=30, ws_ping_timeout=30)
