"""
AutoGuardian Grid - Main Server
FastAPI backend with WebSocket for real-time sensor + video data streaming.
"""

import asyncio
import json
import time
import os
import shutil
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

from sensors.simulator import SensorSimulator
from sensors.camera import CameraSimulator
from sensors.video_processor import VideoProcessor
from ai_engine.fusion import SensorFusionEngine
from alerts.notifier import AlertManager

sensor_sim = SensorSimulator()
camera_sim = CameraSimulator()
video_proc = VideoProcessor()
fusion_engine = SensorFusionEngine()
alert_manager = AlertManager()
connected_clients = set()
simulation_running = False
video_mode = False  # True = use real video processing, False = use simulator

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


app = FastAPI(title="AutoGuardian Grid", version="1.0.0", lifespan=lifespan)

frontend_dir = BASE_DIR / "frontend"
app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


@app.get("/")
async def serve_dashboard():
    return FileResponse(str(frontend_dir / "index.html"))


@app.get("/api/status")
async def get_status():
    return {
        "system": "AutoGuardian Grid",
        "version": "2.0.0",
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


# --- Video Processing Endpoints ---

@app.post("/api/video/upload")
async def upload_video(file: UploadFile = File(...), occupant_type: str = Form("unknown")):
    """Upload a video file for processing."""
    allowed_ext = {'.mp4', '.avi', '.mkv', '.mov', '.webm'}
    ext = Path(file.filename).suffix.lower()
    if ext not in allowed_ext:
        return JSONResponse({"error": f"Invalid file type: {ext}"}, status_code=400)

    # Sanitize filename
    safe_name = "".join(c for c in file.filename if c.isalnum() or c in ('.','-','_')).strip()
    if not safe_name:
        safe_name = f"video_{int(time.time())}{ext}"
    save_path = UPLOAD_DIR / safe_name

    with open(save_path, "wb") as f:
        content = await file.read()
        if len(content) > 200 * 1024 * 1024:  # 200MB limit
            return JSONResponse({"error": "File too large (max 200MB)"}, status_code=400)
        f.write(content)

    return {"status": "uploaded", "filename": safe_name, "path": str(save_path), "size_mb": round(len(content) / 1024 / 1024, 2)}


@app.post("/api/video/start")
async def start_video(config: dict):
    """Start video processing. Body: {source, path, camera_id, occupant_type}"""
    global video_mode
    source = config.get("source", "file")  # file, webcam, folder, demo
    occupant_type = config.get("occupant_type", "unknown")

    if source == "file":
        path = config.get("path", "")
        # Allow relative path from uploads
        if not os.path.isabs(path):
            path = str(UPLOAD_DIR / path)
        ok, msg = video_proc.start_file(path, occupant_type)
    elif source == "webcam":
        cam_id = config.get("camera_id", 0)
        ok, msg = video_proc.start_webcam(cam_id, occupant_type)
    elif source == "folder":
        folder = config.get("path", str(DEMO_DIR))
        if not os.path.isabs(folder):
            folder = str(BASE_DIR / folder)
        ok, msg = video_proc.load_video_folder(folder, occupant_type)
    elif source == "demo":
        ok, msg = video_proc.load_video_folder(str(DEMO_DIR), occupant_type)
    else:
        return JSONResponse({"error": f"Unknown source: {source}"}, status_code=400)

    if ok:
        video_mode = True
        return {"status": "started", "message": msg}
    else:
        return JSONResponse({"status": "error", "message": msg}, status_code=400)


@app.post("/api/video/stop")
async def stop_video():
    global video_mode
    video_proc.stop()
    video_mode = False
    return {"status": "stopped"}


@app.get("/api/video/list")
async def list_videos():
    """List available video files in uploads and demo folders."""
    uploads = video_proc.list_video_files(str(UPLOAD_DIR))
    demos = video_proc.list_video_files(str(DEMO_DIR))
    return {"uploads": uploads, "demos": demos}


@app.post("/api/video/mode")
async def set_video_mode(config: dict):
    """Toggle between simulator and video mode. Body: {mode: 'simulator' | 'video'}"""
    global video_mode
    mode = config.get("mode", "simulator")
    video_mode = (mode == "video")
    if not video_mode:
        video_proc.stop()
    return {"video_mode": video_mode}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.add(websocket)
    try:
        while True:
            if simulation_running:
                sensor_data = sensor_sim.read()

                if video_mode and video_proc.is_running:
                    # Process video frame and use real analysis
                    vid_analysis = video_proc.process_frame()
                    camera_data = vid_analysis.to_dict()
                else:
                    # Use simulated camera data
                    cam_result = camera_sim.analyze_frame()
                    camera_data = cam_result.to_dict()

                risk = fusion_engine.assess(sensor_data.to_dict(), camera_data)
                new_alerts = alert_manager.process_risk(risk.to_dict())

                payload = {
                    "type": "update",
                    "timestamp": time.time(),
                    "sensors": sensor_data.to_dict(),
                    "camera": camera_data,
                    "risk": risk.to_dict(),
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
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
