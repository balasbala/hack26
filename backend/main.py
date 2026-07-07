"""
AutoGuardian Grid - Main Server
FastAPI backend with WebSocket for real-time sensor data streaming.
"""

import asyncio
import json
import time
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse

from sensors.simulator import SensorSimulator
from sensors.camera import CameraSimulator
from ai_engine.fusion import SensorFusionEngine
from alerts.notifier import AlertManager

sensor_sim = SensorSimulator()
camera_sim = CameraSimulator()
fusion_engine = SensorFusionEngine()
alert_manager = AlertManager()
connected_clients = set()
simulation_running = False


@asynccontextmanager
async def lifespan(app):
    sensor_sim.set_scenario("normal", occupant_type=None)
    camera_sim.configure(occupant_type=None, scenario="normal")
    yield
    global simulation_running
    simulation_running = False


app = FastAPI(title="AutoGuardian Grid", version="1.0.0", lifespan=lifespan)

frontend_dir = Path(__file__).parent.parent / "frontend"
app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")


@app.get("/")
async def serve_dashboard():
    return FileResponse(str(frontend_dir / "index.html"))


@app.get("/api/status")
async def get_status():
    return {
        "system": "AutoGuardian Grid",
        "version": "1.0.0",
        "simulation_running": simulation_running,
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
    return {"status": "simulation stopped"}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.add(websocket)
    try:
        while True:
            if simulation_running:
                sensor_data = sensor_sim.read()
                camera_data = camera_sim.analyze_frame()
                risk = fusion_engine.assess(sensor_data.to_dict(), camera_data.to_dict())
                new_alerts = alert_manager.process_risk(risk.to_dict())
                payload = {
                    "type": "update",
                    "timestamp": time.time(),
                    "sensors": sensor_data.to_dict(),
                    "camera": camera_data.to_dict(),
                    "risk": risk.to_dict(),
                    "alerts": [a.to_dict() for a in new_alerts],
                    "alert_history": alert_manager.get_history(10),
                }
                await websocket.send_text(json.dumps(payload))
            await asyncio.sleep(2)
    except WebSocketDisconnect:
        connected_clients.discard(websocket)
    except Exception:
        connected_clients.discard(websocket)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
