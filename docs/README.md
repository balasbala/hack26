# AI Powered Vehicle Safety System - Setup and Usage Guide

## Prerequisites

Ensure you have a virtual environment set up in the project folder.

---

## Getting Started

### 1. Activate the Virtual Environment

Navigate to the project folder and activate the virtual environment:

```bash
cd /home/bala/hac26
source venv/bin/activate
```

### 2. Start the Server

Navigate to the backend directory and run the main application:

```bash
cd backend
python main.py
```

You should see the following message:

```
Uvicorn running on http://0.0.0.0:8001
```

### 3. Access the Dashboard

Open your web browser and navigate to the dashboard on any device connected to the same network:

```
http://<your-pi-ip>:8001
```

To find your device's IP address, run:

```bash
hostname -I
```

---

## Using the Dashboard

### Simulator Mode (No Video Required)

Simulator mode allows you to test scenarios without video input:

1. Select a scenario (for example, "Warming - Gradual Danger")
2. Select the occupant type ("Child" or "Pet")
3. Click **Apply Scenario**
4. Click **Start** — sensor data will stream live every 2 seconds

### Video Analysis Mode (AI Detection)

Video analysis mode uses real AI detection for more accurate results:

1. Under **Video Input Source**, choose one of the following:
   - **Demo Videos Folder** — uses 3 sample videos from the `demo_video` folder
   - **Uploaded Video** — upload your own `.mp4` file through the dashboard
   - **Webcam / USB Camera** — use a connected camera device

2. Set the **Occupant Type** (Child, Pet, or Unknown)
3. Click **Start Video**
4. Click **Start** (the main simulation button) — video frames will stream with:
   - AI face analysis
   - Motion detection
   - Thermal view
   - Distress indicators

---

### Safety Monitoring (Always On)

All four safety checks run **simultaneously** every frame using the AI model -
no mode selection is needed:

1. **Child & Pet** - child/pet left in the vehicle (heat, air quality, distress).
2. **Driver Safety** - driver **drowsiness / sleeping** and **unattended driver**.
3. **Women Safety** - personal-safety threats (struggle / harassment / molestation).

The dashboard shows dedicated cards for **Child & Pet Risk**, **Driver Safety**
and **Women Safety** at all times. The most severe module drives the top risk
banner and the alert log. Everything works in both **Simulator** and
**Video Analysis** modes; in Video Analysis mode all checks are driven by the
on-device AI face/behaviour analysis.


## Stopping the Application

To stop the application, either:

- Click the **Stop** button on the dashboard, or
- Press `Ctrl+C` in the terminal

---

## Adding Custom Test Videos

You can add your own test videos in two ways:

1. **Manual**: Place `.mp4`, `.avi`, or `.mov` files directly in the `/home/bala/hac26/demo_video/` folder
2. **Via Dashboard**: Upload videos through the dashboard UI

---

## Quick Start (One-Liner)

To launch the entire application with a single command:

```bash
cd /home/bala/hac26 && source venv/bin/activate && cd backend && python main.py
```

---

## Troubleshooting

If the server fails to start, ensure:

- The virtual environment is properly activated
- All dependencies are installed (`pip install -r requirements.txt`)
- Port 8001 is available and not in use
