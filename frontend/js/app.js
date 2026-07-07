/* AutoGuardian Grid - Dashboard Controller v2.0 with Video Processing */

let ws = null;
let simStartTime = null;
let simTimerInterval = null;
let isVideoMode = false;

const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 52;

// --- WebSocket ---
function connectWebSocket() {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(protocol + '//' + location.host + '/ws');

    ws.onopen = () => {
        document.getElementById('connStatus').innerHTML = '<span class="dot connected"></span><span>Connected</span>';
    };

    ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.type === 'update') {
            updateDashboard(data);
            if (data.video_mode) {
                updateVideoFeed(data.camera);
            }
        }
    };

    ws.onclose = () => {
        document.getElementById('connStatus').innerHTML = '<span class="dot disconnected"></span><span>Disconnected</span>';
        setTimeout(connectWebSocket, 3000);
    };

    ws.onerror = () => ws.close();
}

// --- API calls ---
async function applyScenario() {
    const scenario = document.getElementById('scenarioSelect').value;
    const occupant = document.getElementById('occupantSelect').value;
    const seat = document.getElementById('seatSelect').value;
    await fetch('/api/scenario', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ scenario, occupant_type: occupant || null, occupant_seat: seat })
    });
}

async function startAll() {
    // 1. Apply scenario
    await applyScenario();

    // 2. Start video if not simulator
    const source = document.getElementById('videoSourceSelect').value;
    if (source !== 'simulator') {
        await startVideoProcessing();
    }

    // 3. Start simulation
    await fetch('/api/simulation/start', { method: 'POST' });
    document.getElementById('btnStart').disabled = true;
    document.getElementById('btnStop').disabled = false;
    simStartTime = Date.now();
    simTimerInterval = setInterval(updateSimTime, 1000);
}

async function stopAll() {
    // Stop video
    await fetch('/api/video/stop', { method: 'POST' });
    isVideoMode = false;
    updateModeIndicator();

    // Stop simulation
    await fetch('/api/simulation/stop', { method: 'POST' });
    document.getElementById('btnStart').disabled = false;
    document.getElementById('btnStop').disabled = true;
    document.getElementById('videoStatus').textContent = 'Idle';
    clearInterval(simTimerInterval);

    // Reset video frames
    document.getElementById('annotatedImg').classList.remove('active');
    document.getElementById('thermalImg').classList.remove('active');
    const noVid = document.getElementById('noVideoOverlay');
    const noTherm = document.getElementById('noThermalOverlay');
    if (noVid) noVid.style.display = '';
    if (noTherm) noTherm.style.display = '';
}

async function startSimulation() { await startAll(); }
async function stopSimulation() { await stopAll(); }

function updateSimTime() {
    if (!simStartTime) return;
    const elapsed = Math.floor((Date.now() - simStartTime) / 1000);
    const min = String(Math.floor(elapsed / 60)).padStart(2, '0');
    const sec = String(elapsed % 60).padStart(2, '0');
    document.getElementById('simTime').textContent = min + ':' + sec;
}

// --- Video Processing ---
document.getElementById('videoFileInput').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const statusEl = document.getElementById('uploadStatus');
    statusEl.textContent = 'Uploading...';

    const formData = new FormData();
    formData.append('file', file);
    formData.append('occupant_type', document.getElementById('occupantSelect').value || 'unknown');

    try {
        const resp = await fetch('/api/video/upload', { method: 'POST', body: formData });
        const data = await resp.json();
        if (resp.ok) {
            statusEl.textContent = 'Uploaded: ' + data.filename + ' (' + data.size_mb + ' MB)';
            refreshVideoList();
        } else {
            statusEl.textContent = 'Error: ' + (data.error || data.message);
        }
    } catch (err) {
        statusEl.textContent = 'Upload failed: ' + err.message;
    }
});

async function refreshVideoList() {
    try {
        const resp = await fetch('/api/video/list');
        const data = await resp.json();
        const select = document.getElementById('uploadedVideoSelect');
        select.innerHTML = '<option value="">-- Select video --</option>';

        (data.uploads || []).forEach(v => {
            const opt = document.createElement('option');
            opt.value = v.path;
            opt.textContent = '[Upload] ' + v.name + ' (' + v.size_mb + ' MB)';
            select.appendChild(opt);
        });
        (data.demos || []).forEach(v => {
            const opt = document.createElement('option');
            opt.value = v.path;
            opt.textContent = '[Demo] ' + v.name + ' (' + v.size_mb + ' MB)';
            select.appendChild(opt);
        });
    } catch (err) {
        console.error('Failed to list videos:', err);
    }
}

document.getElementById('videoSourceSelect').addEventListener('change', (e) => {
    const val = e.target.value;
    const uploadGroup = document.getElementById('uploadGroup');
    const selectGroup = document.getElementById('videoSelectGroup');
    if (uploadGroup) uploadGroup.style.display = (val === 'upload') ? '' : 'none';
    if (selectGroup) selectGroup.style.display = (val === 'upload') ? '' : 'none';
});

async function startVideoProcessing() {
    const source = document.getElementById('videoSourceSelect').value;
    const occupant = document.getElementById('occupantSelect').value || 'unknown';
    const statusEl = document.getElementById('videoStatus');

    if (source === 'simulator') {
        await fetch('/api/video/mode', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ mode: 'simulator' })
        });
        isVideoMode = false;
        updateModeIndicator();
        statusEl.textContent = 'Simulator';
        return;
    }

    let config = { occupant_type: occupant };

    if (source === 'upload') {
        const selectedPath = document.getElementById('uploadedVideoSelect').value;
        if (!selectedPath) {
            statusEl.textContent = 'Select a video first';
            return;
        }
        config.source = 'file';
        config.path = selectedPath;
    } else if (source === 'demo') {
        config.source = 'demo';
    } else if (source === 'webcam') {
        config.source = 'webcam';
        config.camera_id = 0;
    }

    statusEl.textContent = 'Starting...';

    try {
        const resp = await fetch('/api/video/start', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(config)
        });
        const data = await resp.json();
        if (resp.ok) {
            isVideoMode = true;
            updateModeIndicator();
            statusEl.textContent = data.message;
        } else {
            statusEl.textContent = 'Error: ' + (data.message || data.error);
        }
    } catch (err) {
        statusEl.textContent = 'Error: ' + err.message;
    }
}

async function stopVideoProcessing() {
    await fetch('/api/video/stop', { method: 'POST' });
    isVideoMode = false;
    updateModeIndicator();
    document.getElementById('videoStatus').textContent = 'Idle';

    document.getElementById('annotatedImg').classList.remove('active');
    document.getElementById('thermalImg').classList.remove('active');
    var noVid = document.getElementById('noVideoOverlay');
    var noTherm = document.getElementById('noThermalOverlay');
    if (noVid) noVid.style.display = '';
    if (noTherm) noTherm.style.display = '';
}

function updateModeIndicator() {
    const el = document.getElementById('modeIndicator');
    if (isVideoMode) {
        el.innerHTML = '<span class="mode-badge video">VIDEO ANALYSIS</span>';
    } else {
        el.innerHTML = '<span class="mode-badge sim">SIMULATOR</span>';
    }
}

// --- Video Feed Update ---
function updateVideoFeed(camera) {
    // Annotated frame
    const annotImg = document.getElementById('annotatedImg');
    const noVidOverlay = document.getElementById('noVideoOverlay');
    const videoFrame = document.getElementById('videoFrame');

    if (camera.annotated_frame_b64) {
        annotImg.src = 'data:image/jpeg;base64,' + camera.annotated_frame_b64;
        annotImg.classList.add('active');
        noVidOverlay.style.display = 'none';

        if (camera.occupant_state === 'distressed' || camera.occupant_state === 'unconscious' || camera.distress_level > 50) {
            videoFrame.className = 'video-frame feed-alert';
        } else if (camera.occupant_detected) {
            videoFrame.className = 'video-frame feed-active';
        } else {
            videoFrame.className = 'video-frame';
        }
    }

    // Thermal frame
    const thermImg = document.getElementById('thermalImg');
    const noThermOverlay = document.getElementById('noThermalOverlay');
    if (camera.thermal_frame_b64) {
        thermImg.src = 'data:image/jpeg;base64,' + camera.thermal_frame_b64;
        thermImg.classList.add('active');
        noThermOverlay.style.display = 'none';
    }

    // Stats row
    document.getElementById('vDetected').textContent = camera.occupant_detected ? 'YES' : 'No';
    document.getElementById('vDetected').style.color = camera.occupant_detected ? '#10b981' : '#94a3b8';
    document.getElementById('vType').textContent = camera.occupant_type || '--';

    const stateEl = document.getElementById('vState');
    stateEl.textContent = camera.occupant_state || '--';
    stateEl.className = 'vstat-value badge badge-' + (camera.occupant_state || 'none');

    // Expression
    const exprEl = document.getElementById('vExpression');
    if (exprEl) {
        const expr = camera.expression || 'neutral';
        exprEl.textContent = expr.toUpperCase();
        const exprColors = { neutral: 'badge-calm', crying: 'badge-distressed', gasping: 'badge-unconscious',
            pain: 'badge-distressed', struggling: 'badge-restless', unconscious: 'badge-unconscious', unknown: 'badge-none' };
        exprEl.className = 'vstat-value badge ' + (exprColors[expr] || 'badge-none');
    }

    // Motion bar
    const motionBar = document.getElementById('vMotionBar');
    motionBar.style.width = (camera.motion_level || 0) + '%';
    motionBar.style.background = camera.motion_level > 70 ? '#ef4444' : camera.motion_level > 40 ? '#f59e0b' : '#06b6d4';
    document.getElementById('vMotionVal').textContent = Math.round(camera.motion_level || 0) + '%';

    // Distress bar
    const distressBar = document.getElementById('vDistressBar');
    const distressVal = document.getElementById('vDistressVal');
    if (distressBar) {
        const dl = camera.distress_level || 0;
        distressBar.style.width = dl + '%';
        distressBar.style.background = dl > 70 ? '#ef4444' : dl > 40 ? '#f97316' : dl > 15 ? '#f59e0b' : '#10b981';
        distressVal.textContent = Math.round(dl) + '%';
    }

    document.getElementById('vConfidence').textContent = ((camera.confidence || 0) * 100).toFixed(0) + '%';
    document.getElementById('vFps').textContent = camera.fps || '--';

    // --- Distress Indicators ---
    updateDistressIndicator('diCrying', 'diCryingBar', 'diCryingStatus', camera.is_crying, camera.crying_confidence);
    updateDistressIndicator('diGasping', 'diGaspingBar', 'diGaspingStatus', camera.is_gasping, camera.gasping_confidence);
    updateDistressIndicator('diPain', 'diPainBar', 'diPainStatus', camera.is_in_pain, camera.pain_confidence);
    updateDistressIndicator('diStruggling', 'diStrugglingBar', 'diStrugglingStatus', camera.is_struggling, camera.struggling_confidence);
    updateDistressIndicator('diUnconscious', 'diUnconsciousBar', 'diUnconsciousStatus', camera.is_unconscious, camera.unconscious_confidence);

    // Eye/Mouth/Head metrics
    const diEyes = document.getElementById('diEyes');
    if (diEyes) {
        diEyes.textContent = camera.eyes_open ? 'Open' : 'Closed';
        diEyes.style.color = camera.eyes_open ? '#10b981' : '#ef4444';
        if (camera.eyes_closed_duration > 2) {
            diEyes.textContent += ' (' + camera.eyes_closed_duration.toFixed(0) + 's)';
        }
    }
    const diMouth = document.getElementById('diMouth');
    if (diMouth) {
        diMouth.textContent = camera.mouth_open_wide ? 'WIDE OPEN' : camera.mouth_open ? 'Open' : 'Closed';
        diMouth.style.color = camera.mouth_open_wide ? '#ef4444' : camera.mouth_open ? '#f59e0b' : '#94a3b8';
    }
    const diHead = document.getElementById('diHead');
    if (diHead) {
        diHead.textContent = camera.head_drooped ? 'Drooped!' : 'Normal';
        diHead.style.color = camera.head_drooped ? '#ef4444' : '#94a3b8';
    }
    const diBlinks = document.getElementById('diBlinks');
    if (diBlinks) {
        diBlinks.textContent = Math.round(camera.blink_rate || 0);
    }

    // Distress description
    const descEl = document.getElementById('distressDescText');
    const descContainer = document.getElementById('distressDesc');
    if (descEl && descContainer) {
        const desc = camera.distress_description || 'No distress signals detected';
        descEl.textContent = desc;
        descContainer.className = 'distress-description' + (camera.distress_level > 30 ? ' alert' : '');
    }
}

function updateDistressIndicator(containerId, barId, statusId, isActive, confidence) {
    const container = document.getElementById(containerId);
    const bar = document.getElementById(barId);
    const status = document.getElementById(statusId);
    if (!container || !bar || !status) return;

    const conf = confidence || 0;
    container.className = 'distress-indicator' + (isActive ? ' active' : '');
    bar.style.width = (conf * 100) + '%';
    bar.style.background = conf > 0.6 ? '#ef4444' : conf > 0.3 ? '#f97316' : conf > 0.1 ? '#f59e0b' : '#10b981';
    status.textContent = isActive ? 'DETECTED' : (conf > 0.1 ? (conf * 100).toFixed(0) + '%' : '--');
    status.style.color = isActive ? '#ef4444' : (conf > 0.3 ? '#f59e0b' : '#94a3b8');
}

// --- Gauge helpers ---
function setGauge(fillId, value, min, max, thresholds) {
    const el = document.getElementById(fillId);
    if (!el) return;
    const pct = Math.max(0, Math.min(1, (value - min) / (max - min)));
    el.style.strokeDashoffset = GAUGE_CIRCUMFERENCE * (1 - pct);
    let color = '#10b981';
    if (thresholds) {
        if (value >= thresholds[2]) color = '#ef4444';
        else if (value >= thresholds[1]) color = '#f97316';
        else if (value >= thresholds[0]) color = '#f59e0b';
    }
    el.style.stroke = color;
}

function setRiskBar(barId, valId, value) {
    const bar = document.getElementById(barId);
    const val = document.getElementById(valId);
    if (!bar || !val) return;
    bar.style.width = Math.min(100, value) + '%';
    val.textContent = Math.round(value);
    if (value < 30) bar.style.background = '#10b981';
    else if (value < 50) bar.style.background = '#f59e0b';
    else if (value < 75) bar.style.background = '#f97316';
    else bar.style.background = '#ef4444';
}

// --- Main dashboard update ---
function updateDashboard(data) {
    const s = data.sensors;
    const c = data.camera;
    const r = data.risk;

    // Mode indicator
    if (data.video_mode !== undefined) {
        isVideoMode = data.video_mode;
        updateModeIndicator();
    }

    // Environmental gauges
    document.getElementById('tempValue').textContent = s.cabin_temp_c;
    setGauge('tempFill', s.cabin_temp_c, 15, 60, [30, 37, 42]);
    document.getElementById('humidityValue').textContent = s.humidity_pct;
    setGauge('humidityFill', s.humidity_pct, 0, 100, [65, 80, 90]);
    document.getElementById('heatIndexValue').textContent = s.heat_index;
    setGauge('heatIndexFill', s.heat_index, 15, 65, [30, 37, 42]);

    // Air quality
    document.getElementById('co2Value').textContent = Math.round(s.co2_ppm);
    setGauge('co2Fill', s.co2_ppm, 300, 3000, [800, 1500, 2500]);
    document.getElementById('o2Value').textContent = s.o2_pct;
    const o2El = document.getElementById('o2Fill');
    const o2pct = Math.max(0, Math.min(1, (s.o2_pct - 15) / (21 - 15)));
    o2El.style.strokeDashoffset = GAUGE_CIRCUMFERENCE * (1 - o2pct);
    o2El.style.stroke = s.o2_pct > 19.5 ? '#10b981' : s.o2_pct > 18 ? '#f59e0b' : '#ef4444';

    // Seats
    updateSeat('seatFL', 'seatFLval', s.seat_front_left);
    updateSeat('seatFR', 'seatFRval', s.seat_front_right);
    updateSeat('seatRL', 'seatRLval', s.seat_rear_left);
    updateSeat('seatRR', 'seatRRval', s.seat_rear_right);

    // Vehicle status
    setChip('statusEngine', s.engine_running, 'Engine ON', 'Engine Off');
    setChip('statusDoors', !s.doors_locked, 'Unlocked', 'Locked', true);
    setChip('statusWindows', !s.windows_closed, 'Open', 'Closed', true);
    setChip('statusAC', s.ac_running, 'AC ON', 'AC Off');

    // Risk assessment
    setRiskBar('riskTemp', 'riskTempVal', r.cabin_temp_risk);
    setRiskBar('riskAir', 'riskAirVal', r.air_quality_risk);
    setRiskBar('riskThermal', 'riskThermalVal', r.thermal_risk);
    setRiskBar('riskBehavior', 'riskBehaviorVal', r.behavioral_risk);

    document.getElementById('occConfidence').textContent = (r.occupancy_confidence * 100).toFixed(1) + '%';
    document.getElementById('dangerTime').textContent = r.estimated_danger_minutes >= 999 ? 'N/A' : r.estimated_danger_minutes + ' min';
    document.getElementById('actionRequired').textContent = r.action_required.replace(/_/g, ' ').toUpperCase();

    updateRiskBanner(r);
    updateRiskFactors(r.risk_factors);
    updateRecommendations(r.recommendations);
    updateAlertLog(data.alert_history || []);
}

function updateSeat(seatId, valId, pressure) {
    const el = document.getElementById(seatId);
    const val = document.getElementById(valId);
    if (!el || !val) return;
    val.textContent = Math.round(pressure);
    el.classList.toggle('occupied', pressure > 10);
}

function setChip(id, isActive, activeText, inactiveText, invertWarning) {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = isActive ? activeText : inactiveText;
    el.className = 'status-chip' + (isActive ? ' active' : (invertWarning ? ' warning' : ''));
}

function updateRiskBanner(r) {
    const banner = document.getElementById('riskBanner');
    const icon = document.getElementById('riskIcon');
    const label = document.getElementById('riskLabel');
    const detail = document.getElementById('riskDetail');
    const score = document.getElementById('riskScoreNum');
    score.textContent = Math.round(r.overall_risk_score);

    const levels = {
        safe: { icon: '\u2705', cls: 'risk-safe', color: '#10b981' },
        low: { icon: '\u2139\uFE0F', cls: 'risk-low', color: '#3b82f6' },
        moderate: { icon: '\u26A0\uFE0F', cls: 'risk-moderate', color: '#f59e0b' },
        high: { icon: '\uD83D\uDEA8', cls: 'risk-high', color: '#f97316' },
        critical: { icon: '\uD83C\uDD98', cls: 'risk-critical', color: '#ef4444' }
    };
    const lv = levels[r.risk_level] || levels.safe;
    banner.className = 'risk-banner ' + lv.cls;
    icon.textContent = lv.icon;
    label.textContent = r.risk_level.toUpperCase();
    label.style.color = lv.color;
    score.style.color = lv.color;

    if (r.risk_factors && r.risk_factors.length > 0) {
        detail.textContent = r.risk_factors[0];
    } else if (r.recommendations && r.recommendations.length > 0) {
        detail.textContent = r.recommendations[0];
    }
}

function updateRiskFactors(factors) {
    const el = document.getElementById('riskFactors');
    if (!factors || factors.length === 0) {
        el.innerHTML = '<p class="empty-state">No risk factors detected.</p>';
        return;
    }
    el.innerHTML = factors.map(f => '<div class="factor-item">' + escapeHtml(f) + '</div>').join('');
}

function updateRecommendations(recs) {
    const el = document.getElementById('recommendations');
    if (!recs || recs.length === 0) {
        el.innerHTML = '<p class="empty-state">System monitoring.</p>';
        return;
    }
    el.innerHTML = recs.map(r => '<div class="rec-item">' + escapeHtml(r) + '</div>').join('');
}

function updateAlertLog(alerts) {
    const el = document.getElementById('alertLog');
    if (!alerts || alerts.length === 0) {
        el.innerHTML = '<p class="empty-state">No alerts yet.</p>';
        return;
    }
    el.innerHTML = alerts.map(a => {
        const t = new Date(a.timestamp * 1000).toLocaleTimeString();
        return '<div class="alert-entry alert-' + a.level + '">' +
            '<span class="alert-time">' + t + '</span> ' +
            '<span class="alert-title">' + escapeHtml(a.title) + '</span> ' +
            '<span class="alert-msg">' + escapeHtml(a.message) + '</span></div>';
    }).join('');
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

// --- Init ---
document.addEventListener('DOMContentLoaded', () => {
    connectWebSocket();
    refreshVideoList();
});
