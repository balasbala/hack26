/* AutoGuardian Grid - Dashboard Controller v2.2
   All safety checks (Child, Pet, Driver, Women) run simultaneously off the AI model. */

let ws = null;
let simStartTime = null;
let simTimerInterval = null;
let isVideoMode = false;

const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 52;

// --- Notifications ---
let notifPanelOpen = false;
let notifUnread = 0;
let notifLastCount = 0;

function toggleNotifications() {
    notifPanelOpen ? closeNotifications() : openNotifications();
}

function openNotifications() {
    notifPanelOpen = true;
    document.getElementById('notifPanel').classList.add('open');
    document.getElementById('notifOverlay').classList.add('open');
    document.getElementById('notifPanel').setAttribute('aria-hidden', 'false');
    notifUnread = 0;
    renderNotifBadge();
}

function closeNotifications() {
    notifPanelOpen = false;
    document.getElementById('notifPanel').classList.remove('open');
    document.getElementById('notifOverlay').classList.remove('open');
    document.getElementById('notifPanel').setAttribute('aria-hidden', 'true');
}

function renderNotifBadge() {
    const badge = document.getElementById('notifBadge');
    const bell = document.getElementById('notifBell');
    if (!badge || !bell) return;
    if (notifUnread > 0) {
        badge.textContent = notifUnread > 99 ? '99+' : notifUnread;
        badge.style.display = '';
        bell.classList.add('has-unread');
    } else {
        badge.style.display = 'none';
        bell.classList.remove('has-unread');
    }
}

function trackNotifications(alerts) {
    const count = alerts ? alerts.length : 0;
    // New alerts appear at the front of the history; count the delta as unread
    if (count > notifLastCount && !notifPanelOpen) {
        notifUnread += (count - notifLastCount);
        renderNotifBadge();
    }
    notifLastCount = count;
}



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
    const source = document.getElementById('videoSourceSelect').value;

    if (source === 'simulator') {
        await applyScenario();
    } else {
        // Video mode: AI auto-detect. Human face path drives Child/Driver/Women;
        // pet path drives Pet analysis. Default to child (human) unless Pet chosen.
        const occ = document.getElementById('occupantSelect').value || 'child';
        await fetch('/api/scenario', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ scenario: 'warming', occupant_type: occ, occupant_seat: 'rear_left' })
        });
        await startVideoProcessing();
    }

    await fetch('/api/simulation/start', { method: 'POST' });
    document.getElementById('btnStart').disabled = true;
    document.getElementById('btnStop').disabled = false;
    simStartTime = Date.now();
    simTimerInterval = setInterval(updateSimTime, 1000);
}

async function stopAll() {
    await fetch('/api/video/stop', { method: 'POST' });
    isVideoMode = false;
    updateModeIndicator();

    await fetch('/api/simulation/stop', { method: 'POST' });
    document.getElementById('btnStart').disabled = false;
    document.getElementById('btnStop').disabled = true;
    document.getElementById('videoStatus').textContent = 'Idle';
    clearInterval(simTimerInterval);

    document.getElementById('annotatedImg').classList.remove('active');
    const noVid = document.getElementById('noVideoOverlay');
    if (noVid) noVid.style.display = '';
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
            window._uploadedVideoPath = data.path;
            statusEl.textContent = data.filename + ' (' + data.size_mb + ' MB)';
        } else {
            statusEl.textContent = 'Error: ' + (data.error || data.message);
        }
    } catch (err) {
        statusEl.textContent = 'Upload failed: ' + err.message;
    }
});

document.getElementById('videoSourceSelect').addEventListener('change', async () => {
    updateControlVisibility();
    // Immediately hide the video feed when switching to Simulator, and stop any
    // running video so nothing lingers on screen.
    if (document.getElementById('videoSourceSelect').value === 'simulator') {
        applySimulatorLayout();
        if (isVideoMode) {
            isVideoMode = false;
            updateModeIndicator();
            try { await fetch('/api/video/stop', { method: 'POST' }); } catch (e) {}
            try { await fetch('/api/video/mode', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ mode: 'simulator' })
            }); } catch (e) {}
        }
    }
});

function updateControlVisibility() {
    const source = document.getElementById('videoSourceSelect').value;
    const isSimulator = (source === 'simulator');
    const isUpload = (source === 'upload');

    const setDisp = (id, show) => {
        const el = document.getElementById(id);
        if (el) el.style.display = show ? '' : 'none';
    };
    setDisp('simDivider', isSimulator);
    setDisp('simScenario', isSimulator);
    setDisp('simOccupant', isSimulator);
    setDisp('simSeat', isSimulator);
    setDisp('uploadGroup', isUpload);
    setDisp('aiBadge', !isSimulator);

    applySimulatorLayout();
}

// Always enforce: in simulator mode hide the annotated video feed and let the
// Safety Feed fill the whole card. Called on source change and every update.
function applySimulatorLayout() {
    const sel = document.getElementById('videoSourceSelect');
    const isSimulator = sel && sel.value === 'simulator';
    const annotated = document.getElementById('annotatedContainer');
    const safety = document.getElementById('safetyContainer');
    const display = document.getElementById('videoDisplay');
    const card = document.querySelector('.card-video-feed');
    // In simulator mode ONLY the video feed is removed; the card and the
    // safety feed always stay visible (safety feed fills the freed space).
    if (annotated) annotated.style.display = isSimulator ? 'none' : '';
    if (safety) safety.style.display = '';
    if (card) card.style.display = '';
    if (display) display.classList.toggle('safety-only', !!isSimulator);
}

function resetPage() {
    location.reload();
}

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
        if (!window._uploadedVideoPath) {
            statusEl.textContent = 'Choose a file first';
            return;
        }
        config.source = 'file';
        config.path = window._uploadedVideoPath;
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
    var noVid = document.getElementById('noVideoOverlay');
    if (noVid) noVid.style.display = '';
}

function updateModeIndicator() {
    const el = document.getElementById('modeIndicator');
    if (!el) return;
    if (isVideoMode) {
        el.innerHTML = '<span class="mode-badge video">VIDEO ANALYSIS</span>';
    } else {
        el.innerHTML = '<span class="mode-badge sim">SIMULATOR</span>';
    }
}

// --- Video Feed Update ---
function updateVideoFeed(camera) {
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

    document.getElementById('vDetected').textContent = camera.occupant_detected ? 'YES' : 'No';
    document.getElementById('vDetected').style.color = camera.occupant_detected ? '#10b981' : '#94a3b8';
    document.getElementById('vType').textContent = camera.occupant_type || '--';

    const stateEl = document.getElementById('vState');
    stateEl.textContent = camera.occupant_state || '--';
    stateEl.className = 'vstat-value badge badge-' + (camera.occupant_state || 'none');

    const exprEl = document.getElementById('vExpression');
    if (exprEl) {
        const expr = camera.expression || 'neutral';
        exprEl.textContent = expr.toUpperCase();
        const exprColors = { neutral: 'badge-calm', crying: 'badge-distressed', gasping: 'badge-unconscious',
            pain: 'badge-distressed', struggling: 'badge-restless', unconscious: 'badge-unconscious', unknown: 'badge-none' };
        exprEl.className = 'vstat-value badge ' + (exprColors[expr] || 'badge-none');
    }

    const motionBar = document.getElementById('vMotionBar');
    motionBar.style.width = (camera.motion_level || 0) + '%';
    motionBar.style.background = camera.motion_level > 70 ? '#ef4444' : camera.motion_level > 40 ? '#f59e0b' : '#06b6d4';
    document.getElementById('vMotionVal').textContent = Math.round(camera.motion_level || 0) + '%';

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

    updateDistressIndicator('diCrying', 'diCryingBar', 'diCryingStatus', camera.is_crying, camera.crying_confidence);
    updateDistressIndicator('diGasping', 'diGaspingBar', 'diGaspingStatus', camera.is_gasping, camera.gasping_confidence);
    updateDistressIndicator('diPain', 'diPainBar', 'diPainStatus', camera.is_in_pain, camera.pain_confidence);
    updateDistressIndicator('diStruggling', 'diStrugglingBar', 'diStrugglingStatus', camera.is_struggling, camera.struggling_confidence);
    updateDistressIndicator('diUnconscious', 'diUnconsciousBar', 'diUnconsciousStatus', camera.is_unconscious, camera.unconscious_confidence);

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
    value = value || 0;
    bar.style.width = Math.min(100, value) + '%';
    val.textContent = Math.round(value);
    if (value < 30) bar.style.background = '#10b981';
    else if (value < 50) bar.style.background = '#f59e0b';
    else if (value < 75) bar.style.background = '#f97316';
    else bar.style.background = '#ef4444';
}

function setRiskLevelBadge(id, level) {
    const el = document.getElementById(id);
    if (!el) return;
    level = level || 'safe';
    el.textContent = level.toUpperCase();
    el.className = 'meta-value badge risk-badge-' + level;
}

function renderChips(containerId, chips) {
    const el = document.getElementById(containerId);
    if (!el) return;
    if (!chips || chips.length === 0) {
        el.innerHTML = '<span class="mchip ok">All clear</span>';
        return;
    }
    el.innerHTML = chips.map(c => '<span class="mchip alert">' + escapeHtml(c) + '</span>').join('');
}

// --- Driver safety ---
function updateDriverSafety(d) {
    setRiskBar('drowsyBar', 'drowsyVal', d.drowsiness_level);

    const statusEl = document.getElementById('driverStatus');
    statusEl.textContent = d.status_text || '--';
    statusEl.className = 'module-status level-' + (d.risk_level || 'safe');

    const eyes = document.getElementById('driverEyes');
    if (!d.driver_detected) {
        eyes.textContent = 'No driver';
    } else if (d.eyes_closed_duration > 0.2) {
        eyes.textContent = 'Closed ' + d.eyes_closed_duration.toFixed(1) + 's';
    } else {
        eyes.textContent = 'Open';
    }
    eyes.style.color = d.eyes_closed_duration > 1.5 ? '#ef4444' : '#e2e8f0';

    document.getElementById('driverYawn').textContent = d.yawning ? 'Yes' : 'No';
    document.getElementById('driverHead').textContent = d.head_drooped ? 'Drooped' : 'Upright';
    document.getElementById('driverBlink').textContent = Math.round(d.blink_rate || 0);

    const chips = [];
    if (d.is_unattended) chips.push('UNATTENDED');
    if (d.is_sleeping) chips.push('SLEEPING');
    if (d.is_drowsy && !d.is_sleeping) chips.push('DROWSY');
    if (d.yawning) chips.push('YAWNING');
    if (d.head_drooped) chips.push('HEAD DROOP');
    renderChips('driverChips', chips);

    setRiskLevelBadge('driverRiskBadge', d.risk_level);
    document.getElementById('driverAction').textContent = (d.action_required || 'none').replace(/_/g, ' ').toUpperCase();
}

// --- Women safety ---
function updateWomenSafety(w) {
    setRiskBar('threatBar', 'threatVal', w.threat_level);
    setRiskBar('aggressionBar', 'aggressionVal', w.aggression_level);

    const statusEl = document.getElementById('womenStatus');
    statusEl.textContent = w.status_text || '--';
    statusEl.className = 'module-status level-' + (w.risk_level || 'safe');

    const chips = [];
    if (w.struggle_detected) chips.push('STRUGGLE');
    if (w.screaming_detected) chips.push('SCREAMING');
    if (w.crying_detected) chips.push('CRYING');
    if (w.multiple_occupants) chips.push('MULTIPLE PEOPLE');
    if (w.harassment_suspected) chips.push('HARASSMENT?');
    renderChips('womenChips', chips);

    const sos = document.getElementById('sosBadge');
    if (w.sos_triggered) {
        sos.textContent = 'SOS ACTIVE';
        sos.className = 'sos-badge active';
    } else {
        sos.textContent = 'SOS STANDBY';
        sos.className = 'sos-badge';
    }

    setRiskLevelBadge('womenRiskBadge', w.risk_level);
    document.getElementById('womenAction').textContent = (w.action_required || 'none').replace(/_/g, ' ').toUpperCase();
}

// --- Main dashboard update ---
function updateDashboard(data) {
    const s = data.sensors;
    const c = data.camera;
    const r = data.risk;

    applySimulatorLayout();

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
    const occType = (data.camera && data.camera.occupant_type) || 'none';
    updateSeat('seatFL', 'seatFLval', s.seat_front_left, occType);
    updateSeat('seatFR', 'seatFRval', s.seat_front_right, occType);
    updateSeat('seatRL', 'seatRLval', s.seat_rear_left, occType);
    updateSeat('seatRR', 'seatRRval', s.seat_rear_right, occType);

    setChip('statusEngine', s.engine_running, 'Engine ON', 'Engine Off');
    setChip('statusDoors', !s.doors_locked, 'Unlocked', 'Locked', true);
    setChip('statusWindows', !s.windows_closed, 'Open', 'Closed', true);
    setChip('statusAC', s.ac_running, 'AC ON', 'AC Off');

    updateSeatSource(data.seat_source);

    // Child & Pet risk breakdown
    setRiskBar('riskTemp', 'riskTempVal', r.cabin_temp_risk);
    setRiskBar('riskAir', 'riskAirVal', r.air_quality_risk);
    setRiskBar('riskThermal', 'riskThermalVal', r.thermal_risk);
    setRiskBar('riskBehavior', 'riskBehaviorVal', r.behavioral_risk);
    document.getElementById('occConfidence').textContent = (r.occupancy_confidence * 100).toFixed(1) + '%';
    document.getElementById('dangerTime').textContent = r.estimated_danger_minutes >= 999 ? 'N/A' : r.estimated_danger_minutes + ' min';
    document.getElementById('actionRequired').textContent = r.action_required.replace(/_/g, ' ').toUpperCase();

    // Driver + Women modules (always updated)
    if (data.driver_safety) updateDriverSafety(data.driver_safety);
    if (data.women_safety) updateWomenSafety(data.women_safety);

    // Consolidated Safety Feed panel (replaces thermal view)
    updateSafetyFeed(data);

    // Banner reflects the most severe module (backend-selected primary)
    const subject = data.primary_subject || 'Occupant';
    let active = r, label = 'Child & Pet';
    if (subject === 'Driver' && data.driver_safety) { active = data.driver_safety; label = 'Driver'; }
    else if (subject === 'Person' && data.women_safety) { active = data.women_safety; label = 'Women'; }

    updateRiskBanner(active, label);
    updateRiskFactors(active.risk_factors);
    updateRecommendations(active.recommendations);
    updateAlertLog(data.alert_history || []);
    trackNotifications(data.alert_history || []);
}

function sfSetRow(rowId, badgeId, detailId, level, detailText) {
    const row = document.getElementById(rowId);
    const badge = document.getElementById(badgeId);
    const detail = document.getElementById(detailId);
    if (!row || !badge || !detail) return;
    level = level || 'safe';
    row.className = 'sf-row level-' + level;
    badge.textContent = (level === 'safe' ? 'SAFE' : level.toUpperCase());
    badge.className = 'sf-badge risk-badge-' + level;
    detail.textContent = detailText;
}

function updateSafetyFeed(data) {
    const s = data.sensors || {};
    const c = data.camera || {};
    const r = data.risk || {};
    const d = data.driver_safety || {};
    const w = data.women_safety || {};

    // Occupancy
    const seatKeys = ['seat_front_left', 'seat_front_right', 'seat_rear_left', 'seat_rear_right'];
    const seatNames = { seat_front_left: 'Front-Left', seat_front_right: 'Front-Right',
        seat_rear_left: 'Rear-Left', seat_rear_right: 'Rear-Right' };
    let occSeat = null, occMax = 0;
    seatKeys.forEach(k => { if ((s[k] || 0) > occMax) { occMax = s[k]; occSeat = k; } });
    const occRow = document.getElementById('sfOccupancy');
    const occBadge = document.getElementById('sfOccupancyBadge');
    const occDetail = document.getElementById('sfOccupancyDetail');
    if (occSeat && occMax > 10) {
        occRow.className = 'sf-row level-occupied';
        occBadge.textContent = 'OCCUPIED';
        occBadge.className = 'sf-badge risk-badge-low';
        const srcTxt = data.seat_source === 'camera_estimated' ? ' (AI camera)' :
                       data.seat_source === 'pressure_sensor' ? ' (sensor)' : '';
        occDetail.textContent = seatNames[occSeat] + ' occupied' + srcTxt;
    } else {
        occRow.className = 'sf-row level-safe';
        occBadge.textContent = 'EMPTY';
        occBadge.className = 'sf-badge risk-badge-safe';
        occDetail.textContent = 'No occupant detected';
    }

    // Child & Pet (uses fusion risk)
    const otype = c.occupant_type || 'none';
    const isPetOrChild = (otype === 'child' || otype === 'pet');
    let childDetail;
    if (r.occupant_detected && isPetOrChild) {
        childDetail = (otype === 'pet' ? 'Pet' : 'Child') + ' present - ' + (r.risk_level || 'safe');
    } else if (r.occupant_detected) {
        childDetail = 'Occupant monitored - ' + (r.risk_level || 'safe');
    } else {
        childDetail = 'No child/pet left behind';
    }
    sfSetRow('sfChild', 'sfChildBadge', 'sfChildDetail', r.risk_level, childDetail);

    // Driver
    sfSetRow('sfDriver', 'sfDriverBadge', 'sfDriverDetail', d.risk_level,
        d.status_text || 'Alert & attentive');

    // Women
    sfSetRow('sfWomen', 'sfWomenBadge', 'sfWomenDetail', w.risk_level,
        w.status_text || 'No concern detected');
}

function updateSeatSource(source) {
    const el = document.getElementById('seatSource');
    if (!el) return;
    const map = {
        pressure_sensor: ['Occupancy source: Seat pressure sensor', '#10b981'],
        camera_estimated: ['Occupancy source: AI camera estimate (no pressure sensor)', '#06b6d4'],
        none: ['Occupancy source: No occupant detected', '#94a3b8']
    };
    const info = map[source] || map.none;
    el.textContent = info[0];
    el.style.color = info[1];
}

const OCCUPANT_ICONS = { child: '\uD83D\uDC76', pet: '\uD83D\uDC36',
    driver: '\uD83E\uDDD1', person: '\uD83D\uDC64', unknown: '\uD83D\uDC64' };

function updateSeat(seatId, valId, pressure, occType) {
    const el = document.getElementById(seatId);
    const val = document.getElementById(valId);
    const icon = document.getElementById(seatId + 'icon');
    if (!el || !val) return;
    const occupied = pressure > 10;
    val.textContent = Math.round(pressure);
    el.classList.toggle('occupied', occupied);
    if (icon) {
        icon.textContent = occupied ? (OCCUPANT_ICONS[occType] || OCCUPANT_ICONS.person) : '';
    }
}

function setChip(id, isActive, activeText, inactiveText, invertWarning) {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = isActive ? activeText : inactiveText;
    el.className = 'status-chip' + (isActive ? ' active' : (invertWarning ? ' warning' : ''));
}

function updateRiskBanner(r, label) {
    const banner = document.getElementById('riskBanner');
    const icon = document.getElementById('riskIcon');
    const levelEl = document.getElementById('riskLabel');
    const detail = document.getElementById('riskDetail');
    const score = document.getElementById('riskScoreNum');
    score.textContent = Math.round(r.overall_risk_score || 0);

    const levels = {
        safe: { icon: '\u2705', cls: 'risk-safe', color: '#10b981' },
        low: { icon: '\u2139\uFE0F', cls: 'risk-low', color: '#3b82f6' },
        moderate: { icon: '\u26A0\uFE0F', cls: 'risk-moderate', color: '#f59e0b' },
        high: { icon: '\uD83D\uDEA8', cls: 'risk-high', color: '#f97316' },
        critical: { icon: '\uD83C\uDD98', cls: 'risk-critical', color: '#ef4444' }
    };
    const lv = levels[r.risk_level] || levels.safe;
    // Combined header keeps its layout class; only swap the risk-* state class.
    banner.className = 'header risk-banner ' + lv.cls;
    icon.textContent = lv.icon;
    levelEl.textContent = (label ? label + ': ' : '') + (r.risk_level || 'safe').toUpperCase();
    levelEl.style.color = lv.color;
    score.style.color = lv.color;

    if (r.status_text) {
        detail.textContent = r.status_text;
    } else if (r.risk_factors && r.risk_factors.length > 0) {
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
document.addEventListener('DOMContentLoaded', async () => {
    // Reset backend + UI on every page load so a refresh clears everything.
    await resetEverything();

    // Camera is the default video source and is re-applied on every refresh.
    const vs = document.getElementById('videoSourceSelect');
    if (vs) vs.value = 'webcam';
    connectWebSocket();
    updateControlVisibility();
});

async function resetEverything() {
    try {
        await fetch('/api/reset', { method: 'POST' });
    } catch (e) { /* backend may not be ready; ignore */ }

    // Reset local UI state
    isVideoMode = false;
    simStartTime = null;
    if (simTimerInterval) { clearInterval(simTimerInterval); simTimerInterval = null; }
    notifUnread = 0;
    notifLastCount = 0;
    window._uploadedVideoPath = null;

    // Buttons + status
    const btnStart = document.getElementById('btnStart');
    const btnStop = document.getElementById('btnStop');
    if (btnStart) btnStart.disabled = false;
    if (btnStop) btnStop.disabled = true;
    const vStatus = document.getElementById('videoStatus');
    if (vStatus) vStatus.textContent = 'Idle';
    const simTime = document.getElementById('simTime');
    if (simTime) simTime.textContent = '00:00';
    const uploadStatus = document.getElementById('uploadStatus');
    if (uploadStatus) uploadStatus.textContent = '';
    updateModeIndicator();
    renderNotifBadge();

    // Clear video frames
    const annot = document.getElementById('annotatedImg');
    if (annot) annot.classList.remove('active');
    const noVid = document.getElementById('noVideoOverlay');
    if (noVid) noVid.style.display = '';
    const vf = document.getElementById('videoFrame');
    if (vf) vf.className = 'video-frame';
}
