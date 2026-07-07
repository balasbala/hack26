/* AutoGuardian Grid - Dashboard Controller */

let ws = null;
let simStartTime = null;
let simTimerInterval = null;

const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 52; // ~326.73

// --- WebSocket ---
function connectWebSocket() {
    const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
    ws = new WebSocket(protocol + '//' + location.host + '/ws');

    ws.onopen = () => {
        document.getElementById('connStatus').innerHTML = '<span class="dot connected"></span><span>Connected</span>';
    };

    ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        if (data.type === 'update') updateDashboard(data);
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
        body: JSON.stringify({
            scenario: scenario,
            occupant_type: occupant || null,
            occupant_seat: seat
        })
    });
}

async function startSimulation() {
    await fetch('/api/simulation/start', { method: 'POST' });
    document.getElementById('btnStart').disabled = true;
    document.getElementById('btnStop').disabled = false;
    simStartTime = Date.now();
    simTimerInterval = setInterval(updateSimTime, 1000);
}

async function stopSimulation() {
    await fetch('/api/simulation/stop', { method: 'POST' });
    document.getElementById('btnStart').disabled = false;
    document.getElementById('btnStop').disabled = true;
    clearInterval(simTimerInterval);
}

function updateSimTime() {
    if (!simStartTime) return;
    const elapsed = Math.floor((Date.now() - simStartTime) / 1000);
    const min = String(Math.floor(elapsed / 60)).padStart(2, '0');
    const sec = String(elapsed % 60).padStart(2, '0');
    document.getElementById('simTime').textContent = min + ':' + sec;
}

// --- Gauge helpers ---
function setGauge(fillId, value, min, max, thresholds) {
    const el = document.getElementById(fillId);
    if (!el) return;
    const pct = Math.max(0, Math.min(1, (value - min) / (max - min)));
    const offset = GAUGE_CIRCUMFERENCE * (1 - pct);
    el.style.strokeDashoffset = offset;

    // Color based on thresholds: [warn, danger, critical]
    let color = '#10b981'; // green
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

// --- Main update ---
function updateDashboard(data) {
    const s = data.sensors;
    const c = data.camera;
    const r = data.risk;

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
    // O2: lower is worse, invert thresholds
    const o2El = document.getElementById('o2Fill');
    const o2pct = Math.max(0, Math.min(1, (s.o2_pct - 15) / (21 - 15)));
    o2El.style.strokeDashoffset = GAUGE_CIRCUMFERENCE * (1 - o2pct);
    if (s.o2_pct > 19.5) o2El.style.stroke = '#10b981';
    else if (s.o2_pct > 18) o2El.style.stroke = '#f59e0b';
    else o2El.style.stroke = '#ef4444';

    // Camera
    const camView = document.getElementById('cameraView');
    if (c.occupant_detected) {
        const stateEmoji = { calm: '&#x1F642;', restless: '&#x1F61F;', distressed: '&#x1F62D;', unconscious: '&#x1F635;' };
        const typeEmoji = c.occupant_type === 'child' ? '&#x1F476;' : '&#x1F436;';
        camView.innerHTML = '<div style="text-align:center"><div style="font-size:48px">' + typeEmoji + '</div><div style="font-size:24px;margin-top:4px">' + (stateEmoji[c.occupant_state] || '') + '</div><div style="font-size:11px;color:#94a3b8;margin-top:2px">Frame #' + c.frame_analyzed + '</div></div>';
        camView.className = 'camera-view' + (c.occupant_state === 'distressed' || c.occupant_state === 'unconscious' ? ' alert' : ' active');
    } else {
        camView.innerHTML = '<div class="camera-placeholder"><span>No Occupant Detected</span></div>';
        camView.className = 'camera-view';
    }

    document.getElementById('camDetected').textContent = c.occupant_detected ? 'YES' : 'No';
    document.getElementById('camType').textContent = c.occupant_type;
    const stateEl = document.getElementById('camState');
    stateEl.textContent = c.occupant_state;
    stateEl.className = 'info-value badge badge-' + c.occupant_state;

    document.getElementById('motionBar').style.width = c.motion_level + '%';
    if (c.motion_level > 70) document.getElementById('motionBar').style.background = '#ef4444';
    else if (c.motion_level > 40) document.getElementById('motionBar').style.background = '#f59e0b';
    else document.getElementById('motionBar').style.background = '#06b6d4';
    document.getElementById('motionValue').textContent = Math.round(c.motion_level) + '%';

    document.getElementById('camCrying').textContent = c.crying_detected ? 'YES' : 'No';
    document.getElementById('camCrying').style.color = c.crying_detected ? '#ef4444' : '#94a3b8';
    document.getElementById('camPanting').textContent = c.panting_detected ? 'YES' : 'No';
    document.getElementById('camPanting').style.color = c.panting_detected ? '#f97316' : '#94a3b8';
    document.getElementById('camConfidence').textContent = (c.confidence * 100).toFixed(1) + '%';

    // Seats
    updateSeat('FL', 'seatFL', 'seatFLval', s.seat_front_left);
    updateSeat('FR', 'seatFR', 'seatFRval', s.seat_front_right);
    updateSeat('RL', 'seatRL', 'seatRLval', s.seat_rear_left);
    updateSeat('RR', 'seatRR', 'seatRRval', s.seat_rear_right);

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

    const actionEl = document.getElementById('actionRequired');
    actionEl.textContent = r.action_required.replace(/_/g, ' ').toUpperCase();

    // Risk banner
    updateRiskBanner(r);

    // Risk factors
    updateRiskFactors(r.risk_factors);
    updateRecommendations(r.recommendations);
    updateAlertLog(data.alert_history || []);
}

function updateSeat(label, seatId, valId, pressure) {
    const el = document.getElementById(seatId);
    const val = document.getElementById(valId);
    if (!el || !val) return;
    val.textContent = Math.round(pressure);
    if (pressure > 10) {
        el.classList.add('occupied');
    } else {
        el.classList.remove('occupied');
    }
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
        safe:     { icon: '\u2705', cls: 'risk-safe',     color: '#10b981' },
        low:      { icon: '\u2139\uFE0F', cls: 'risk-low',      color: '#3b82f6' },
        moderate: { icon: '\u26A0\uFE0F', cls: 'risk-moderate', color: '#f59e0b' },
        high:     { icon: '\uD83D\uDEA8', cls: 'risk-high',     color: '#f97316' },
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
});
