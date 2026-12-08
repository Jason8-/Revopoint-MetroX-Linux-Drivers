"""Lightweight local Web UI ('metrox ui') for live preview, mode switching, and Start/Stop scanning."""

from __future__ import annotations

import json
import re
import signal
import sys
import threading
import time
import traceback
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .bluetooth import (
    TILT_MAX_DEG,
    TILT_MIN_DEG,
    TURN_SPEED_MAX_S,
    TURN_SPEED_MIN_S,
    RevopointTurntableClient,
    compute_adaptive_speed,
)
from .calibration import (
    RgbCalibration,
    load_factory_rectify_rotations,
    load_rgb_calibration,
    parse_camparam_yaml,
)
from .device import MetroXDevice, find_v4l2_devices, preisp_cmd
from .protocol import HardwareButtonTracker, parse_frame_button_header
from .scanner import IncrementalFuser, build_poisson_mesh, classify_laser_bank, rectify_laser_pair


def _normalize_mode(mode: str, high_res: Optional[bool] = None) -> tuple[str, bool]:
    """Map UI/API mode strings ('full-field', 'laser-800', 'laser-2mp', 'laser') to (mode, high_res)."""
    m = (mode or "full-field").strip().lower()
    if m == "laser-2mp":
        return "laser", True
    if m == "laser-800":
        return "laser", False
    if m == "laser":
        return "laser", bool(high_res) if high_res is not None else False
    return "full-field", False


def _mode_key(mode: str, high_res: bool) -> str:
    if mode == "laser":
        return "laser-2mp" if high_res else "laser-800"
    return "full-field"


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Revopoint MetroX Linux</title>
<style>
  body { font-family: system-ui, sans-serif; background: #11161d; color: #e6edf3; margin: 0; padding: 20px; }
  h1 { margin: 0 0 16px; font-size: 20px; color: #58a6ff; }
  .grid { display: grid; grid-template-columns: 320px 1fr; gap: 20px; align-items: start; }
  .card { background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; }
  label { display: block; font-size: 13px; margin: 10px 0 4px; color: #8b949e; }
  select, input, button { width: 100%; box-sizing: border-box; padding: 8px 10px; border-radius: 6px; border: 1px solid #30363d; background: #0d1117; color: #e6edf3; }
  input[type="checkbox"] { width: auto; margin-right: 6px; vertical-align: middle; }
  .check-row { display: flex; align-items: center; margin-top: 10px; font-size: 13px; color: #e6edf3; cursor: pointer; }
  .row { display: flex; gap: 8px; margin-top: 12px; }
  button { cursor: pointer; font-weight: 600; }
  button:disabled, select:disabled { opacity: 0.45; cursor: not-allowed; }
  .state-banner { margin-top: 10px; padding: 8px 10px; border-radius: 6px; font-size: 13px; font-weight: 600; text-align: center; border: 1px solid #30363d; background: #0d1117; color: #8b949e; }
  .state-scanning { background: rgba(35, 134, 54, 0.22); border-color: #2ea043; color: #3fb950; }
  .state-fusing { background: rgba(210, 153, 34, 0.22); border-color: #d29922; color: #e3b341; }
  .state-tuning, .state-switching { background: rgba(31, 111, 235, 0.22); border-color: #388bfd; color: #79c0ff; }
  .state-error { background: rgba(218, 54, 51, 0.25); border-color: #f85149; color: #ff7b72; }
  .track-banner { margin-top: 8px; padding: 8px 10px; border-radius: 6px; font-size: 12px; font-weight: 600; border: 1px solid #30363d; background: #0d1117; color: #8b949e; }
  .track-ok { background: rgba(35, 134, 54, 0.16); border-color: #2ea043; color: #3fb950; }
  .track-recovered { background: rgba(31, 111, 235, 0.18); border-color: #388bfd; color: #79c0ff; }
  .track-degraded { background: rgba(210, 153, 34, 0.24); border-color: #d29922; color: #f0b72f; }
  .track-lost { background: rgba(218, 54, 51, 0.30); border-color: #f85149; color: #ff7b72; animation: pulseWarn 1.1s infinite; }
  @keyframes pulseWarn { 0%,100% { opacity: 1; } 50% { opacity: 0.65; } }
  .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; margin-top: 8px; }
  .metric-box { background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 6px 8px; font-size: 11px; color: #8b949e; }
  .metric-box b { display: block; font-size: 13px; color: #e6edf3; font-family: monospace; margin-top: 2px; }
  .btn-start { background: #238636; border-color: #2ea043; }
  .btn-stop { background: #da3633; border-color: #f85149; }
  .btn-sec { background: #1f6feb; border-color: #388bfd; }
  .btn-warn { background: #21262d; border-color: #6e7681; }
  .btn-sm { padding: 4px 8px; font-size: 11px; width: auto; }
  .history { margin-top: 12px; max-height: 220px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; }
  .hist-item { background: #0d1117; border: 1px solid #30363d; border-radius: 6px; padding: 8px; font-size: 12px; }
  .hist-name { font-family: monospace; color: #58a6ff; margin-bottom: 6px; }
  .hist-btns { display: flex; gap: 6px; }
  .status { margin-top: 12px; font-family: monospace; font-size: 12px; background: #0d1117; padding: 10px; border-radius: 6px; white-space: pre-wrap; }
  img { width: 100%; border-radius: 8px; border: 1px solid #30363d; background: #000; }
</style>
</head>
<body>
  <h1>Revopoint MetroX — Linux Control &amp; Scan UI</h1>
  <div class="grid">
    <div class="card">
      <label>Scan Mode</label>
      <select id="mode" onchange="applyConfig()">
        <option value="full-field">Full-Field (Structured Light 800x600)</option>
        <option value="laser-800">Blue Laser (Fast 800x600)</option>
        <option value="laser-2mp">Blue Laser (High-Detail 2MP 1600x1200)</option>
      </select>
      <label class="check-row"><input id="rgbColor" type="checkbox" checked onchange="applyConfig()"> RGB Color Mapping <span id="rgbHint" style="color:#8b949e;font-size:11px;margin-left:4px"></span></label>
      <label class="check-row"><input id="manual" type="checkbox" onchange="applyConfig()"> Manual Exposure &amp; Gain</label>
      <label>Exposure (us): <span id="expVal">1350</span></label>
      <input id="exposure" type="range" min="100" max="3000" step="50" value="1350" disabled
             oninput="expVal.textContent=this.value">
      <label>Gain: <span id="gainVal">8</span></label>
      <input id="gain" type="range" min="1" max="15" step="1" value="8" disabled
             oninput="gainVal.textContent=this.value">
      <div class="row">
        <button id="btnApply" class="btn-sec" onclick="applyConfig()">Apply Settings</button>
        <button id="btnReset" class="btn-warn" onclick="resetCamera()">Reset Camera</button>
      </div>
      <div class="row">
        <button id="btnStart" class="btn-start" onclick="startScan()">Start Scan</button>
        <button id="btnStop" class="btn-stop" onclick="stopScan()" disabled>Stop &amp; Fuse</button>
      </div>
      <div id="stateBanner" class="state-banner">Status: Waiting (Idle)</div>
      <div id="trackingBanner" class="track-banner">Tracking: Ready</div>
      <div class="metrics">
        <div class="metric-box">FPS<b id="mFps">0.0</b></div>
        <div class="metric-box">Kept<b id="mKept">100%</b></div>
        <div class="metric-box">Markers<b id="mMarkers">0</b></div>
        <div class="metric-box">Recoveries<b id="mRecov">0</b></div>
        <div class="metric-box">RMSE (mm)<b id="mRmse">0.00</b></div>
        <div class="metric-box">Camera<b id="mCam">ready</b></div>
      </div>
      <label style="margin-top:14px">Bluetooth Accessories &amp; Turntable</label>
      <div class="row" style="margin-top:4px">
        <button id="btnBtScan" class="btn-sec btn-sm" style="flex:1" onclick="scanBluetooth()">Scan BLE</button>
        <button id="btnBtConn" class="btn-start btn-sm" style="flex:1" onclick="connectBluetooth()">Pair &amp; Connect</button>
        <button id="btnBtDisc" class="btn-warn btn-sm" style="flex:1" onclick="disconnectBluetooth()" disabled>Disconnect</button>
      </div>
      <select id="btDevices" style="margin-top:6px">
        <option value="">-- Click Scan BLE to find REVO_DUAL_AXIS_TABLE --</option>
      </select>
      <div id="ttBanner" class="track-banner">Turntable: Not Connected</div>
      <label class="check-row"><input id="ttManual" type="checkbox" onchange="applyTurntable()"> Manual Turntable Control</label>
      <label class="check-row"><input id="ttAutoTilt" type="checkbox" checked onchange="applyTurntable()"> Auto-Tilt Sweep (+6&deg; / -5&deg;)</label>
      <label>Speed (sec/rev, lower = faster): <span id="ttSpeedVal">36</span>s</label>
      <input id="ttSpeed" type="range" min="18" max="90" step="2" value="36" disabled
             oninput="ttSpeedVal.textContent=this.value">
      <label>Tilt Angle (&deg;): <span id="ttTiltVal">0</span>&deg;</label>
      <input id="ttTilt" type="range" min="-30" max="30" step="1" value="0" disabled
             oninput="ttTiltVal.textContent=this.value">
      <div class="row" style="margin-top:6px">
        <button id="btnTtApply" class="btn-sec btn-sm" style="flex:1" onclick="applyTurntable()" disabled>Apply</button>
        <button id="btnTtSpin" class="btn-start btn-sm" style="flex:1" onclick="ttAction('start')" disabled>Spin</button>
        <button id="btnTtStop" class="btn-stop btn-sm" style="flex:1" onclick="ttAction('stop')" disabled>Pause</button>
      </div>
      <div class="row" style="margin-top:6px">
        <button id="btnTtTiltDn" class="btn-warn btn-sm" style="flex:1" onclick="setTiltPreset(-12)" disabled>Tilt -12&deg;</button>
        <button id="btnTtTilt0" class="btn-warn btn-sm" style="flex:1" onclick="ttAction('home_tilt')" disabled>Tilt 0&deg;</button>
        <button id="btnTtTiltUp" class="btn-warn btn-sm" style="flex:1" onclick="setTiltPreset(12)" disabled>Tilt +12&deg;</button>
      </div>
      <label>Scan History</label>
      <div class="history" id="history">Loading...</div>
      <div class="status" id="status">Initializing...</div>
    </div>
    <div class="card">
      <img src="/stream.mjpg" alt="Live MetroX Stereo/Depth Preview">
      <label style="margin-top:12px">Live 3D Scan Preview (drag to orbit, scroll to zoom)</label>
      <canvas id="preview3d" width="900" height="420" style="width:100%;height:340px;border-radius:8px;border:1px solid #30363d;background:#0d1117;display:block;cursor:grab"></canvas>
    </div>
  </div>
<script>
const elMode = document.getElementById('mode');
const elRgbColor = document.getElementById('rgbColor');
const elRgbHint = document.getElementById('rgbHint');
const elManual = document.getElementById('manual');
const elExp = document.getElementById('exposure');
const elGain = document.getElementById('gain');
const elExpVal = document.getElementById('expVal');
const elGainVal = document.getElementById('gainVal');
const elHistory = document.getElementById('history');
const elStatus = document.getElementById('status');
const elBtnApply = document.getElementById('btnApply');
const elBtnReset = document.getElementById('btnReset');
const elBtnStart = document.getElementById('btnStart');
const elBtnStop = document.getElementById('btnStop');
const elStateBanner = document.getElementById('stateBanner');
const elTrackBanner = document.getElementById('trackingBanner');
const elMFps = document.getElementById('mFps');
const elMKept = document.getElementById('mKept');
const elMMarkers = document.getElementById('mMarkers');
const elMRecov = document.getElementById('mRecov');
const elMRmse = document.getElementById('mRmse');
const elMCam = document.getElementById('mCam');
const elBtnBtScan = document.getElementById('btnBtScan');
const elBtnBtConn = document.getElementById('btnBtConn');
const elBtnBtDisc = document.getElementById('btnBtDisc');
const elBtDevices = document.getElementById('btDevices');
const elTtBanner = document.getElementById('ttBanner');
const elTtManual = document.getElementById('ttManual');
const elTtAutoTilt = document.getElementById('ttAutoTilt');
const elTtSpeed = document.getElementById('ttSpeed');
const elTtSpeedVal = document.getElementById('ttSpeedVal');
const elTtTilt = document.getElementById('ttTilt');
const elTtTiltVal = document.getElementById('ttTiltVal');
const elBtnTtApply = document.getElementById('btnTtApply');
const elBtnTtSpin = document.getElementById('btnTtSpin');
const elBtnTtStop = document.getElementById('btnTtStop');
const elBtnTtTiltDn = document.getElementById('btnTtTiltDn');
const elBtnTtTilt0 = document.getElementById('btnTtTilt0');
const elBtnTtTiltUp = document.getElementById('btnTtTiltUp');

function renderBtDevices(devices, connectedAddr) {
  if (!devices || !devices.length) return;
  const cur = elBtDevices.value;
  elBtDevices.innerHTML = devices.map(d => {
    const tag = d.is_revopoint ? '[REVOPOINT] ' : '';
    const conn = (connectedAddr && d.address === connectedAddr) ? ' (Connected)' : '';
    return `<option value="${d.address}" data-name="${d.name}">${tag}${d.name} (${d.rssi}dBm)${conn}</option>`;
  }).join('');
  if (cur && [...elBtDevices.options].some(o => o.value === cur)) elBtDevices.value = cur;
}
async function scanBluetooth() {
  elBtnBtScan.disabled = true;
  elBtnBtScan.textContent = 'Scanning...';
  try {
    const res = await post('/api/bluetooth/scan', {});
    renderBtDevices(res.data.devices || [], null);
  } finally {
    elBtnBtScan.disabled = false;
    elBtnBtScan.textContent = 'Scan BLE';
  }
}
async function connectBluetooth() {
  const opt = elBtDevices.options[elBtDevices.selectedIndex];
  const addr = opt ? opt.value : '';
  const name = opt ? (opt.getAttribute('data-name') || opt.textContent) : '';
  if (!addr) { await scanBluetooth(); }
  const opt2 = elBtDevices.options[elBtDevices.selectedIndex];
  const addr2 = opt2 ? opt2.value : '';
  const name2 = opt2 ? (opt2.getAttribute('data-name') || '') : '';
  if (!addr2) return;
  elBtnBtConn.disabled = true;
  elBtnBtConn.textContent = 'Pairing...';
  try {
    await post('/api/bluetooth/connect', { address: addr2, name: name2 });
  } finally {
    elBtnBtConn.disabled = false;
    elBtnBtConn.textContent = 'Pair & Connect';
  }
}
async function disconnectBluetooth() {
  await post('/api/bluetooth/disconnect', {});
}
function applyTurntable() {
  post('/api/turntable/config', {
    manual: elTtManual.checked,
    auto_tilt: elTtAutoTilt.checked,
    speed: +elTtSpeed.value,
    tilt: +elTtTilt.value
  });
}
function ttAction(action) {
  post('/api/turntable/config', {
    manual: elTtManual.checked,
    auto_tilt: elTtAutoTilt.checked,
    speed: +elTtSpeed.value,
    tilt: +elTtTilt.value,
    action
  });
}
function setTiltPreset(deg) {
  elTtTilt.value = deg;
  elTtTiltVal.textContent = deg;
  applyTurntable();
}

async function post(url, body) {
  const r = await fetch(url, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {}) });
  return { ok: r.ok, status: r.status, data: await r.json().catch(() => ({})) };
}
function syncSliderLock(busy) {
  elExp.disabled = !elManual.checked || !!busy;
  elGain.disabled = !elManual.checked || !!busy;
}
function applyConfig() {
  syncSliderLock(false);
  post('/api/config', { mode: elMode.value, rgb_color: elRgbColor.checked, manual: elManual.checked, exposure: +elExp.value, gain: +elGain.value });
}
async function resetCamera() {
  elBtnReset.disabled = true;
  await post('/api/camera/reset', {});
}
async function startScan() {
  elBtnStart.disabled = true;
  await post('/api/scan/start', { mode: elMode.value, rgb_color: elRgbColor.checked, manual: elManual.checked, exposure: +elExp.value, gain: +elGain.value });
}
function stopScan() {
  post('/api/scan/stop', {});
}
function downloadScan(id, kind) {
  window.location = '/api/scans/' + encodeURIComponent(id) + '/' + kind;
}
async function deleteScan(id) {
  await post('/api/scans/delete', { id });
  await refreshHistory();
}
async function refreshHistory() {
  try {
    const scans = await (await fetch('/api/scans')).json();
    if (!scans.length) {
      elHistory.innerHTML = '<div style="color:#8b949e;font-size:12px">No saved scans yet.</div>';
      return;
    }
    elHistory.innerHTML = scans.map(s => `
      <div class="hist-item">
        <div class="hist-name">${s.id}</div>
        <div class="hist-btns">
          ${s.has_cloud ? `<button class="btn-sm btn-sec" onclick="downloadScan('${s.id}','cloud')">Cloud</button>` : ''}
          ${s.has_mesh ? `<button class="btn-sm btn-sec" onclick="downloadScan('${s.id}','mesh')">Mesh</button>` : ''}
          <button class="btn-sm btn-stop" onclick="deleteScan('${s.id}')">Delete</button>
        </div>
      </div>
    `).join('');
  } catch (e) {}
}
let wasFusing = false;
let lastHwBtnSeq = 0;
let yaw = 0.4, pitch = 0.3, zoom = 1.0, drag = false, lx = 0, ly = 0;
let livePts = [], liveCols = [], liveTotalPts = 0;
const cv3 = document.getElementById('preview3d');
const ctx3 = cv3.getContext('2d');
cv3.addEventListener('mousedown', e => { drag = true; lx = e.clientX; ly = e.clientY; cv3.style.cursor = 'grabbing'; });
window.addEventListener('mouseup', () => { drag = false; cv3.style.cursor = 'grab'; });
window.addEventListener('mousemove', e => {
  if (!drag) return;
  yaw += (e.clientX - lx) * 0.01;
  pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - ly) * 0.01));
  lx = e.clientX; ly = e.clientY;
  draw3D();
});
cv3.addEventListener('wheel', e => { e.preventDefault(); zoom = Math.max(0.3, Math.min(4.0, zoom * (e.deltaY > 0 ? 0.9 : 1.1))); draw3D(); });

function draw3D() {
  const W = cv3.width, H = cv3.height;
  ctx3.fillStyle = '#0d1117';
  ctx3.fillRect(0, 0, W, H);
  if (!livePts.length) {
    ctx3.fillStyle = '#8b949e'; ctx3.font = '14px system-ui';
    ctx3.fillText('Start a scan to preview the live 3D point cloud...', 20, 32);
    return;
  }
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  let maxR = 1;
  for (let i = 0; i < livePts.length; i++) {
    const p = livePts[i];
    const r = Math.abs(p[0]) + Math.abs(p[1]) + Math.abs(p[2]);
    if (r > maxR) maxR = r;
  }
  const scale = (Math.min(W, H) * 0.72 * zoom) / maxR;
  const proj = new Array(livePts.length);
  for (let i = 0; i < livePts.length; i++) {
    const [x, y, z] = livePts[i];
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    proj[i] = [W * 0.5 + x1 * scale, H * 0.5 - y2 * scale, z2, liveCols[i] || '#58a6ff'];
  }
  proj.sort((a, b) => a[2] - b[2]);
  let zMin = Infinity, zMax = -Infinity;
  for (let i = 0; i < proj.length; i++) {
    if (proj[i][2] < zMin) zMin = proj[i][2];
    if (proj[i][2] > zMax) zMax = proj[i][2];
  }
  const zSpan = Math.max(1e-3, zMax - zMin);
  for (let i = 0; i < proj.length; i++) {
    const t = (proj[i][2] - zMin) / zSpan;
    let col = proj[i][3];
    if (!col || col === '#58a6ff') {
      const r = Math.round(56 + 190 * t);
      const g = Math.round(189 + 66 * t);
      const b = 255;
      col = `rgb(${r},${g},${b})`;
    } else if (col[0] === '#' && col.length === 7) {
      let r = parseInt(col.slice(1, 3), 16), g = parseInt(col.slice(3, 5), 16), b = parseInt(col.slice(5, 7), 16);
      if (r + g + b < 240) {
        r = Math.min(255, Math.round(r + 80 + 140 * t));
        g = Math.min(255, Math.round(g + 160 + 80 * t));
        b = Math.min(255, Math.round(b + 210));
        col = `rgb(${r},${g},${b})`;
      }
    }
    ctx3.fillStyle = col;
    ctx3.fillRect(proj[i][0], proj[i][1], 3, 3);
  }
  ctx3.fillStyle = '#8b949e'; ctx3.font = '12px monospace';
  ctx3.fillText(`Preview: ${livePts.length} / ${liveTotalPts} pts`, 12, 22);
}

async function refreshPreview3D() {
  try {
    const d = await (await fetch('/api/preview3d')).json();
    livePts = d.pts || []; liveCols = d.cols || []; liveTotalPts = d.total || livePts.length;
    draw3D();
  } catch (e) {}
}
draw3D();

setInterval(async () => {
  try {
    const s = await (await fetch('/api/status')).json();
    const st = s.state || (s.fusing ? 'fusing' : (s.scanning ? 'scanning' : 'idle'));
    const busy = st !== 'idle';
    const modeKey = s.mode_key || (s.mode === 'laser' ? (s.high_res ? 'laser-2mp' : 'laser-800') : 'full-field');
    if (document.activeElement !== elMode || busy) elMode.value = modeKey;
    elMode.disabled = busy;
    elRgbColor.disabled = busy || modeKey !== 'full-field';
    elRgbHint.textContent = modeKey !== 'full-field' ? '(paused in Laser)' : '';
    elManual.disabled = s.fusing || st === 'switching' || st === 'recovering';
    elBtnApply.disabled = s.fusing || st === 'switching' || st === 'recovering';
    elBtnReset.disabled = !!(s.scanning || s.fusing || st === 'switching' || st === 'recovering' || st === 'tuning');
    elBtnStart.disabled = busy;
    elBtnStop.disabled = !s.scanning;
    elManual.checked = !!s.manual;
    elRgbColor.checked = !!s.rgb_color;
    syncSliderLock(s.fusing || st === 'switching' || st === 'recovering');
    const stClass = st === 'scanning' ? ' state-scanning'
      : (st === 'fusing' ? ' state-fusing'
      : ((st === 'tuning' || st === 'switching' || st === 'recovering') ? ' state-switching'
      : (st === 'error' ? ' state-error' : '')));
    elStateBanner.className = 'state-banner' + stClass;
    elStateBanner.textContent = st === 'scanning'
      ? `Status: Scanning (${s.accepted_frames}/${s.captured_frames} frames, ${s.last_points} pts)`
      : (st === 'fusing' ? 'Status: Fusing & Saving Mesh...'
      : (st === 'tuning' ? 'Status: Auto-tuning Laser...'
      : (st === 'switching' ? 'Status: Switching Camera Mode...'
      : (st === 'recovering' ? 'Status: Recovering Camera Stream...'
      : (st === 'error' ? `Status: Camera Error — Click Reset Camera` : 'Status: Waiting (Idle)')))));
    const ts = s.tracking_state || 'idle';
    elTrackBanner.className = 'track-banner' + (
      ts === 'lost' ? ' track-lost'
      : (ts === 'degraded' ? ' track-degraded'
      : (ts === 'recovered' ? ' track-recovered'
      : (ts === 'ok' ? ' track-ok' : '')))
    );
    elTrackBanner.textContent = s.tracking_warning
      ? `Tracking (${ts.toUpperCase()}): ${s.tracking_warning}`
      : (ts === 'ok' ? `Tracking: Locked (${s.kept_pct ?? 100}% kept)`
      : (ts === 'recovered' ? `Tracking: Recovered automatically (${s.recovery_count || 0}x)`
      : 'Tracking: Ready'));
    elMFps.textContent = (s.fps ?? 0).toFixed(1);
    elMKept.textContent = `${Math.round(s.kept_pct ?? 100)}%`;
    elMMarkers.textContent = `${s.last_markers ?? 0}`;
    elMRecov.textContent = `${s.recovery_count ?? 0}`;
    elMRmse.textContent = (s.last_rmse ?? 0).toFixed(2);
    elMCam.textContent = s.camera_state || 'ready';
    if (!s.manual || (s.hw_button_seq && s.hw_button_seq !== lastHwBtnSeq)) {
      elExp.value = s.exposure_us;
      elExpVal.textContent = s.exposure_us;
      elGain.value = s.gain;
      elGainVal.textContent = s.gain;
    }
    if (s.hw_button_seq) lastHwBtnSeq = s.hw_button_seq;
    const ttConn = !!s.tt_connected;
    elBtnBtDisc.disabled = !ttConn;
    elTtManual.checked = !!s.tt_manual;
    elTtAutoTilt.checked = !!s.tt_auto_tilt;
    elTtSpeed.disabled = !ttConn || !s.tt_manual;
    elTtTilt.disabled = !ttConn;
    elBtnTtApply.disabled = !ttConn;
    elBtnTtSpin.disabled = !ttConn;
    elBtnTtStop.disabled = !ttConn;
    elBtnTtTiltDn.disabled = !ttConn;
    elBtnTtTilt0.disabled = !ttConn;
    elBtnTtTiltUp.disabled = !ttConn;
    if (!s.tt_manual || !ttConn) {
      elTtSpeed.value = Math.round(s.tt_speed ?? 36);
      elTtSpeedVal.textContent = Math.round(s.tt_speed ?? 36);
      elTtTilt.value = Math.round(s.tt_tilt ?? 0);
      elTtTiltVal.textContent = Math.round(s.tt_tilt ?? 0);
    }
    elTtBanner.className = 'track-banner' + (
      !ttConn ? '' : (s.tt_paused_tracking ? ' track-lost' : (s.tt_spinning ? ' track-ok' : ' track-recovered'))
    );
    elTtBanner.textContent = !ttConn
      ? `Turntable: ${s.tt_status || 'Not Connected'}`
      : (s.tt_paused_tracking
          ? `Turntable: PAUSED (Tracking Lost) | Tilt ${Math.round(s.tt_tilt ?? 0)}deg`
          : (s.tt_spinning
              ? `Turntable: Spinning ${Math.round(s.tt_speed ?? 36)}s/rev (${s.tt_manual ? 'Manual' : 'Auto FPS'}) | Tilt ${Math.round(s.tt_tilt ?? 0)}deg`
              : `Turntable: Ready (${s.tt_name || s.tt_address}) | Tilt ${Math.round(s.tt_tilt ?? 0)}deg`));
    if (s.scanning) refreshPreview3D();
    if (wasFusing && !s.fusing) { refreshHistory(); refreshPreview3D(); }
    wasFusing = !!s.fusing;
    elStatus.textContent = JSON.stringify(s, null, 2);
  } catch (e) {}
}, 800);
refreshHistory();
</script>
</body>
</html>
"""


class ScannerSession:
    """Thread-safe controller owning the MetroX HID handle and V4L2 video stream."""

    def __init__(
        self,
        out_dir: str = "scan_out",
        calib_path: str = "calib/camparam.yaml",
        turntable_config_path: Optional[Path] = None,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.calib_path = Path(calib_path)
        self.lock = threading.Lock()
        self.mode = "full-field"
        self.high_res = False
        self.rgb_color = True
        self.manual = False
        self.exposure = 1350
        self.gain = 8
        self._preview_tick = 0
        self.scanning = False
        self.fusing = False
        self.captured_frames = 0
        self.accepted_frames = 0
        self.last_message = "Ready"
        self.last_points = 0
        self.last_tris = 0
        self.latest_jpeg: Optional[bytes] = None
        self._jpeg_cond = threading.Condition()
        self._jpeg_seq = 0
        self._last_preview_ts: float = 0.0
        self._last_preview_bank: str = ""
        self.latest_rgb_bgr: Optional[np.ndarray] = None
        self._live_preview: tuple[list, list] = ([], [])
        self._pause_rgb = False
        self._laser_warmup = False
        self._stop_flag = False
        self._rgb_thread: Optional[threading.Thread] = None
        self._rgb_paused_ack = threading.Event()
        self.camera_state = "ready"
        self._consec_read_fails = 0
        self._recovering = False
        self.fps: float = 0.0
        self.scan_fps: float = 0.0
        self._last_frame_ts: float = 0.0
        self._pending_config: Optional[tuple] = None
        self._config_event = threading.Event()
        self._scan_frame_queue: deque[tuple] = deque(maxlen=4)
        self._laser_slot_bs: Optional[tuple] = None
        self._laser_slot_sl: Optional[tuple] = None
        self._laser_next_bank: str = "\\"
        self._fuser: Optional[IncrementalFuser] = None
        self._scan_thread: Optional[threading.Thread] = None
        self._capture_thread: Optional[threading.Thread] = None
        self._current_scan_id: Optional[str] = None
        self._last_auto_ts = 0.0
        self._depth_dev: Optional[str] = None
        self._rgb_dev: Optional[str] = None
        self._dev: Optional[MetroXDevice] = None
        self._cap = None
        self._calib = None
        self._factory_r1_r2 = None
        self._rgb_calib: Optional[RgbCalibration] = None
        self._pending_reset = False
        self._reset_event = threading.Event()
        self._btn_tracker = HardwareButtonTracker()
        self.hw_button_seq: int = 0
        self.last_hw_button: str = ""
        self._last_play_btn_ts: float = 0.0
        self._play_toggle_busy: bool = False
        tt_cfg = turntable_config_path if turntable_config_path is not None else (self.out_dir.parent / ".turntable.json")
        self._turntable = RevopointTurntableClient(config_path=tt_cfg)
        self._tt_user_disconnected: bool = False
        self._tt_tilt_cancel_gen: int = 0
        self.tt_manual: bool = False
        self.tt_auto_tilt: bool = True
        self.tt_speed: float = 36.0
        self.tt_tilt: float = 0.0
        self.tt_spinning: bool = False
        self.tt_paused_tracking: bool = False
        self._tt_last_speed_ts: float = 0.0
        self._tt_last_tilt_ts: float = 0.0
        self._tt_last_tilt_recover_ts: float = 0.0
        self._tt_tilt_idx: int = 0
        self._tt_tilt_target: float = 0.0

    def _use_2mp(self) -> bool:
        return self.high_res and self.mode == "laser"

    def _open_cap(self) -> None:
        if not self._depth_dev:
            return
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        is_laser = self.mode == "laser"
        w = 1600 if is_laser else 800
        h = 1200
        fourcc = "YUY2" if is_laser else "Y16 "
        cap = cv2.VideoCapture(self._depth_dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            self.camera_state = "error"
            raise RuntimeError(f"Failed to open {self._depth_dev}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        for _ in range(1):
            cap.read()
        if is_laser and self._dev is not None:
            laser_active = self.scanning or self.manual or self._laser_warmup
            self._dev.activate_laser_stream(
                exposure_us=self.exposure,
                gain=self.gain,
                laser_on=laser_active,
                gain_reg="0x10",
                b07=58,
            )
            time.sleep(0.25)
            cap.read()
        self._cap = cap
        self._consec_read_fails = 0
        self.camera_state = "ready"

    def _reset_uvc_format_yuy2(self) -> None:
        """Reset RK pre-ISP to 800x600 and toggle UVC YUY2 cleanly when exiting laser/2MP mode."""
        if not self._depth_dev:
            return
        if self._dev is not None:
            self._dev.soft_reset_device(800, 600)
            time.sleep(0.08)
        cap = cv2.VideoCapture(self._depth_dev, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUY2"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
            cap.read()
            cap.release()
            time.sleep(0.15)

    def _wait_rgb_paused(self, timeout: float = 1.5) -> None:
        self._pause_rgb = True
        if self._rgb_thread is not None and self._rgb_thread.is_alive():
            self._rgb_paused_ack.wait(timeout=timeout)
            time.sleep(0.25)

    def _rgb_loop(self) -> None:
        if not self._rgb_dev:
            return

        def open_rgb():
            c = cv2.VideoCapture(self._rgb_dev, cv2.CAP_V4L2)
            if not c.isOpened():
                return None
            c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            c.set(cv2.CAP_PROP_FRAME_WIDTH, 1600)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 1200)
            self._rgb_paused_ack.clear()
            return c

        cap = open_rgb()
        fail_cnt = 0
        try:
            while not self._stop_flag:
                if not self.rgb_color or self._pause_rgb:
                    if cap is not None:
                        cap.release()
                        cap = None
                        fail_cnt = 0
                    self._rgb_paused_ack.set()
                    time.sleep(0.1)
                    continue
                self._rgb_paused_ack.clear()
                if cap is None:
                    cap = open_rgb()
                    if cap is None:
                        time.sleep(5.0)
                    continue
                ok, frame = cap.read()
                if ok and frame is not None:
                    self.latest_rgb_bgr = frame
                    fail_cnt = 0
                    time.sleep(0.2)
                else:
                    fail_cnt += 1
                    if fail_cnt >= 3:
                        cap.release()
                        cap = None
                        fail_cnt = 0
                        time.sleep(5.0)
                    else:
                        time.sleep(0.2)
        finally:
            if cap is not None:
                cap.release()

    def start(self) -> None:
        v4l = find_v4l2_devices()
        if not v4l["depth"]:
            raise RuntimeError("No MetroX DepthCam /dev/video* node found.")
        self._depth_dev = v4l["depth"][0]
        self._rgb_dev = v4l["rgb"][0] if v4l["rgb"] else None

        self._dev = MetroXDevice()
        self._dev.connect()
        self._dev.send_uvc_xu_init()
        if not self.calib_path.exists():
            self._dev.download_calibration(self.calib_path.parent)
        self._calib = parse_camparam_yaml(self.calib_path.read_text(encoding="utf-8", errors="replace"))
        self._btn_tracker.serial = getattr(self._calib, "device_id", "") or ""
        self._factory_r1_r2 = load_factory_rectify_rotations(self.calib_path.parent, self._calib)
        self._rgb_calib = load_rgb_calibration(self.calib_path.parent)
        self._dev.soft_reset_device(800, 600)
        time.sleep(0.1)
        self._apply_hardware(self.mode, self.exposure, self.gain, self.high_res)
        time.sleep(0.15)
        try:
            self._open_cap()
        except Exception:
            self._reset_uvc_format_yuy2()
            self._apply_hardware(self.mode, self.exposure, self.gain, self.high_res)
            time.sleep(0.15)
            self._open_cap()

        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._capture_thread.start()
        if self._rgb_dev and self.mode != "laser":
            time.sleep(0.1)
        if self._rgb_dev:
            self._rgb_thread = threading.Thread(target=self._rgb_loop, daemon=True)
            self._rgb_thread.start()
        threading.Thread(target=self._bt_auto_connect_worker, daemon=True).start()

    def _bt_auto_connect_worker(self) -> None:
        if self._stop_flag or self._tt_user_disconnected or self._turntable.connected:
            return
        if self._turntable.auto_connect_saved(timeout_s=10.0):
            self.tt_tilt = 0.0
            self.tt_spinning = False
            self.tt_paused_tracking = False
            self._tt_tilt_target = 0.0

    def stop(self) -> None:
        self.scanning = False
        self._stop_flag = True
        was_laser = (self.mode == "laser")
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=3.0)
        if self._rgb_thread is not None and self._rgb_thread.is_alive():
            self._rgb_thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._dev is not None:
            try:
                if was_laser:
                    self._dev.soft_reset_device(800, 600)
                self._dev.shell(preisp_cmd(0x48D, 0))
                self._dev.shell(preisp_cmd(0x484, 0))
                self._dev.shell("echo s 0xb05 0 > /dev/rk_preisp")
                self._dev.shell("echo s 0xb01 0 > /dev/rk_preisp")
            except Exception:
                pass
            if was_laser:
                self._reset_uvc_format_yuy2()
            self._dev.close()
            self._dev = None
        try:
            self._turntable.shutdown()
        except Exception:
            pass

    def bt_scan(self, timeout_s: float = 5.0) -> list[dict]:
        return self._turntable.scan_devices(timeout_s=timeout_s)

    def bt_connect(self, address: str, name: Optional[str] = None) -> bool:
        self._tt_user_disconnected = False
        ok = self._turntable.connect(address, name=name)
        if ok:
            self.tt_tilt = 0.0
            self.tt_spinning = False
            self.tt_paused_tracking = False
            self._tt_tilt_target = 0.0
        return ok

    def bt_disconnect(self) -> None:
        self._tt_user_disconnected = True
        self._tt_tilt_cancel_gen += 1
        self.tt_spinning = False
        self.tt_paused_tracking = False
        self._turntable.disconnect()

    def _smooth_tilt_to_zero(self) -> None:
        """Gently step turntable tilt back toward 0 deg at 1 deg/s so the bust cannot be knocked off."""
        gen = self._tt_tilt_cancel_gen

        def _ramp() -> None:
            while (
                not self._stop_flag
                and gen == self._tt_tilt_cancel_gen
                and self._turntable.connected
                and not self.scanning
                and not self.tt_manual
                and abs(self.tt_tilt) >= 0.5
            ):
                nxt = (
                    min(0.0, round(self.tt_tilt + 1.0, 1))
                    if self.tt_tilt < 0.0
                    else max(0.0, round(self.tt_tilt - 1.0, 1))
                )
                self._turntable.set_tilt(nxt)
                self.tt_tilt = nxt
                self._tt_tilt_target = nxt
                time.sleep(1.0)

        threading.Thread(target=_ramp, daemon=True).start()

    def configure_turntable(
        self,
        manual: Optional[bool] = None,
        speed: Optional[float] = None,
        tilt: Optional[float] = None,
        auto_tilt: Optional[bool] = None,
        action: Optional[str] = None,
    ) -> None:
        if manual is not None:
            self.tt_manual = bool(manual)
        if auto_tilt is not None:
            self.tt_auto_tilt = bool(auto_tilt)
        if not self._turntable.connected:
            return
        if speed is not None:
            sp = max(TURN_SPEED_MIN_S, min(TURN_SPEED_MAX_S, float(speed)))
            if self.tt_manual or not self.scanning:
                self._turntable.set_rotation_speed(sp)
                self.tt_speed = sp
        if tilt is not None:
            tl = max(TILT_MIN_DEG, min(TILT_MAX_DEG, float(tilt)))
            if abs(tl - self.tt_tilt) > 0.25 or action is None:
                self._tt_tilt_cancel_gen += 1
                self._turntable.set_tilt(tl)
                self.tt_tilt = tl
                self._tt_tilt_target = tl
        if action == "start":
            self._turntable.set_rotation_speed(self.tt_speed)
            self._turntable.start_rotation(3600.0)
            self.tt_spinning = True
            self.tt_paused_tracking = False
        elif action == "stop":
            self._turntable.stop_rotation()
            self.tt_spinning = False
            self.tt_paused_tracking = False
        elif action == "home_rot":
            self._turntable.home_rotation()
            self.tt_spinning = False
            self.tt_paused_tracking = False
        elif action == "home_tilt":
            self._tt_tilt_cancel_gen += 1
            self._turntable.home_tilt()
            self.tt_tilt = 0.0
            self._tt_tilt_target = 0.0

    def _turntable_auto_step(self) -> None:
        """Automated turntable control: pause & step tilt back on tracking loss, resume on recovery, adapt speed."""
        if not self._turntable.connected or self.tt_manual or self._fuser is None:
            return
        now = time.monotonic()
        ts = self._fuser.tracking_state
        missed = self._fuser.missed_streak
        eff_fps = self.scan_fps if self.scan_fps > 0.2 else self.fps

        tracking_lost = (ts in ("degraded", "lost") and missed >= 2) or ts == "lost"
        tracking_restored = ts in ("ok", "recovered") and missed == 0

        if tracking_lost or (self.tt_paused_tracking and not tracking_restored):
            was_paused = self.tt_paused_tracking
            if self.tt_spinning:
                self._turntable.stop_rotation()
                self.tt_spinning = False
            if not was_paused:
                self._turntable.stop_tilt()
                self.tt_paused_tracking = True
                self._tt_tilt_target = self.tt_tilt
                self._tt_last_tilt_recover_ts = now
            elif abs(self.tt_tilt) >= 0.5 and (now - self._tt_last_tilt_recover_ts) >= 1.0:
                next_tilt = (
                    min(0.0, round(self.tt_tilt + 1.0, 1))
                    if self.tt_tilt < 0.0
                    else max(0.0, round(self.tt_tilt - 1.0, 1))
                )
                self._turntable.set_tilt(next_tilt)
                self.tt_tilt = next_tilt
                self._tt_tilt_target = next_tilt
                self._tt_last_tilt_recover_ts = now
                self._tt_last_tilt_ts = now
            return

        if self.tt_paused_tracking and tracking_restored:
            target_s = compute_adaptive_speed(eff_fps, self.mode, self.high_res)
            self._turntable.set_rotation_speed(target_s)
            self._turntable.start_rotation(3600.0)
            self.tt_speed = target_s
            self.tt_spinning = True
            self.tt_paused_tracking = False
            self._tt_last_speed_ts = now
            self._tt_last_tilt_ts = now
            return

        if self.tt_spinning and ts in ("ok", "recovered") and (now - self._tt_last_speed_ts) >= 1.5:
            target_s = compute_adaptive_speed(eff_fps, self.mode, self.high_res)
            if abs(target_s - self.tt_speed) >= 4.0:
                self._turntable.set_rotation_speed(target_s)
                self.tt_speed = target_s
            self._tt_last_speed_ts = now

        if self.tt_auto_tilt and self.tt_spinning and ts == "ok":
            if abs(self._tt_tilt_target - self.tt_tilt) >= 0.5:
                if (now - self._tt_last_tilt_ts) >= 1.0:
                    delta = self._tt_tilt_target - self.tt_tilt
                    step = 1.0 if delta > 0.0 else -1.0
                    next_tilt = (
                        min(self._tt_tilt_target, round(self.tt_tilt + step, 1))
                        if delta > 0.0
                        else max(self._tt_tilt_target, round(self.tt_tilt + step, 1))
                    )
                    self._turntable.set_tilt(next_tilt)
                    self.tt_tilt = next_tilt
                    self._tt_last_tilt_ts = now
            elif (now - self._tt_last_tilt_ts) >= 12.0:
                self._tt_tilt_idx = (self._tt_tilt_idx + 1) % 3
                self._tt_tilt_target = (0.0, 6.0, -5.0)[self._tt_tilt_idx]
                self._tt_last_tilt_ts = now

    def _apply_hardware(self, mode: str, exposure: int, gain: int, high_res: Optional[bool] = None) -> None:
        self.mode = mode
        self.exposure = exposure
        self.gain = gain
        if high_res is not None:
            self.high_res = bool(high_res)
        w, h = (1600, 1200) if self._use_2mp() else (800, 600)
        if self._dev is not None:
            if mode == "laser":
                laser_active = self.scanning or self.manual or self._laser_warmup
                self._dev.configure_laser(
                    width=1600,
                    height=1200,
                    exposure_us=exposure,
                    gain=gain,
                    laser_on=laser_active,
                    keep_stream=True,
                    gain_reg="0x10",
                    b07=58,
                )
            else:
                self._dev.configure_full_field(width=w, height=h, exposure_us=exposure, gain=gain, projector=True)
            self.last_message = f"Configured {mode} {w}x{h} (exp={exposure}us, gain={gain})"

    def apply_config(
        self,
        mode: str,
        exposure: int,
        gain: int,
        manual: Optional[bool] = None,
        high_res: Optional[bool] = None,
        rgb_color: Optional[bool] = None,
    ) -> None:
        norm_mode, norm_hr = _normalize_mode(mode, high_res)
        with self.lock:
            self._pending_config = (norm_mode, exposure, gain, manual, norm_hr, rgb_color)
            self._config_event.clear()
        self._config_event.wait(timeout=45.0)

    def _auto_tune_exposure_gain(self, ir_left: np.ndarray, depth_u16: Optional[np.ndarray] = None) -> None:
        """Closed-loop auto exposure (0x911) and gain (0x706) when manual mode is disabled."""
        now = time.monotonic()
        if self.manual or self._dev is None or (now - self._last_auto_ts) < 0.6:
            return
        if self.mode == "laser" and not (self.scanning or self._laser_warmup):
            return
        self._last_auto_ts = now

        new_exp, new_gain = self.exposure, self.gain
        if self.mode == "laser":
            sat_ratio = float((ir_left >= 254).mean())
            level = float(np.percentile(ir_left, 99.7))
            med = float(np.median(ir_left))
            min_gain, max_gain = 3, 6
            min_exp, max_exp = 600, 1400
            sat_hi = 0.015
            med_hi = 22.0
            over_bright = sat_ratio > sat_hi or med > med_hi
            if over_bright:
                if new_gain > min_gain:
                    new_gain = max(min_gain, new_gain - 1)
                else:
                    new_exp = max(min_exp, int(new_exp * 0.85))
            elif level < 140.0 and sat_ratio < sat_hi * 0.5 and med <= 18.0:
                if new_exp < max_exp:
                    new_exp = min(max_exp, max(new_exp + 100, int(new_exp * 1.15)))
                elif new_gain < max_gain:
                    new_gain = min(max_gain, new_gain + 1)
        else:
            # Exclude dark turntable (<=40) and saturated retroreflective markers (>=250)
            sat_ratio = float((ir_left >= 250).mean())
            obj = ir_left[(ir_left > 40) & (ir_left < 250)]
            level = float(np.percentile(obj, 90)) if len(obj) > 200 else 0.0
            depth_nz = int((depth_u16 > 0).sum()) if depth_u16 is not None else 0
            # Keep white-plaster illumination strong enough for full-bust depth without saturation
            if sat_ratio > 0.045 or level > 215.0:
                if new_exp > 600:
                    new_exp = max(600, int(new_exp * 0.85))
                elif new_gain > 5:
                    new_gain = max(5, new_gain - 1)
            elif sat_ratio < 0.030 and level < 145.0:
                if new_exp < 1500:
                    new_exp = min(1500, max(new_exp + 100, int(new_exp * 1.15)))
                elif new_gain < 9:
                    new_gain = min(9, new_gain + 1)
            elif sat_ratio < 0.030 and depth_nz < 16000:
                if new_exp < 1500:
                    new_exp = min(1500, max(new_exp + 100, int(new_exp * 1.15)))
                elif new_gain < 9:
                    new_gain = min(9, new_gain + 1)

        if new_exp != self.exposure or new_gain != self.gain:
            self.exposure = new_exp
            self.gain = new_gain
            self._dev.set_exposure_gain(new_exp, new_gain)

    def list_scans(self) -> list[dict]:
        """List saved timestamped scans in out_dir, newest first."""
        scans: dict[str, dict] = {}
        for p in self.out_dir.iterdir():
            if not p.is_file():
                continue
            m = re.fullmatch(r"([0-9A-Za-z_-]+)_(cloud|mesh)\.ply", p.name)
            if not m:
                continue
            sid, kind = m.group(1), m.group(2)
            entry = scans.setdefault(sid, {"id": sid, "has_cloud": False, "has_mesh": False})
            entry[f"has_{kind}"] = True
        return [scans[k] for k in sorted(scans.keys(), reverse=True)]

    def delete_scan(self, scan_id: str) -> bool:
        """Delete both cloud and mesh PLY files for a validated scan_id."""
        if not re.fullmatch(r"[0-9A-Za-z_-]+", scan_id):
            return False
        removed = False
        for suffix in ("_cloud.ply", "_mesh.ply"):
            p = self.out_dir / f"{scan_id}{suffix}"
            if p.exists():
                p.unlink()
                removed = True
        return removed

    def _scan_worker(self) -> None:
        last_t = time.monotonic()
        last_prev_t = 0.0
        while self.scanning and not self._stop_flag:
            frame = None
            with self.lock:
                if self.mode == "laser":
                    pref = self._laser_next_bank
                    if pref == "\\":
                        if self._laser_slot_bs is not None:
                            frame = self._laser_slot_bs
                            self._laser_slot_bs = None
                            self._laser_next_bank = "/"
                        elif self._laser_slot_sl is not None:
                            frame = self._laser_slot_sl
                            self._laser_slot_sl = None
                            self._laser_next_bank = "\\"
                    else:
                        if self._laser_slot_sl is not None:
                            frame = self._laser_slot_sl
                            self._laser_slot_sl = None
                            self._laser_next_bank = "\\"
                        elif self._laser_slot_bs is not None:
                            frame = self._laser_slot_bs
                            self._laser_slot_bs = None
                            self._laser_next_bank = "/"
                    if frame is None and self._scan_frame_queue:
                        frame = self._scan_frame_queue.popleft()
                elif self._scan_frame_queue:
                    frame = self._scan_frame_queue.popleft()
            if frame is None or self._fuser is None:
                time.sleep(0.005 if self.mode == "laser" else 0.03)
                continue
            try:
                _, _, _, _, _ = self._fuser.add_frame(frame[0], frame[1], rgb_bgr=frame[2], ir_right=frame[3])
                now_w = time.monotonic()
                dt_w = max(1e-3, now_w - last_t)
                last_t = now_w
                inst_s = min(60.0, 1.0 / dt_w)
                self.scan_fps = inst_s if self.scan_fps <= 0.0 else (0.80 * self.scan_fps + 0.20 * inst_s)
                self._turntable_auto_step()
                self.captured_frames = self._fuser.frame_count
                self.accepted_frames = self._fuser.accepted_count
                self.last_points = len(self._fuser.global_pcd.points)
                if self.last_points > 0 and (not self._live_preview[0] or (now_w - last_prev_t) >= 0.6):
                    pts_np = np.asarray(self._fuser.global_pcd.points)
                    step = max(1, len(pts_np) // 12000)
                    sub_p = pts_np[::step]
                    sub_p = np.round(sub_p - sub_p.mean(axis=0), 1)
                    cols_hex: list[str] = []
                    if self._fuser.global_pcd.has_colors():
                        cols_np = (np.asarray(self._fuser.global_pcd.colors)[::step] * 255.0).clip(0, 255).astype(np.uint8)
                        cols_hex = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in cols_np.tolist()]
                    self._live_preview = (sub_p.tolist(), cols_hex)
                    last_prev_t = now_w
                self.last_message = (
                    f"Scanning ({self.mode}): {self.accepted_frames}/{self.captured_frames} frames, "
                    f"{self.last_points} pts"
                )
            except Exception as exc:
                self.last_message = f"Scan frame error: {exc}"
                traceback.print_exc(file=sys.stderr)
            if self.mode != "laser":
                time.sleep(0.03)

    def start_scan(
        self,
        mode: str,
        exposure: int,
        gain: int,
        manual: Optional[bool] = None,
        high_res: Optional[bool] = None,
        rgb_color: Optional[bool] = None,
    ) -> bool:
        norm_mode, norm_hr = _normalize_mode(mode, high_res)
        with self.lock:
            if (
                self.scanning
                or self.fusing
                or self._laser_warmup
                or self.camera_state in ("switching", "recovering", "error")
            ):
                return False
            self._laser_warmup = (norm_mode == "laser" and not bool(manual if manual is not None else self.manual))
        try:
            self.apply_config(norm_mode, exposure, gain, manual=manual, high_res=norm_hr, rgb_color=rgb_color)
            if self._calib is None:
                self.last_message = "Calibration not loaded."
                return False
            if self.mode == "laser" and not self.manual and self._dev is not None:
                self._laser_warmup = True
                self.last_message = "Auto-tuning laser exposure..."
                self._dev.set_laser_enabled(True)
                time.sleep(1.5)
        finally:
            self._laser_warmup = False
        need_laser_on = False
        with self.lock:
            self._tt_tilt_cancel_gen += 1
            self._scan_frame_queue.clear()
            self._laser_slot_bs = None
            self._laser_slot_sl = None
            self._laser_next_bank = "\\"
            self.scan_fps = 0.0
            self._current_scan_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            voxel = (0.15 if self._use_2mp() else 0.25) if self.mode == "laser" else 0.40
            rcal = self._rgb_calib if self.rgb_color else None
            self._fuser = IncrementalFuser(
                self._calib, voxel_size=voxel, remove_plane=True, mode=self.mode, rgb_calib=rcal
            )
            self.captured_frames = 0
            self.accepted_frames = 0
            self.last_points = 0
            self.last_tris = 0
            self._live_preview = ([], [])
            self.scanning = True
            need_laser_on = self.mode == "laser" and self._dev is not None
            self.last_message = f"Scanning ({self.mode}, {self._current_scan_id})..."
        if need_laser_on and self._dev is not None:
            self._dev.set_laser_enabled(True)
        if not self._turntable.connected and not self._tt_user_disconnected:
            self._turntable.auto_connect_saved(timeout_s=6.0)
        if self._turntable.connected and not self.tt_manual:
            init_fps = self.scan_fps if self.scan_fps > 0.2 else (0.0 if self.mode == "laser" else self.fps)
            init_s = compute_adaptive_speed(init_fps, self.mode, self.high_res)
            self._turntable.set_rotation_speed(init_s)
            self._turntable.start_rotation(3600.0)
            self.tt_speed = init_s
            self.tt_spinning = True
            self.tt_paused_tracking = False
            self._tt_last_speed_ts = time.monotonic()
            self._tt_last_tilt_ts = time.monotonic()
            self._tt_last_tilt_recover_ts = 0.0
            self._tt_tilt_idx = 0
            self._tt_tilt_target = self.tt_tilt
        self._scan_thread = threading.Thread(target=self._scan_worker, daemon=True)
        self._scan_thread.start()
        return True

    def stop_scan_and_fuse(self) -> None:
        need_laser_off = False
        with self.lock:
            if not self.scanning:
                return
            self.scanning = False
            need_laser_off = self.mode == "laser" and not self.manual and self._dev is not None
            fuser = self._fuser
            scan_thread = self._scan_thread
            scan_id = self._current_scan_id or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            self.fusing = True
            self.last_message = f"Finalizing {self.last_points} pts..."
        if need_laser_off and self._dev is not None:
            self._dev.set_laser_enabled(False)
        if self._turntable.connected:
            if self.tt_spinning:
                self._turntable.stop_rotation()
                self.tt_spinning = False
            self.tt_paused_tracking = False
            if not self.tt_manual and self.tt_auto_tilt and abs(self.tt_tilt) > 0.5:
                self._smooth_tilt_to_zero()

        def _fuse() -> None:
            import open3d as o3d

            try:
                if scan_thread is not None:
                    scan_thread.join(timeout=5.0)
                if fuser is None:
                    self.last_message = "No active scan."
                    return
                pcd = fuser.finalize()
                if len(pcd.points) == 0:
                    self.last_message = "No 3D points captured."
                    return
                cloud_p = self.out_dir / f"{scan_id}_cloud.ply"
                o3d.io.write_point_cloud(str(cloud_p), pcd)
                self.last_points = len(pcd.points)
                pts_fin = np.asarray(pcd.points)
                step_fin = max(1, len(pts_fin) // 12000)
                sub_fin = np.round(pts_fin[::step_fin] - pts_fin[::step_fin].mean(axis=0), 1)
                cols_fin: list[str] = []
                if pcd.has_colors():
                    c_fin = (np.asarray(pcd.colors)[::step_fin] * 255.0).clip(0, 255).astype(np.uint8)
                    cols_fin = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in c_fin.tolist()]
                self._live_preview = (sub_fin.tolist(), cols_fin)
                if len(pcd.points) >= 500:
                    tsdf_mesh = getattr(fuser, "last_tsdf_mesh", None)
                    if fuser.mode != "laser" and tsdf_mesh is not None and len(tsdf_mesh.triangles) >= 500:
                        mesh = tsdf_mesh
                    elif fuser.mode == "laser":
                        p_depth = 10 if self._use_2mp() else 9
                        s_iters = 3
                        mesh = build_poisson_mesh(
                            pcd, depth=p_depth, density_quantile=0.002, max_dist_mm=5.5, smooth_iters=s_iters
                        )
                    else:
                        mesh = build_poisson_mesh(pcd, depth=9)
                    o3d.io.write_triangle_mesh(str(self.out_dir / f"{scan_id}_mesh.ply"), mesh)
                    self.last_tris = len(mesh.triangles)
                self.last_message = f"Saved {scan_id}: {self.last_points} pts, {self.last_tris} tris"
            except Exception as exc:
                self.last_message = f"Fuse error: {exc}"
            finally:
                self.fusing = False

        threading.Thread(target=_fuse, daemon=True).start()

    def _perform_reset(self) -> bool:
        """Execute soft recovery, escalating to USB reset or scanner reboot on UVC EP0 wedge."""
        if self._recovering or self._dev is None:
            return False
        self._recovering = True
        self.camera_state = "recovering"
        self.last_message = "Recovering camera stream..."
        try:
            self._wait_rgb_paused()
            if self._cap is not None:
                self._cap.release()
                self._cap = None
                time.sleep(0.15)
            self._scan_frame_queue.clear()
            self._laser_slot_bs = None
            self._laser_slot_sl = None
            try:
                if self.mode == "laser":
                    self._reset_uvc_format_yuy2()
                self._apply_hardware(self.mode, self.exposure, self.gain, high_res=self.high_res)
                time.sleep(0.15)
                self._open_cap()
            except Exception as soft_exc:
                self.last_message = f"Soft recovery failed ({soft_exc}); resetting USB..."
                did_reboot = False
                ok_hard = self._dev.hard_reset_usb(use_reboot=False)
                if not ok_hard:
                    self.last_message = "USB reset did not restore stream; rebooting scanner..."
                    ok_hard = self._dev.hard_reset_usb(use_reboot=True)
                    did_reboot = bool(ok_hard)
                else:
                    v4l = find_v4l2_devices()
                    if v4l.get("depth"):
                        self._depth_dev = v4l["depth"][0]
                        self._rgb_dev = v4l["rgb"][0] if v4l.get("rgb") else None
                        try:
                            self._apply_hardware(self.mode, self.exposure, self.gain, high_res=self.high_res)
                            time.sleep(0.15)
                            self._open_cap()
                            ok_hard = True
                        except Exception:
                            ok_hard = self._dev.hard_reset_usb(use_reboot=True)
                            did_reboot = bool(ok_hard)
                if not ok_hard:
                    raise RuntimeError("Scanner recovery failed after reboot")
                if did_reboot:
                    self._btn_tracker.reset()
                v4l = find_v4l2_devices()
                if not v4l.get("depth"):
                    raise RuntimeError("No DepthCam /dev/video* node after recovery")
                self._depth_dev = v4l["depth"][0]
                self._rgb_dev = v4l["rgb"][0] if v4l.get("rgb") else None
                if self._cap is None:
                    self._apply_hardware(self.mode, self.exposure, self.gain, high_res=self.high_res)
                    time.sleep(0.15)
                    self._open_cap()
            time.sleep(0.1)
            self._pause_rgb = (self.mode == "laser")
            self._consec_read_fails = 0
            self.camera_state = "ready"
            res_lbl = "1600x1200" if self._use_2mp() else "800x600"
            self.last_message = f"Camera ready ({self.mode} {res_lbl})"
            return True
        except Exception as exc:
            self.camera_state = "error"
            self.last_message = f"Camera recovery error: {exc}"
            return False
        finally:
            self._recovering = False

    def recover_camera(self, timeout: float = 40.0) -> bool:
        """Trigger a safe recovery of pre-ISP and V4L2 without wedging the stream."""
        with self.lock:
            if self.scanning or self.fusing:
                self.last_message = "Cannot reset camera while scan/fusion is active."
                return False
            self._reset_event.clear()
            self._pending_reset = True
        return self._reset_event.wait(timeout=timeout)

    def _handle_hardware_button(self, btn: str) -> None:
        """Dispatch a physical scanner button press ('plus', 'minus', 'menu', 'play')."""
        if btn in ("plus", "minus"):
            need_laser_on = False
            with self.lock:
                if self.fusing or self.camera_state in ("switching", "recovering", "error"):
                    return
                was_manual = self.manual
                self.manual = True
                if btn == "plus":
                    new_exp = min(3000, (int(self.exposure) // 50) * 50 + 100)
                else:
                    new_exp = max(100, ((int(self.exposure) + 49) // 50) * 50 - 100)
                self.exposure = new_exp
                gain_now = self.gain
                need_laser_on = (
                    self.mode == "laser"
                    and not was_manual
                    and not self.scanning
                    and not self._laser_warmup
                )
                self.hw_button_seq += 1
                self.last_hw_button = btn
                sym = "+" if btn == "plus" else "-"
                self.last_message = f"Button {sym}: manual exposure {new_exp}us (gain={gain_now})"
            if self._dev is not None:
                if need_laser_on:
                    self._dev.set_laser_enabled(True)
                self._dev.set_exposure_gain(new_exp, gain_now)
            return

        if btn == "menu":
            laser_toggle = False
            with self.lock:
                if self.fusing or self.camera_state in ("switching", "recovering", "error"):
                    return
                self.manual = not self.manual
                is_manual = self.manual
                laser_toggle = (self.mode == "laser" and not self.scanning and not self._laser_warmup)
                self.hw_button_seq += 1
                self.last_hw_button = "menu"
                self.last_message = f"Button M: {'manual' if is_manual else 'auto'} exposure"
            if self._dev is not None and laser_toggle:
                self._dev.set_laser_enabled(is_manual)
            return

        if btn == "play":
            now = time.monotonic()
            with self.lock:
                if (
                    (now - self._last_play_btn_ts) < 0.5
                    or self.fusing
                    or self._laser_warmup
                    or self.camera_state in ("switching", "recovering", "error")
                    or self._play_toggle_busy
                ):
                    return
                self._last_play_btn_ts = now
                self._play_toggle_busy = True
                do_stop = self.scanning
                snap = (self.mode, self.exposure, self.gain, self.manual, self.high_res, self.rgb_color)
                self.hw_button_seq += 1
                self.last_hw_button = "play"
                self.last_message = "Button Play: stopping scan..." if do_stop else "Button Play: starting scan..."

            def _toggle() -> None:
                try:
                    if do_stop:
                        self.stop_scan_and_fuse()
                    else:
                        self.start_scan(snap[0], snap[1], snap[2], manual=snap[3], high_res=snap[4], rgb_color=snap[5])
                finally:
                    with self.lock:
                        self._play_toggle_busy = False

            threading.Thread(target=_toggle, daemon=True).start()

    def _capture_loop(self) -> None:
        while not self._stop_flag:
            do_reset = False
            pending = None
            with self.lock:
                if self._pending_reset:
                    do_reset = True
                    self._pending_reset = False
                elif self._pending_config is not None:
                    pending = self._pending_config
                    self._pending_config = None
            if do_reset:
                try:
                    self._perform_reset()
                finally:
                    self._reset_event.set()
                continue
            if pending is not None:
                prev_mode = self.mode
                prev_hr = self.high_res
                prev_2mp = self._use_2mp()
                if pending[3] is not None:
                    self.manual = bool(pending[3])
                if pending[5] is not None and not (self.scanning or self.fusing):
                    self.rgb_color = bool(pending[5])
                new_mode = prev_mode if (self.scanning or self.fusing) else pending[0]
                new_hr = prev_hr if (self.scanning or self.fusing) else (bool(pending[4]) if pending[4] is not None else self.high_res)
                new_2mp = bool(new_hr and new_mode == "laser")
                if new_mode == prev_mode and self._cap is not None and self._dev is not None and (new_mode == "laser" or new_2mp == prev_2mp):
                    try:
                        if new_mode == "laser" and new_2mp != prev_2mp:
                            self.high_res = bool(new_hr)
                            with self.lock:
                                self._scan_frame_queue.clear()
                                self._laser_slot_bs = None
                                self._laser_slot_sl = None
                            if not self.manual:
                                self.exposure, self.gain = 1100, 5
                                self._dev.set_exposure_gain(self.exposure, self.gain)
                        if self.mode == "laser":
                            self._dev.set_laser_enabled(self.scanning or self.manual or self._laser_warmup)
                        if self.manual:
                            self.exposure = pending[1]
                            self.gain = pending[2]
                            self._dev.set_exposure_gain(pending[1], pending[2])
                        res_lbl = "1600x1200" if self._use_2mp() else "800x600"
                        self.last_message = (
                            f"Updated {self.mode} {res_lbl} ({'manual' if self.manual else 'auto'}, "
                            f"exp={self.exposure}us, gain={self.gain})"
                        )
                    except Exception as exc:
                        self.last_message = f"Config update failed: {exc}"
                    finally:
                        self._pause_rgb = (self.mode == "laser")
                        self._config_event.set()
                elif not (self.scanning or self.fusing):
                    self.camera_state = "switching"
                    self.last_message = f"Switching to {new_mode} {'1600x1200' if new_2mp else '800x600'}..."
                    self._wait_rgb_paused()
                    if self._cap is not None:
                        self._cap.release()
                        self._cap = None
                        time.sleep(0.15)
                    self._scan_frame_queue.clear()
                    self._laser_slot_bs = None
                    self._laser_slot_sl = None
                    try:
                        if prev_mode == "laser":
                            self._reset_uvc_format_yuy2()
                        mode_changed = (new_mode != prev_mode) or (new_2mp != prev_2mp)
                        if not self.manual and mode_changed:
                            if new_mode == "laser":
                                exp_use, gain_use = 1100, 5
                            else:
                                exp_use, gain_use = 1350, 8
                        else:
                            exp_use, gain_use = pending[1], pending[2]
                        self._apply_hardware(new_mode, exp_use, gain_use, high_res=new_hr)
                        time.sleep(0.15)
                        self._open_cap()
                        time.sleep(0.1)
                        self._pause_rgb = (self.mode == "laser")
                        self.camera_state = "ready"
                    except Exception as exc:
                        self.camera_state = "error"
                        self.last_message = f"Mode switch error ({exc}); recovering..."
                        self._perform_reset()
                    finally:
                        self._config_event.set()
                else:
                    self._config_event.set()
            if self._cap is None:
                time.sleep(0.05)
                continue
            try:
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    self._consec_read_fails += 1
                    if self._consec_read_fails >= 5:
                        self.last_message = "Camera V4L2 read stalled; auto-recovering..."
                        self._perform_reset()
                    else:
                        time.sleep(0.05)
                    continue
                self._consec_read_fails = 0
                now_f = time.monotonic()
                if self._last_frame_ts > 0.0:
                    dt_f = max(1e-3, now_f - self._last_frame_ts)
                    inst_fps = min(120.0, 1.0 / dt_f)
                    self.fps = inst_fps if self.fps <= 0.0 else (0.85 * self.fps + 0.15 * inst_fps)
                self._last_frame_ts = now_f
                if self.mode == "laser":
                    raw_w, raw_h = 1600, 1200
                    plane = raw_w * raw_h
                    raw_u8 = np.asarray(frame).view(np.uint8).reshape(-1)
                    if len(raw_u8) < plane * 2:
                        continue
                    btn_state = parse_frame_button_header(raw_u8[:16].tobytes())
                    raw_l = raw_u8[:plane].reshape(raw_h, raw_w)
                    if btn_state is not None:
                        raw_l = raw_l.copy()
                        raw_l[0, :24] = 0
                    raw_r = raw_u8[plane : plane * 2].reshape(raw_h, raw_w)
                    sw = 1600 if self._use_2mp() else 800
                    sh = 1200 if self._use_2mp() else 600
                    if self._calib is not None:
                        ir_left, ir_right = rectify_laser_pair(
                            raw_l, raw_r, self._calib, out_w=sw, out_h=sh, r1_r2=self._factory_r1_r2
                        )
                    elif sw != raw_w:
                        ir_left = cv2.resize(raw_l, (sw, sh), interpolation=cv2.INTER_AREA)
                        ir_right = cv2.resize(raw_r, (sw, sh), interpolation=cv2.INTER_AREA)
                    else:
                        ir_left = raw_l.copy()
                        ir_right = raw_r.copy()
                    depth_u16 = None
                    bank = classify_laser_bank(ir_left)
                    btn_evt = self._btn_tracker.update(btn_state)
                    if btn_evt:
                        self._handle_hardware_button(btn_evt)
                    self._auto_tune_exposure_gain(ir_left, None)
                    with self.lock:
                        if self.scanning:
                            rgb_snap = self.latest_rgb_bgr.copy() if (self.rgb_color and self.latest_rgb_bgr is not None) else None
                            item = (ir_left, ir_right, rgb_snap, None)
                            if bank == "\\":
                                self._laser_slot_bs = item
                            elif bank == "/":
                                self._laser_slot_sl = item
                            else:
                                self._scan_frame_queue.append(item)
                else:
                    sw, sh = 800, 600
                    plane = sw * sh
                    arr = np.asarray(frame)
                    if arr.dtype != np.uint16 or arr.shape != (sh * 2, sw):
                        arr = arr.view(np.uint16).reshape(sh * 2, sw)
                    depth_u16 = arr[:sh].copy()
                    btn_state = parse_frame_button_header(depth_u16[0, :8].view(np.uint8).tobytes())
                    if btn_state is not None:
                        depth_u16[0, :50] = 0
                    raw_u8 = arr[sh : sh * 2].view(np.uint8).reshape(-1)
                    ir_left = raw_u8[:plane].reshape(sh, sw).copy()
                    ir_right = raw_u8[plane : plane * 2].reshape(sh, sw).copy()
                    bank = ""
                    btn_evt = self._btn_tracker.update(btn_state)
                    if btn_evt:
                        self._handle_hardware_button(btn_evt)
                    self._auto_tune_exposure_gain(ir_left, depth_u16)
                    with self.lock:
                        if self.scanning:
                            rgb_snap = self.latest_rgb_bgr.copy() if (self.rgb_color and self.latest_rgb_bgr is not None) else None
                            self._scan_frame_queue.append((depth_u16, ir_left, rgb_snap, ir_right))

                self._preview_tick += 1

                need_preview = (
                    (not self.scanning)
                    or (self.mode != "laser")
                    or (self.latest_jpeg is None)
                    or ((now_f - self._last_preview_ts) >= 0.065)
                    or ((now_f - self._last_preview_ts) >= 0.045 and bank in ("\\", "/") and bank != self._last_preview_bank)
                )
                if need_preview:
                    # Build side-by-side preview scaled to 800x600 per pane
                    l_bgr = cv2.cvtColor(ir_left, cv2.COLOR_GRAY2BGR)
                    if self.mode == "laser":
                        r_pane = cv2.cvtColor(ir_right, cv2.COLOR_GRAY2BGR)
                        l_label = f"IR Left [{bank}]" if bank else "IR Left"
                        r_label = "IR Right (Stereo Laser)"
                    else:
                        d_u8 = (depth_u16.astype(np.float32) * (255.0 / max(float(depth_u16.max()), 1.0))).clip(0, 255).astype(np.uint8)
                        r_pane = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
                        l_label = "IR Left"
                        r_label = "Onboard Depth"
                    if sw != 800:
                        l_bgr = cv2.resize(l_bgr, (800, 600))
                        r_pane = cv2.resize(r_pane, (800, 600))
                    cv2.putText(l_bgr, l_label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 220, 255), 2)
                    cv2.putText(r_pane, r_label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 220, 255), 2)
                    preview = np.hstack((l_bgr, r_pane))
                    ok_j, jpg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
                    if ok_j:
                        self._last_preview_ts = now_f
                        self._last_preview_bank = bank
                        with self._jpeg_cond:
                            self.latest_jpeg = jpg.tobytes()
                            self._jpeg_seq += 1
                            self._jpeg_cond.notify_all()
            except Exception:
                time.sleep(0.05)
                continue


def serve_ui(host: str = "0.0.0.0", port: int = 8080, out_dir: str = "scan_out") -> None:
    """Start the MetroX Web UI server."""
    session = ScannerSession(out_dir=out_dir, turntable_config_path=Path.home() / ".turntable.json")
    session.start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_: object) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/status":
                state = (
                    "fusing" if session.fusing
                    else (
                        "scanning" if session.scanning
                        else (
                            "tuning" if session._laser_warmup
                            else (session.camera_state if session.camera_state != "ready" else "idle")
                        )
                    )
                )
                fuser = session._fuser
                kept_pct = (
                    round(100.0 * session.accepted_frames / max(1, session.captured_frames), 1)
                    if session.captured_frames > 0
                    else 100.0
                )
                data = json.dumps({
                    "state": state,
                    "mode": session.mode,
                    "mode_key": _mode_key(session.mode, session.high_res),
                    "high_res": session.high_res,
                    "rgb_color": session.rgb_color,
                    "manual": session.manual,
                    "exposure_us": session.exposure,
                    "gain": session.gain,
                    "hw_button_seq": session.hw_button_seq,
                    "last_hw_button": session.last_hw_button,
                    "scanning": session.scanning,
                    "fusing": session.fusing,
                    "camera_state": session.camera_state,
                    "fps": round(session.fps, 1),
                    "scan_fps": round(session.scan_fps, 1),
                    "laser_banks": dict(getattr(fuser, "laser_bank_counts", {})) if fuser else {},
                    "captured_frames": session.captured_frames,
                    "accepted_frames": session.accepted_frames,
                    "kept_pct": kept_pct,
                    "last_points": session.last_points,
                    "last_tris": session.last_tris,
                    "tracking_state": getattr(fuser, "tracking_state", "idle") if fuser else "idle",
                    "tracking_warning": getattr(fuser, "tracking_warning", "") if fuser else "",
                    "missed_streak": int(getattr(fuser, "missed_streak", 0)) if fuser else 0,
                    "recovery_count": int(getattr(fuser, "recovery_count", 0)) if fuser else 0,
                    "last_fitness": round(float(getattr(fuser, "last_fitness", 0.0)), 3) if fuser else 0.0,
                    "last_rmse": round(float(getattr(fuser, "last_rmse", 0.0)), 3) if fuser else 0.0,
                    "last_markers": int(getattr(fuser, "last_markers_count", 0)) if fuser else 0,
                    "tt_connected": session._turntable.connected,
                    "tt_address": session._turntable.address,
                    "tt_name": session._turntable.name,
                    "tt_status": session._turntable.last_status,
                    "tt_manual": session.tt_manual,
                    "tt_auto_tilt": session.tt_auto_tilt,
                    "tt_speed": round(session.tt_speed, 1),
                    "tt_tilt": round(session.tt_tilt, 1),
                    "tt_spinning": session.tt_spinning,
                    "tt_paused_tracking": session.tt_paused_tracking,
                    "message": session.last_message,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/api/preview3d":
                pts_l, cols_l = session._live_preview
                data = json.dumps({"pts": pts_l, "cols": cols_l, "total": session.last_points}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/api/bluetooth/devices":
                data = json.dumps({
                    "connected": session._turntable.connected,
                    "address": session._turntable.address,
                    "name": session._turntable.name,
                    "devices": session._turntable.last_devices,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/api/scans":
                data = json.dumps(session.list_scans()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)
            elif self.path.startswith("/api/scans/"):
                parts = self.path.strip("/").split("/")
                if len(parts) == 4 and parts[3] in ("cloud", "mesh") and re.fullmatch(r"[0-9A-Za-z_-]+", parts[2]):
                    fname = f"{parts[2]}_{parts[3]}.ply"
                    fpath = session.out_dir / fname
                    if not fpath.exists():
                        self.send_error(404, f"{fname} not found")
                        return
                    blob = fpath.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                    self.send_header("Content-Length", str(len(blob)))
                    self.end_headers()
                    self.wfile.write(blob)
                else:
                    self.send_error(404)
            elif self.path.startswith("/api/download/"):
                kind = self.path.rsplit("/", 1)[-1]
                fname = "scan_mesh.ply" if kind == "mesh" else "scan_cloud.ply"
                fpath = session.out_dir / fname
                if not fpath.exists():
                    self.send_error(404, f"{fname} not generated yet")
                    return
                blob = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
            elif self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.end_headers()
                try:
                    last_seq = -1
                    while True:
                        with session._jpeg_cond:
                            if session._jpeg_seq == last_seq:
                                session._jpeg_cond.wait(timeout=0.15)
                            jpg = session.latest_jpeg
                            last_seq = session._jpeg_seq
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                        else:
                            time.sleep(0.05)
                except Exception:
                    pass
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8") or "{}")
            if self.path == "/api/config":
                if session.scanning or session.fusing or session.camera_state in ("switching", "recovering"):
                    self.send_response(409)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok":false,"error":"Cannot change settings while scan/fuse/switch is active."}')
                    return
                m, hr = _normalize_mode(payload.get("mode", session.mode), payload.get("high_res"))
                session.apply_config(
                    m,
                    int(payload.get("exposure", session.exposure)),
                    int(payload.get("gain", session.gain)),
                    manual=payload.get("manual"),
                    high_res=hr,
                    rgb_color=payload.get("rgb_color"),
                )
            elif self.path == "/api/scan/start":
                m, hr = _normalize_mode(payload.get("mode", session.mode), payload.get("high_res"))
                started = session.start_scan(
                    m,
                    int(payload.get("exposure", session.exposure)),
                    int(payload.get("gain", session.gain)),
                    manual=payload.get("manual"),
                    high_res=hr,
                    rgb_color=payload.get("rgb_color"),
                )
                if not started:
                    self.send_response(409)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok":false,"error":"Scan, fuse, or camera transition in progress."}')
                    return
            elif self.path == "/api/camera/reset":
                ok = session.recover_camera()
                self.send_response(200 if ok else 409)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(
                    json.dumps(
                        {"ok": ok, "camera_state": session.camera_state, "message": session.last_message}
                    ).encode("utf-8")
                )
                return
            elif self.path == "/api/scan/stop":
                session.stop_scan_and_fuse()
            elif self.path == "/api/scans/delete":
                session.delete_scan(str(payload.get("id", "")))
            elif self.path == "/api/bluetooth/scan":
                try:
                    devs = session.bt_scan(timeout_s=float(payload.get("timeout", 5.0)))
                    body = json.dumps({"ok": True, "devices": devs}).encode("utf-8")
                    self.send_response(200)
                except Exception as exc:
                    body = json.dumps({"ok": False, "error": str(exc), "devices": []}).encode("utf-8")
                    self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            elif self.path == "/api/bluetooth/connect":
                try:
                    ok = session.bt_connect(str(payload.get("address", "")), payload.get("name"))
                    body = json.dumps({"ok": ok, "status": session._turntable.last_status}).encode("utf-8")
                    self.send_response(200 if ok else 500)
                except Exception as exc:
                    body = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                    self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            elif self.path == "/api/bluetooth/disconnect":
                session.bt_disconnect()
            elif self.path == "/api/turntable/config":
                session.configure_turntable(
                    manual=payload.get("manual"),
                    speed=payload.get("speed"),
                    tilt=payload.get("tilt"),
                    auto_tilt=payload.get("auto_tilt"),
                    action=payload.get("action"),
                )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

    httpd = ThreadingHTTPServer((host, port), Handler)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    print(f"MetroX Web UI listening on http://{host}:{port}")
    try:
        httpd.serve_forever()
    finally:
        session.stop()
        httpd.server_close()
