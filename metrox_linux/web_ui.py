"""Lightweight local Web UI ('metrox ui') for live preview, mode switching, and Start/Stop scanning."""

from __future__ import annotations

import json
import re
import signal
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .calibration import RgbCalibration, load_rgb_calibration, parse_camparam_yaml
from .device import MetroXDevice, find_v4l2_devices, preisp_cmd
from .scanner import IncrementalFuser, build_poisson_mesh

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
  .state-tuning { background: rgba(31, 111, 235, 0.22); border-color: #388bfd; color: #79c0ff; }
  .btn-start { background: #238636; border-color: #2ea043; }
  .btn-stop { background: #da3633; border-color: #f85149; }
  .btn-sec { background: #1f6feb; border-color: #388bfd; }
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
      <select id="mode">
        <option value="full-field">Full-Field (Structured Light)</option>
        <option value="laser">Blue Laser (Parallel Lines)</option>
      </select>
      <label class="check-row"><input id="highRes" type="checkbox" onchange="applyConfig()"> 2MP High-Res (1600x1200, Laser)</label>
      <label class="check-row"><input id="rgbColor" type="checkbox" checked onchange="applyConfig()"> RGB Color Mapping</label>
      <label class="check-row"><input id="manual" type="checkbox" onchange="applyConfig()"> Manual Exposure &amp; Gain</label>
      <label>Exposure (us): <span id="expVal">1000</span></label>
      <input id="exposure" type="range" min="100" max="3000" step="50" value="1000" disabled
             oninput="expVal.textContent=this.value">
      <label>Gain: <span id="gainVal">5</span></label>
      <input id="gain" type="range" min="1" max="15" step="1" value="5" disabled
             oninput="gainVal.textContent=this.value">
      <div class="row">
        <button id="btnApply" class="btn-sec" onclick="applyConfig()">Apply Settings</button>
      </div>
      <div class="row">
        <button id="btnStart" class="btn-start" onclick="startScan()">Start Scan</button>
        <button id="btnStop" class="btn-stop" onclick="stopScan()" disabled>Stop &amp; Fuse</button>
      </div>
      <div id="stateBanner" class="state-banner">Status: Waiting (Idle)</div>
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
const elHighRes = document.getElementById('highRes');
const elRgbColor = document.getElementById('rgbColor');
const elManual = document.getElementById('manual');
const elExp = document.getElementById('exposure');
const elGain = document.getElementById('gain');
const elExpVal = document.getElementById('expVal');
const elGainVal = document.getElementById('gainVal');
const elHistory = document.getElementById('history');
const elStatus = document.getElementById('status');
const elBtnApply = document.getElementById('btnApply');
const elBtnStart = document.getElementById('btnStart');
const elBtnStop = document.getElementById('btnStop');
const elStateBanner = document.getElementById('stateBanner');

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
  post('/api/config', { mode: elMode.value, high_res: elHighRes.checked, rgb_color: elRgbColor.checked, manual: elManual.checked, exposure: +elExp.value, gain: +elGain.value });
}
async function startScan() {
  elBtnStart.disabled = true;
  await post('/api/scan/start', { mode: elMode.value, high_res: elHighRes.checked, rgb_color: elRgbColor.checked, manual: elManual.checked, exposure: +elExp.value, gain: +elGain.value });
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
    if (document.activeElement !== elMode || busy) elMode.value = s.mode;
    elMode.disabled = busy;
    elHighRes.disabled = busy;
    elRgbColor.disabled = busy;
    elManual.disabled = busy;
    elBtnApply.disabled = busy;
    elBtnStart.disabled = busy;
    elBtnStop.disabled = !s.scanning;
    elManual.checked = !!s.manual;
    elHighRes.checked = !!s.high_res;
    elRgbColor.checked = !!s.rgb_color;
    syncSliderLock(busy);
    elStateBanner.className = 'state-banner' + (st === 'scanning' ? ' state-scanning' : (st === 'fusing' ? ' state-fusing' : (st === 'tuning' ? ' state-tuning' : '')));
    elStateBanner.textContent = st === 'scanning'
      ? `Status: Scanning (${s.accepted_frames}/${s.captured_frames} frames, ${s.last_points} pts)`
      : (st === 'fusing' ? 'Status: Fusing & Saving Mesh...' : (st === 'tuning' ? 'Status: Auto-tuning Laser...' : 'Status: Waiting (Idle)'));
    if (!s.manual) {
      elExp.value = s.exposure_us;
      elExpVal.textContent = s.exposure_us;
      elGain.value = s.gain;
      elGainVal.textContent = s.gain;
    }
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

    def __init__(self, out_dir: str = "scan_out", calib_path: str = "calib/camparam.yaml") -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.calib_path = Path(calib_path)
        self.lock = threading.Lock()
        self.mode = "full-field"
        self.high_res = False
        self.rgb_color = True
        self.manual = False
        self.exposure = 1200
        self.gain = 6
        self.scanning = False
        self.fusing = False
        self.captured_frames = 0
        self.accepted_frames = 0
        self.last_message = "Ready"
        self.last_points = 0
        self.last_tris = 0
        self.latest_jpeg: Optional[bytes] = None
        self.latest_rgb_bgr: Optional[np.ndarray] = None
        self._live_preview: tuple[list, list] = ([], [])
        self._pause_rgb = False
        self._laser_warmup = False
        self._stop_flag = False
        self._pending_config: Optional[tuple] = None
        self._config_event = threading.Event()
        self._latest_scan_frame: Optional[tuple] = None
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
        self._rgb_calib: Optional[RgbCalibration] = None

    def _use_2mp(self) -> bool:
        return self.high_res and self.mode == "laser"

    def _open_cap(self) -> None:
        if not self._depth_dev:
            return
        w = 1600 if self._use_2mp() else 800
        h = 2400 if self._use_2mp() else 1200
        cap = cv2.VideoCapture(self._depth_dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open {self._depth_dev}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"Y16 "))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        for _ in range(1):
            cap.read()
        self._cap = cap

    def _reset_uvc_format_yuy2(self) -> None:
        """Toggle UVC to YUY2 and grab one frame so the ISP exits laser mode (0x3001 7)."""
        if not self._depth_dev:
            return
        cap = cv2.VideoCapture(self._depth_dev, cv2.CAP_V4L2)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"YUY2"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 600)
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
            cap.read()
            cap.release()
            time.sleep(0.05)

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
                    time.sleep(0.25)
                    continue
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
        self._rgb_calib = load_rgb_calibration(self.calib_path.parent)
        if self.mode != "laser":
            self._reset_uvc_format_yuy2()
        self._apply_hardware(self.mode, self.exposure, self.gain, self.high_res)
        self._open_cap()

        self._capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._capture_thread.start()
        if self._rgb_dev:
            threading.Thread(target=self._rgb_loop, daemon=True).start()

    def stop(self) -> None:
        self._stop_flag = True
        was_2mp = self._use_2mp()
        if self._capture_thread is not None and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=2.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if self._dev is not None:
            try:
                if was_2mp:
                    self._dev.shell(preisp_cmd(0x702, 800, 600, target="/dev/rk_preisp_1"))
                    self._dev.shell(preisp_cmd(0x702, 800, 600, target="/dev/rk_preisp_2"))
                self._dev.shell("echo s 0xb05 0 > /dev/rk_preisp")
                self._dev.shell("echo s 0xb01 0 > /dev/rk_preisp")
            except Exception:
                pass
            self._dev.close()
        if was_2mp:
            self._reset_uvc_format_yuy2()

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
                self._dev.configure_laser(width=w, height=h, exposure_us=exposure, gain=gain, laser_on=laser_active)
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
        with self.lock:
            self._pending_config = (mode, exposure, gain, manual, high_res, rgb_color)
            self._config_event.clear()
        self._config_event.wait(timeout=20.0)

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
            if self._use_2mp():
                min_gain, max_gain = 6, 8
                min_exp, max_exp = 1600, 2400
                sat_hi = 0.06
            else:
                min_gain, max_gain = 5, 7
                min_exp, max_exp = 1000, 1800
                sat_hi = 0.025
            if sat_ratio > sat_hi:
                if new_gain > min_gain:
                    new_gain = max(min_gain, new_gain - 1)
                else:
                    new_exp = max(min_exp, int(new_exp * 0.85))
            elif level < 140.0 and sat_ratio < sat_hi * 0.5:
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
            # Keep gain >= 5 so the onboard structured-light decoder retains full depth density;
            # adjust exposure first for IR brightness and raise gain when brightness is OK but depth is sparse.
            if sat_ratio > 0.04 or level > 195.0:
                if new_exp > 600:
                    new_exp = max(600, int(new_exp * 0.85))
                elif new_gain > 5:
                    new_gain = max(5, new_gain - 1)
            elif sat_ratio < 0.02 and level < 135.0:
                if new_exp < 1800:
                    new_exp = min(1800, max(new_exp + 150, int(new_exp * 1.15)))
                elif new_gain < 8:
                    new_gain = min(8, new_gain + 1)
            elif sat_ratio < 0.02 and depth_nz < 15000 and new_gain < 8:
                new_gain = min(8, new_gain + 1)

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
        while self.scanning and not self._stop_flag:
            frame = None
            with self.lock:
                if self._latest_scan_frame is not None:
                    frame = self._latest_scan_frame
                    self._latest_scan_frame = None
            if frame is None or self._fuser is None:
                time.sleep(0.005 if self.mode == "laser" else 0.03)
                continue
            _, _, _, _, _ = self._fuser.add_frame(frame[0], frame[1], rgb_bgr=frame[2])
            self.captured_frames = self._fuser.frame_count
            self.accepted_frames = self._fuser.accepted_count
            self.last_points = len(self._fuser.global_pcd.points)
            if self.last_points > 0:
                pts_np = np.asarray(self._fuser.global_pcd.points)
                step = max(1, len(pts_np) // 12000)
                sub_p = pts_np[::step]
                sub_p = np.round(sub_p - sub_p.mean(axis=0), 1)
                cols_hex: list[str] = []
                if self._fuser.global_pcd.has_colors():
                    cols_np = (np.asarray(self._fuser.global_pcd.colors)[::step] * 255.0).clip(0, 255).astype(np.uint8)
                    cols_hex = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in cols_np.tolist()]
                self._live_preview = (sub_p.tolist(), cols_hex)
            self.last_message = (
                f"Scanning ({self.mode}): {self.accepted_frames}/{self.captured_frames} frames, "
                f"{self.last_points} pts"
            )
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
        with self.lock:
            if self.scanning or self.fusing or self._laser_warmup:
                return False
            self._laser_warmup = (mode == "laser" and not bool(manual if manual is not None else self.manual))
        try:
            self.apply_config(mode, exposure, gain, manual=manual, high_res=high_res, rgb_color=rgb_color)
            if self._calib is None:
                self.last_message = "Calibration not loaded."
                return False
            if self.mode == "laser" and not self.manual and self._dev is not None:
                self._laser_warmup = True
                self.last_message = "Auto-tuning laser exposure..."
                self._dev.shell(preisp_cmd(0xB01, 1))
                time.sleep(1.5)
        finally:
            self._laser_warmup = False
        with self.lock:
            self._latest_scan_frame = None
            self._current_scan_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            voxel = (0.12 if self._use_2mp() else 0.25) if self.mode == "laser" else (0.25 if self._use_2mp() else 0.5)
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
            if self.mode == "laser" and self._dev is not None:
                self._dev.shell(preisp_cmd(0xB01, 1))
            self.last_message = f"Scanning ({self.mode}, {self._current_scan_id})..."
        self._scan_thread = threading.Thread(target=self._scan_worker, daemon=True)
        self._scan_thread.start()
        return True

    def stop_scan_and_fuse(self) -> None:
        with self.lock:
            if not self.scanning:
                return
            self.scanning = False
            if self.mode == "laser" and not self.manual and self._dev is not None:
                self._dev.shell(preisp_cmd(0xB01, 0))
            fuser = self._fuser
            scan_thread = self._scan_thread
            scan_id = self._current_scan_id or datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
            self.fusing = True
            self.last_message = f"Finalizing {self.last_points} pts..."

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
                    if fuser.mode == "laser":
                        p_depth = 9 if self._use_2mp() else 8
                        s_iters = 6 if self._use_2mp() else 10
                        mesh = build_poisson_mesh(
                            pcd, depth=p_depth, density_quantile=0.005, max_dist_mm=4.0, smooth_iters=s_iters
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

    def _capture_loop(self) -> None:
        while not self._stop_flag:
            pending = None
            with self.lock:
                if self._pending_config is not None:
                    pending = self._pending_config
                    self._pending_config = None
            if pending is not None:
                prev_mode = self.mode
                prev_hr = self.high_res
                if pending[3] is not None:
                    self.manual = bool(pending[3])
                if pending[5] is not None:
                    self.rgb_color = bool(pending[5])
                new_hr = bool(pending[4]) if pending[4] is not None else self.high_res
                if pending[0] == prev_mode and (new_hr == prev_hr or pending[0] != "laser") and self._cap is not None and self._dev is not None:
                    try:
                        if self.mode == "laser":
                            self._dev.shell(preisp_cmd(0xB01, 1 if (self.scanning or self.manual or self._laser_warmup) else 0))
                        if self.manual:
                            self.exposure = pending[1]
                            self.gain = pending[2]
                            self._dev.set_exposure_gain(pending[1], pending[2])
                        self.last_message = (
                            f"Updated {self.mode} ({'manual' if self.manual else 'auto'}, "
                            f"exp={self.exposure}us, gain={self.gain})"
                        )
                    finally:
                        self._config_event.set()
                else:
                    self._pause_rgb = True
                    time.sleep(0.3)
                    if self._cap is not None:
                        self._cap.release()
                        self._cap = None
                        time.sleep(0.05)
                    try:
                        if prev_mode == "laser" and pending[0] != "laser":
                            if prev_hr and self._dev is not None:
                                self._dev.shell(preisp_cmd(0x702, 800, 600, target="/dev/rk_preisp_1"))
                                self._dev.shell(preisp_cmd(0x702, 800, 600, target="/dev/rk_preisp_2"))
                                time.sleep(0.05)
                            self._reset_uvc_format_yuy2()
                        if pending[0] == "laser" and prev_mode != "laser" and not self.manual:
                            exp_use, gain_use = (2000, 7) if new_hr else (1400, 6)
                        elif pending[0] != "laser" and prev_mode == "laser" and not self.manual:
                            exp_use, gain_use = 1200, 6
                        else:
                            exp_use, gain_use = pending[1], pending[2]
                        self._apply_hardware(pending[0], exp_use, gain_use, high_res=new_hr)
                        self._open_cap()
                    finally:
                        self._pause_rgb = self._use_2mp()
                        self._config_event.set()
            if self._cap is None:
                time.sleep(0.05)
                continue
            try:
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    time.sleep(0.02)
                    continue
                sw = 1600 if self._use_2mp() else 800
                sh = 1200 if self._use_2mp() else 600
                plane = sw * sh
                arr = np.asarray(frame)
                if arr.dtype != np.uint16 or arr.shape != (sh * 2, sw):
                    arr = arr.view(np.uint16).reshape(sh * 2, sw)
                depth_u16 = arr[:sh].copy()
                raw_u8 = arr[sh : sh * 2].view(np.uint8).reshape(-1)
                ir_left = raw_u8[:plane].reshape(sh, sw).copy()
                ir_right = raw_u8[plane : plane * 2].reshape(sh, sw).copy()
                self._auto_tune_exposure_gain(ir_left, depth_u16)

                with self.lock:
                    if self.scanning:
                        rgb_snap = self.latest_rgb_bgr.copy() if (self.rgb_color and self.latest_rgb_bgr is not None) else None
                        if self.mode == "laser":
                            self._latest_scan_frame = (ir_left, ir_right, rgb_snap)
                        else:
                            self._latest_scan_frame = (depth_u16, ir_left, rgb_snap)

                # Build side-by-side preview scaled to 800x600 per pane
                l_bgr = cv2.cvtColor(ir_left, cv2.COLOR_GRAY2BGR)
                if self.mode == "laser":
                    r_pane = cv2.cvtColor(ir_right, cv2.COLOR_GRAY2BGR)
                    r_label = "IR Right (Stereo Laser)"
                else:
                    d_u8 = (depth_u16.astype(np.float32) * (255.0 / max(float(depth_u16.max()), 1.0))).clip(0, 255).astype(np.uint8)
                    r_pane = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
                    r_label = "Onboard Depth"
                if sw != 800:
                    l_bgr = cv2.resize(l_bgr, (800, 600))
                    r_pane = cv2.resize(r_pane, (800, 600))
                cv2.putText(l_bgr, "IR Left", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 220, 255), 2)
                cv2.putText(r_pane, r_label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 220, 255), 2)
                preview = np.hstack((l_bgr, r_pane))
                ok_j, jpg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok_j:
                    self.latest_jpeg = jpg.tobytes()
            except Exception:
                time.sleep(0.05)
                continue


def serve_ui(host: str = "0.0.0.0", port: int = 8080, out_dir: str = "scan_out") -> None:
    """Start the MetroX Web UI server."""
    session = ScannerSession(out_dir=out_dir)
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
                    else ("scanning" if session.scanning else ("tuning" if session._laser_warmup else "idle"))
                )
                data = json.dumps({
                    "state": state,
                    "mode": session.mode,
                    "high_res": session.high_res,
                    "rgb_color": session.rgb_color,
                    "manual": session.manual,
                    "exposure_us": session.exposure,
                    "gain": session.gain,
                    "scanning": session.scanning,
                    "fusing": session.fusing,
                    "captured_frames": session.captured_frames,
                    "accepted_frames": session.accepted_frames,
                    "last_points": session.last_points,
                    "last_tris": session.last_tris,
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
                    while True:
                        jpg = session.latest_jpeg
                        if jpg:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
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
                if session.scanning or session.fusing:
                    self.send_response(409)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok":false,"error":"Cannot change settings while scan/fuse is active."}')
                    return
                session.apply_config(
                    payload.get("mode", session.mode),
                    int(payload.get("exposure", session.exposure)),
                    int(payload.get("gain", session.gain)),
                    manual=payload.get("manual"),
                    high_res=payload.get("high_res"),
                    rgb_color=payload.get("rgb_color"),
                )
            elif self.path == "/api/scan/start":
                started = session.start_scan(
                    payload.get("mode", session.mode),
                    int(payload.get("exposure", session.exposure)),
                    int(payload.get("gain", session.gain)),
                    manual=payload.get("manual"),
                    high_res=payload.get("high_res"),
                    rgb_color=payload.get("rgb_color"),
                )
                if not started:
                    self.send_response(409)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"ok":false,"error":"Scan or fuse already in progress."}')
                    return
            elif self.path == "/api/scan/stop":
                session.stop_scan_and_fuse()
            elif self.path == "/api/scans/delete":
                session.delete_scan(str(payload.get("id", "")))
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