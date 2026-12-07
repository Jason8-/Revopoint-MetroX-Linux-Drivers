"""Lightweight local Web UI ('metrox ui') for live preview, mode switching, and Start/Stop scanning."""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from .calibration import parse_camparam_yaml
from .device import MetroXDevice, find_v4l2_devices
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
  .row { display: flex; gap: 8px; margin-top: 12px; }
  button { cursor: pointer; font-weight: 600; }
  .btn-start { background: #238636; border-color: #2ea043; }
  .btn-stop { background: #da3633; border-color: #f85149; }
  .btn-sec { background: #1f6feb; border-color: #388bfd; }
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
      <label>Exposure (us): <span id="expVal">1000</span></label>
      <input id="exposure" type="range" min="100" max="3000" step="50" value="1000"
             oninput="expVal.textContent=this.value">
      <label>Gain: <span id="gainVal">5</span></label>
      <input id="gain" type="range" min="1" max="15" step="1" value="5"
             oninput="gainVal.textContent=this.value">
      <div class="row">
        <button class="btn-sec" onclick="applyConfig()">Apply Settings</button>
      </div>
      <div class="row">
        <button class="btn-start" onclick="startScan()">Start Scan</button>
        <button class="btn-stop" onclick="stopScan()">Stop &amp; Fuse</button>
      </div>
      <div class="row">
        <button onclick="downloadPly('cloud')">Download Cloud (.ply)</button>
        <button onclick="downloadPly('mesh')">Download Mesh (.ply)</button>
      </div>
      <div class="status" id="status">Initializing...</div>
    </div>
    <div class="card">
      <img src="/stream.mjpg" alt="Live MetroX Stereo/Depth Preview">
    </div>
  </div>
<script>
const elMode = document.getElementById('mode');
const elExp = document.getElementById('exposure');
const elGain = document.getElementById('gain');
const elStatus = document.getElementById('status');

async function post(url, body) {
  const r = await fetch(url, { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body || {}) });
  return r.json();
}
function applyConfig() {
  post('/api/config', { mode: elMode.value, exposure: +elExp.value, gain: +elGain.value });
}
function startScan() {
  post('/api/scan/start', { mode: elMode.value, exposure: +elExp.value, gain: +elGain.value });
}
function stopScan() {
  post('/api/scan/stop', {});
}
function downloadPly(kind) {
  window.location = '/api/download/' + kind;
}
setInterval(async () => {
  try {
    const s = await (await fetch('/api/status')).json();
    elStatus.textContent = JSON.stringify(s, null, 2);
  } catch (e) {}
}, 800);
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
        self.exposure = 1000
        self.gain = 5
        self.scanning = False
        self.fusing = False
        self.captured_frames = 0
        self.accepted_frames = 0
        self.last_message = "Ready"
        self.last_points = 0
        self.last_tris = 0
        self.latest_jpeg: Optional[bytes] = None
        self._stop_flag = False
        self._pending_config: Optional[tuple[str, int, int]] = None
        self._config_event = threading.Event()
        self._latest_scan_frame: Optional[tuple[np.ndarray, np.ndarray]] = None
        self._fuser: Optional[IncrementalFuser] = None
        self._scan_thread: Optional[threading.Thread] = None
        self._depth_dev: Optional[str] = None
        self._dev: Optional[MetroXDevice] = None
        self._cap = None
        self._calib = None

    def _open_cap(self) -> None:
        if not self._depth_dev:
            return
        cap = cv2.VideoCapture(self._depth_dev, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open {self._depth_dev}")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"Y16 "))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 800)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1200)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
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

    def start(self) -> None:
        v4l = find_v4l2_devices()
        if not v4l["depth"]:
            raise RuntimeError("No MetroX DepthCam /dev/video* node found.")
        self._depth_dev = v4l["depth"][0]

        self._dev = MetroXDevice()
        self._dev.connect()
        self._dev.send_uvc_xu_init()
        if not self.calib_path.exists():
            self._dev.download_calibration(self.calib_path.parent)
        self._calib = parse_camparam_yaml(self.calib_path.read_text(encoding="utf-8", errors="replace"))
        if self.mode != "laser":
            self._reset_uvc_format_yuy2()
        self._apply_hardware(self.mode, self.exposure, self.gain)
        self._open_cap()

        threading.Thread(target=self._capture_loop, daemon=True).start()

    def stop(self) -> None:
        self._stop_flag = True
        if self._cap is not None:
            self._cap.release()
        if self._dev is not None:
            try:
                self._dev.shell("echo s 0xb05 0 > /dev/rk_preisp")
                self._dev.shell("echo s 0xb01 0 > /dev/rk_preisp")
            except Exception:
                pass
            self._dev.close()

    def _apply_hardware(self, mode: str, exposure: int, gain: int) -> None:
        self.mode = mode
        self.exposure = exposure
        self.gain = gain
        if self._dev is not None:
            if mode == "laser":
                self._dev.configure_laser(width=800, height=600, exposure_us=exposure, gain=gain, laser_on=True)
            else:
                self._dev.configure_full_field(width=800, height=600, exposure_us=exposure, gain=gain, projector=True)
            self.last_message = f"Configured {mode} (exp={exposure}us, gain={gain})"

    def apply_config(self, mode: str, exposure: int, gain: int) -> None:
        with self.lock:
            self._pending_config = (mode, exposure, gain)
            self._config_event.clear()
        self._config_event.wait(timeout=3.0)

    def _scan_worker(self) -> None:
        while self.scanning and not self._stop_flag:
            frame = None
            with self.lock:
                if self._latest_scan_frame is not None:
                    frame = self._latest_scan_frame
                    self._latest_scan_frame = None
            if frame is None or self._fuser is None:
                time.sleep(0.03)
                continue
            _, _, _, _, _ = self._fuser.add_frame(frame[0], frame[1])
            self.captured_frames = self._fuser.frame_count
            self.accepted_frames = self._fuser.accepted_count
            self.last_points = len(self._fuser.global_pcd.points)
            self.last_message = (
                f"Scanning ({self.mode}): {self.accepted_frames}/{self.captured_frames} frames, "
                f"{self.last_points} pts"
            )
            time.sleep(0.10 if self.mode == "laser" else 0.15)

    def start_scan(self, mode: str, exposure: int, gain: int) -> None:
        if self.scanning or self.fusing:
            return
        self.apply_config(mode, exposure, gain)
        if self._calib is None:
            self.last_message = "Calibration not loaded."
            return
        with self.lock:
            self._latest_scan_frame = None
            self._fuser = IncrementalFuser(self._calib, voxel_size=0.8, remove_plane=True, mode=self.mode)
            self.captured_frames = 0
            self.accepted_frames = 0
            self.last_points = 0
            self.last_tris = 0
            self.scanning = True
            self.last_message = f"Scanning ({self.mode})..."
        self._scan_thread = threading.Thread(target=self._scan_worker, daemon=True)
        self._scan_thread.start()

    def stop_scan_and_fuse(self) -> None:
        with self.lock:
            if not self.scanning:
                return
            self.scanning = False
            fuser = self._fuser
            scan_thread = self._scan_thread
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
                cloud_p = self.out_dir / "scan_cloud.ply"
                o3d.io.write_point_cloud(str(cloud_p), pcd)
                self.last_points = len(pcd.points)
                if len(pcd.points) >= 500:
                    mesh = build_poisson_mesh(pcd, depth=8)
                    o3d.io.write_triangle_mesh(str(self.out_dir / "scan_mesh.ply"), mesh)
                    self.last_tris = len(mesh.triangles)
                self.last_message = f"Done: {self.last_points} pts, {self.last_tris} tris"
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
                if pending[0] == prev_mode and self._cap is not None and self._dev is not None:
                    try:
                        self.exposure = pending[1]
                        self.gain = pending[2]
                        self._dev.set_exposure_gain(pending[1], pending[2])
                        self.last_message = f"Updated {self.mode} (exp={pending[1]}us, gain={pending[2]})"
                    finally:
                        self._config_event.set()
                else:
                    if self._cap is not None:
                        self._cap.release()
                        self._cap = None
                        time.sleep(0.05)
                    try:
                        if prev_mode == "laser" and pending[0] != "laser":
                            self._reset_uvc_format_yuy2()
                        self._apply_hardware(*pending)
                        self._open_cap()
                    finally:
                        self._config_event.set()
            if self._cap is None:
                time.sleep(0.05)
                continue
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.02)
                continue
            arr = np.asarray(frame)
            if arr.dtype != np.uint16:
                arr = arr.view(np.uint16).reshape(1200, 800)
            depth_u16 = arr[:600].copy()
            raw_u8 = arr[600:1200].view(np.uint8).reshape(-1)
            ir_left = raw_u8[:480000].reshape(600, 800).copy()
            ir_right = raw_u8[480000:960000].reshape(600, 800).copy()

            with self.lock:
                if self.scanning:
                    if self.mode == "laser":
                        self._latest_scan_frame = (ir_left, ir_right)
                    else:
                        self._latest_scan_frame = (depth_u16, ir_left)

            # Build side-by-side preview:
            # - full-field: IR Left | Onboard Depth heatmap
            # - laser:      IR Left | IR Right (host triangulates laser stripes during scan)
            l_bgr = cv2.cvtColor(ir_left, cv2.COLOR_GRAY2BGR)
            if self.mode == "laser":
                r_pane = cv2.cvtColor(ir_right, cv2.COLOR_GRAY2BGR)
                r_label = "IR Right (Stereo Laser)"
            else:
                d_u8 = (depth_u16.astype(np.float32) * (255.0 / max(float(depth_u16.max()), 1.0))).clip(0, 255).astype(np.uint8)
                r_pane = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
                r_label = "Onboard Depth"
            cv2.putText(l_bgr, "IR Left", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 220, 255), 2)
            cv2.putText(r_pane, r_label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 220, 255), 2)
            preview = np.hstack((l_bgr, r_pane))
            ok_j, jpg = cv2.imencode(".jpg", preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if ok_j:
                self.latest_jpeg = jpg.tobytes()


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
                data = json.dumps({
                    "mode": session.mode,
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
                session.apply_config(
                    payload.get("mode", session.mode),
                    int(payload.get("exposure", session.exposure)),
                    int(payload.get("gain", session.gain)),
                )
            elif self.path == "/api/scan/start":
                session.start_scan(
                    payload.get("mode", session.mode),
                    int(payload.get("exposure", session.exposure)),
                    int(payload.get("gain", session.gain)),
                )
            elif self.path == "/api/scan/stop":
                session.stop_scan_and_fuse()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

    httpd = ThreadingHTTPServer((host, port), Handler)
    print(f"MetroX Web UI listening on http://{host}:{port}")
    try:
        httpd.serve_forever()
    finally:
        session.stop()
        httpd.server_close()
