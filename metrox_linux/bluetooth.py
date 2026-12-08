"""Bluetooth Low Energy (BLE) controller for Revopoint accessories (Dual-Axis Turntable)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Optional

REVOPOINT_UART_CHAR_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"
REVOPOINT_UART_SVC_UUID = "0000ffe0-0000-1000-8000-00805f9b34fb"

TURN_SPEED_MIN_S = 18.0   # Fastest rotation (~17.5-18 s/rev hardware limit)
TURN_SPEED_MAX_S = 90.0   # Slowest rotation (90 s/rev hardware limit)
TILT_MIN_DEG = -30.0
TILT_MAX_DEG = 30.0


def compute_adaptive_speed(fps: float, mode: str = "full-field", high_res: bool = False) -> float:
    """Compute target turntable rotation period (sec/rev) from live camera FPS.

    Lower framerate yields a higher sec/rev value (slower rotation) so consecutive
    frames maintain dense angular overlap; higher framerate yields a lower sec/rev
    value (faster rotation). Result is snapped to 2.0 s/rev steps in [18.0, 90.0].
    """
    eff_fps = max(0.5, float(fps) if fps > 0.1 else (5.5 if (mode == "laser" and high_res) else 10.0))
    if mode == "laser":
        target_deg_per_frame = 1.2
    else:
        target_deg_per_frame = 1.8
    raw_sec_per_rev = 360.0 / (eff_fps * target_deg_per_frame)
    clamped = max(TURN_SPEED_MIN_S, min(TURN_SPEED_MAX_S, raw_sec_per_rev))
    snapped = round(clamped / 2.0) * 2.0
    return float(max(TURN_SPEED_MIN_S, min(TURN_SPEED_MAX_S, snapped)))


def format_turn_speed_cmd(sec_per_rev: float) -> str:
    val = max(TURN_SPEED_MIN_S, min(TURN_SPEED_MAX_S, float(sec_per_rev)))
    return f"+CT,TURNSPEED={val:.1f};"


def format_turn_angle_cmd(angle_deg: float) -> str:
    return f"+CT,TURNANGLE={float(angle_deg):.1f};"


def format_tilt_value_cmd(angle_deg: float) -> str:
    val = max(TILT_MIN_DEG, min(TILT_MAX_DEG, float(angle_deg)))
    return f"+CR,TILTVALUE={val:.1f};"


class RevopointTurntableClient:
    """Thread-safe BLE GATT client for Revopoint Dual-Axis Turntable (`REVO_DUAL_AXIS_TABLE`)."""

    def __init__(self, config_path: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._client: Any = None
        self._write_uuid: str = REVOPOINT_UART_CHAR_UUID
        self._rx_event = threading.Event()
        self._last_rx: str = ""
        self.connected: bool = False
        self.address: str = ""
        self.name: str = ""
        self.last_devices: list[dict[str, Any]] = []
        self.last_status: str = "Not paired"
        self.config_path = config_path

        self._start_loop_thread()
        self._load_saved()

    def _start_loop_thread(self) -> None:
        ready = threading.Event()

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            ready.set()
            try:
                loop.run_forever()
            finally:
                loop.close()

        self._thread = threading.Thread(target=_runner, daemon=True)
        self._thread.start()
        ready.wait(timeout=3.0)

    def _run_coro(self, coro: Any, timeout: float = 20.0) -> Any:
        if self._loop is None:
            raise RuntimeError("Bluetooth event loop is not running.")
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)

    def _load_saved(self) -> None:
        if self.config_path is None or not self.config_path.exists():
            return
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            self.address = str(data.get("address", ""))
            self.name = str(data.get("name", ""))
            if self.address:
                self.last_status = f"Saved accessory: {self.name or self.address}"
        except Exception:
            pass

    def _save_paired(self) -> None:
        if self.config_path is None or not self.address:
            return
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            self.config_path.write_text(
                json.dumps({"address": self.address, "name": self.name}, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    @staticmethod
    def _bluetoothctl_trust(address: str) -> None:
        """Best-effort BlueZ trust/pair hint so reconnects stay reliable."""
        for subcmd in (["trust", address],):
            try:
                subprocess.run(["bluetoothctl", *subcmd], capture_output=True, text=True, timeout=4.0)
            except Exception:
                pass

    def scan_devices(self, timeout_s: float = 5.0) -> list[dict[str, Any]]:
        """Discover nearby BLE accessories, prioritizing Revopoint devices."""
        from bleak import BleakScanner

        async def _scan() -> list[dict[str, Any]]:
            found = await BleakScanner.discover(timeout=timeout_s, return_adv=True)
            items: list[dict[str, Any]] = []
            for addr, (dev, adv) in found.items():
                dname = (dev.name or adv.local_name or "").strip()
                uuids = [u.lower() for u in (adv.service_uuids or [])]
                is_revo = ("revo" in dname.lower()) or (REVOPOINT_UART_CHAR_UUID in uuids) or (REVOPOINT_UART_SVC_UUID in uuids)
                if not dname and not is_revo:
                    continue
                items.append({
                    "address": str(addr),
                    "name": dname or str(addr),
                    "rssi": int(adv.rssi) if adv.rssi is not None else -100,
                    "is_revopoint": bool(is_revo),
                    "connected": bool(self.connected and str(addr).upper() == self.address.upper()),
                })
            items.sort(key=lambda x: (not x["is_revopoint"], -x["rssi"], x["name"]))
            return items

        devices = self._run_coro(_scan(), timeout=timeout_s + 8.0)
        with self._lock:
            self.last_devices = devices
        return devices

    @staticmethod
    def discover_known_revopoint_device() -> Optional[tuple[str, str]]:
        """Return (address, name) of a known/cached Revopoint BLE accessory from bluetoothctl."""
        try:
            res = subprocess.run(["bluetoothctl", "devices"], capture_output=True, text=True, timeout=4.0)
            for line in res.stdout.splitlines():
                parts = line.strip().split(None, 2)
                if len(parts) >= 3 and parts[0] == "Device" and "revo" in parts[2].lower():
                    return parts[1].strip(), parts[2].strip()
        except Exception:
            pass
        return None

    @staticmethod
    def _clear_stale_bluez_link(address: str) -> None:
        """Disconnect any stale BlueZ connection left by an earlier process before Bleak connects."""
        try:
            info = subprocess.run(["bluetoothctl", "info", address], capture_output=True, text=True, timeout=4.0)
            if "Connected: yes" in info.stdout:
                subprocess.run(["bluetoothctl", "disconnect", address], capture_output=True, text=True, timeout=5.0)
                time.sleep(0.4)
        except Exception:
            pass

    def connect(self, address: str, name: Optional[str] = None, timeout_s: float = 15.0) -> bool:
        """Connect to a BLE accessory (e.g. REVO_DUAL_AXIS_TABLE) and subscribe to UART notifications."""
        from bleak import BleakClient

        addr = str(address).strip()
        if not addr:
            raise ValueError("Bluetooth address is required.")

        self.disconnect()
        self._clear_stale_bluez_link(addr)
        self._bluetoothctl_trust(addr)

        async def _conn() -> tuple[Any, str]:
            def _on_disc(_c: Any) -> None:
                with self._lock:
                    self.connected = False
                    self.last_status = f"Disconnected from {self.name or self.address}"

            client = BleakClient(addr, timeout=timeout_s, disconnected_callback=_on_disc)
            await client.connect()
            write_uuid = REVOPOINT_UART_CHAR_UUID
            found_char = False
            for svc in client.services:
                for ch in svc.characteristics:
                    cu = ch.uuid.lower()
                    if cu == REVOPOINT_UART_CHAR_UUID:
                        write_uuid = ch.uuid
                        found_char = True
                        break
            if not found_char:
                for svc in client.services:
                    for ch in svc.characteristics:
                        if "ffe" in ch.uuid.lower() and (
                            "write" in ch.properties or "write-without-response" in ch.properties
                        ):
                            write_uuid = ch.uuid
                            found_char = True
                            break

            def _on_rx(_sender: Any, data: bytearray) -> None:
                msg = data.decode("utf-8", errors="replace").strip()
                if msg:
                    self._last_rx = msg
                    self._rx_event.set()

            try:
                await client.start_notify(write_uuid, _on_rx)
            except Exception:
                pass
            return client, write_uuid

        client, write_uuid = self._run_coro(_conn(), timeout=timeout_s + 5.0)
        with self._lock:
            self._client = client
            self._write_uuid = write_uuid
            self.connected = True
            self.address = addr
            self.name = (name or self.name or addr).strip()
            self.last_status = f"Connected to {self.name}"
            self._save_paired()
        # Probe current speed/tilt cleanly
        self.send_command("+QT,TURNSPEED;", wait_rx_s=0.4)
        return True

    def auto_connect_saved(self, timeout_s: float = 10.0) -> bool:
        """Reconnect to the saved .turntable.json accessory or a known bluetoothctl Revopoint table."""
        addr = self.address
        name = self.name
        if not addr:
            known = self.discover_known_revopoint_device()
            if known is None:
                return False
            addr, name = known
        try:
            return self.connect(addr, name=name, timeout_s=timeout_s)
        except Exception as exc:
            with self._lock:
                self.connected = False
                self.last_status = f"Auto-connect failed ({exc})"
            return False

    def disconnect(self) -> None:
        with self._lock:
            client = self._client
            self._client = None
            was_conn = self.connected
            self.connected = False
        if client is not None:
            async def _disc() -> None:
                try:
                    if client.is_connected:
                        await client.disconnect()
                except Exception:
                    pass

            try:
                self._run_coro(_disc(), timeout=6.0)
            except Exception:
                pass
        if was_conn:
            self.last_status = "Disconnected"

    def send_command(self, cmd: str, wait_rx_s: float = 0.0) -> Optional[str]:
        """Send an ASCII `+...;` command over BLE GATT UART."""
        with self._lock:
            client = self._client
            if not self.connected or client is None:
                return None
            write_uuid = self._write_uuid

        self._rx_event.clear()

        async def _tx() -> None:
            if not client.is_connected:
                raise ConnectionError("BLE client disconnected")
            await client.write_gatt_char(write_uuid, cmd.encode("ascii"), response=False)

        try:
            self._run_coro(_tx(), timeout=5.0)
        except Exception as exc:
            with self._lock:
                self.connected = False
                self.last_status = f"BLE write failed ({exc})"
            return None

        if wait_rx_s > 0.0 and self._rx_event.wait(timeout=wait_rx_s):
            return self._last_rx
        return None

    def set_rotation_speed(self, sec_per_rev: float) -> bool:
        return self.send_command(format_turn_speed_cmd(sec_per_rev), wait_rx_s=0.15) is not None or self.connected

    def start_rotation(self, angle_deg: float = 3600.0) -> bool:
        return self.send_command(format_turn_angle_cmd(angle_deg), wait_rx_s=0.15) is not None or self.connected

    def stop_rotation(self) -> bool:
        return self.send_command("+CT,STOP;", wait_rx_s=0.15) is not None or self.connected

    def home_rotation(self) -> bool:
        return self.send_command("+CT,TOZERO;", wait_rx_s=0.15) is not None or self.connected

    def set_tilt(self, angle_deg: float) -> bool:
        return self.send_command(format_tilt_value_cmd(angle_deg), wait_rx_s=0.15) is not None or self.connected

    def home_tilt(self) -> bool:
        return self.send_command("+CR,TOZERO;", wait_rx_s=0.15) is not None or self.connected

    def stop_tilt(self) -> bool:
        return self.send_command("+CR,STOP;", wait_rx_s=0.15) is not None or self.connected

    def shutdown(self) -> None:
        try:
            if self.connected:
                self.stop_rotation()
            self.disconnect()
        finally:
            if self._loop is not None:
                self._loop.call_soon_threadsafe(self._loop.stop)
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(timeout=1.5)
