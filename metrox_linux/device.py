"""Userspace Linux driver for the Revopoint MetroX 3D scanner."""

from __future__ import annotations

import os
import struct
import threading
import time
from pathlib import Path
from typing import Optional

from .calibration import CALIBRATION_FILES
from .protocol import (
    CMD_FILE_READ_OK,
    EP_HID_IN,
    EP_HID_OUT,
    HID_PACKET_SIZE,
    IFACE_DEPTH_VC,
    IFACE_HID,
    PRODUCT_ID,
    UVC_XU_INIT_PAYLOAD,
    VENDOR_ID,
    build_file_read_packet,
    build_imu_packet,
    build_shell_packet,
    parse_file_read_header,
    preisp_cmd,
)


class MetroXError(RuntimeError):
    """Raised on USB/HID communication or device state errors."""


class MetroXDevice:
    """Controls a Revopoint MetroX over USB HID (Interface 4) and V4L2 (Interfaces 0-3)."""

    def __init__(self, timeout_ms: int = 2000) -> None:
        self.timeout_ms = timeout_ms
        self._dev = None
        self._detached_hid = False
        self._io_lock = threading.RLock()

    def connect(self, send_xu_init: bool = False) -> None:
        """Open the MetroX USB device and claim Interface 4 (HID)."""
        import usb.core
        import usb.util

        with self._io_lock:
            backend = None
            try:
                import libusb_package
                backend = libusb_package.get_libusb1_backend()
            except ImportError:
                pass

            dev = usb.core.find(idVendor=VENDOR_ID, idProduct=PRODUCT_ID, backend=backend)
            if dev is None:
                raise MetroXError(
                    f"Revopoint MetroX ({VENDOR_ID:04x}:{PRODUCT_ID:04x}) not found. "
                    "Check USB 3.0 connection and udev permissions."
                )
            self._dev = dev

            if dev.is_kernel_driver_active(IFACE_HID):
                dev.detach_kernel_driver(IFACE_HID)
                self._detached_hid = True
            usb.util.claim_interface(dev, IFACE_HID)

            if send_xu_init:
                self.send_uvc_xu_init()

    def close(self) -> None:
        """Release Interface 4 and reattach kernel HID driver if detached."""
        with self._io_lock:
            if self._dev is None:
                return
            import usb.util

            try:
                usb.util.release_interface(self._dev, IFACE_HID)
                if self._detached_hid:
                    try:
                        self._dev.attach_kernel_driver(IFACE_HID)
                    except Exception:
                        pass
            finally:
                usb.util.dispose_resources(self._dev)
                self._dev = None
                self._detached_hid = False

    def __enter__(self) -> "MetroXDevice":
        self.connect()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _require_dev(self):
        if self._dev is None:
            raise MetroXError("Device is not connected; call connect() first.")
        return self._dev

    def send_uvc_xu_init(self) -> None:
        """Send UVC Extension Unit 4 init ('\\x01/tmp/inited') to DepthCam VC interface."""
        import usb.core

        with self._io_lock:
            dev = self._require_dev()
            # bmRequestType=0x21 (Class, Interface, OUT), bRequest=0x01 (SET_CUR),
            # wValue=0x0100 (CS=1), wIndex=0x0400 (Unit 4, Interface 0)
            try:
                dev.ctrl_transfer(
                    0x21, 0x01, 0x0100, (4 << 8) | IFACE_DEPTH_VC, UVC_XU_INIT_PAYLOAD, timeout=self.timeout_ms
                )
            except usb.core.USBError as exc:
                # When Linux uvcvideo already owns Interface 0, claiming it raises EBUSY (16);
                # uvcvideo has already initialized the UVC control interface.
                if exc.errno != 16:
                    raise

    def _hid_write(self, pkt: bytes) -> None:
        with self._io_lock:
            dev = self._require_dev()
            if len(pkt) != HID_PACKET_SIZE:
                raise ValueError(f"HID packet must be {HID_PACKET_SIZE} bytes, got {len(pkt)}")
            written = dev.write(EP_HID_OUT, pkt, timeout=self.timeout_ms)
            if written != HID_PACKET_SIZE:
                raise MetroXError(f"Short HID write: {written}/{HID_PACKET_SIZE}")

    def _hid_read(self) -> bytes:
        with self._io_lock:
            dev = self._require_dev()
            data = bytes(dev.read(EP_HID_IN, HID_PACKET_SIZE, timeout=self.timeout_ms))
            return data

    def download_file(self, remote_path: str) -> bytes:
        """Read a file from the scanner's embedded Linux filesystem via CMD_FILE_READ."""
        with self._io_lock:
            self._hid_write(build_file_read_packet(remote_path))
            first = self._hid_read()
            status, total_len, chunk = parse_file_read_header(first)
            if status != CMD_FILE_READ_OK:
                raise FileNotFoundError(f"Remote file not found or unreadable: {remote_path} (status=0x{status:02x})")
            buf = bytearray(chunk)
            while len(buf) < total_len:
                buf.extend(self._hid_read())
            return bytes(buf[:total_len])

    def download_calibration(self, out_dir: str | Path) -> dict[str, int]:
        """Download all standard MetroX calibration files into out_dir."""
        os.makedirs(out_dir, exist_ok=True)
        results: dict[str, int] = {}
        for remote in CALIBRATION_FILES:
            try:
                blob = self.download_file(remote)
                dest = Path(out_dir, os.path.basename(remote))
                dest.write_bytes(blob)
                results[remote] = len(blob)
            except FileNotFoundError:
                continue
        return results

    def shell(self, command: str, wait_reply: bool = False) -> Optional[bytes]:
        """Execute a shell command on the scanner via CMD_SHELL (0x0101 / 0x1000)."""
        with self._io_lock:
            self._hid_write(build_shell_packet(command))
            if wait_reply:
                return self._hid_read()
            return None

    def send_reg_op(self, reg: int, *values: int) -> None:
        """Send a 0x0505 / 0x1000 HID register operation (used for mode transitions)."""
        from .protocol import build_hid_packet

        body = struct.pack(f"<III{len(values)}i", 0x100, reg, len(values), *values)
        with self._io_lock:
            self._hid_write(build_hid_packet(0x0505, 0x1000, body=body))

    def imu_query(self, query: str = "imu&get_IMUStatus") -> bytes:
        """Send an IMU query via CMD_IMU (0x0104)."""
        with self._io_lock:
            self._hid_write(build_imu_packet(query))
            try:
                return self._hid_read()
            except Exception:
                return b""

    def get_usb_speed(self) -> str:
        """Query the scanner's negotiated USB speed ('super-speed', 'high-speed', etc.)."""
        with self._io_lock:
            self.shell(
                "cat /sys/devices/platform/usbdrd/fcc00000.dwc3/udc/fcc00000.dwc3/current_speed "
                "> /tmp/webroot/.currentSpeed"
            )
            time.sleep(0.05)
            try:
                return self.download_file("/tmp/webroot/.currentSpeed").decode("utf-8", errors="replace").strip()
            except FileNotFoundError:
                return "unknown"

    def configure_full_field(
        self,
        width: int = 800,
        height: int = 600,
        exposure_us: int = 7000,
        gain: int = 3,
        projector: bool = True,
    ) -> None:
        """Configure the MetroX for full-field structured-light stereo capture (from Capture3)."""
        pulse_us = max(100, min(int(exposure_us), 3000))
        sensor_gain = max(1, min(int(gain), 20)) * 12
        cmds = [
            preisp_cmd(0x48D, 0),
            preisp_cmd(0xB03, 0),
            preisp_cmd(0xB01, 0),
            preisp_cmd(0xB05, 0),
            preisp_cmd(0x707, 200, 600),
            preisp_cmd(0x483),
            preisp_cmd(0x904, 0),
            preisp_cmd(0x702, width, height, target="/dev/rk_preisp_1"),
            preisp_cmd(0x702, width, height, target="/dev/rk_preisp_2"),
            preisp_cmd(0x481, 1),
            preisp_cmd(0x488, 0),
            preisp_cmd(0x903, "0x10"),
            preisp_cmd(0xA05, gain, target="/dev/rk_preisp_1"),
            preisp_cmd(0xA05, gain, target="/dev/rk_preisp_2"),
            preisp_cmd(0x706, sensor_gain, target="/dev/rk_preisp_1"),
            preisp_cmd(0x706, sensor_gain, target="/dev/rk_preisp_2"),
            preisp_cmd(0xB01, 1 if projector else 0),
            preisp_cmd(0x910, max(int(exposure_us), 7000)),
            preisp_cmd(0x911, pulse_us),
            preisp_cmd(0xB07, 81),
            preisp_cmd(0x707, 150, 500),
            preisp_cmd(0x705, 5, target="/dev/rk_preisp_1"),
            preisp_cmd(0x705, 5, target="/dev/rk_preisp_2"),
            preisp_cmd(0xA04, 0, target="/dev/rk_preisp_1"),
            preisp_cmd(0xA04, 0, target="/dev/rk_preisp_2"),
            preisp_cmd(0xB04, 1),
            preisp_cmd(0x484, 1 if projector else 0),
        ]
        with self._io_lock:
            for c in cmds:
                self.shell(c)
                time.sleep(0.01)

    def configure_laser(
        self,
        width: int = 1600,
        height: int = 1200,
        exposure_us: int = 7000,
        laser_exposure_us: Optional[int] = None,
        laser_power: int = 255,
        gain: int = 3,
        laser_on: bool = True,
        keep_stream: bool = False,
    ) -> None:
        """Configure the MetroX for blue-laser line stereo capture (from Capture2)."""
        pulse_us = max(100, min(int(laser_exposure_us if laser_exposure_us is not None else exposure_us), 3000))
        sensor_gain = max(1, min(int(gain), 20)) * 12
        pwr = max(0, min(255, int(laser_power))) if laser_on else 0
        gain_reg = "0x40" if width >= 1600 else "0x10"
        b07 = 81 if width >= 1600 else 58
        ir_exp = max(int(exposure_us), 15000 if width >= 1600 else 7000)
        cmds = [
            preisp_cmd(0x484, 0),
            preisp_cmd(0x3001, 7),
            preisp_cmd(0x488, 0),
            preisp_cmd(0x903, gain_reg),
            preisp_cmd(0xB07, b07),
            preisp_cmd(0xB05, 0),
            preisp_cmd(0xB03, 0),
            preisp_cmd(0x702, width, height, target="/dev/rk_preisp_1"),
            preisp_cmd(0x702, width, height, target="/dev/rk_preisp_2"),
            preisp_cmd(0xA05, gain, target="/dev/rk_preisp_1"),
            preisp_cmd(0xA05, gain, target="/dev/rk_preisp_2"),
            preisp_cmd(0x706, sensor_gain, target="/dev/rk_preisp_1"),
            preisp_cmd(0x706, sensor_gain, target="/dev/rk_preisp_2"),
            preisp_cmd(0xB01, 1 if (laser_on or keep_stream) else 0),
            preisp_cmd(0x910, ir_exp),
            preisp_cmd(0x911, pulse_us),
            preisp_cmd(0x48D, pwr),
            preisp_cmd(0xB08, 1406),
            preisp_cmd(0xB04, 1),
        ]
        with self._io_lock:
            for c in cmds:
                self.shell(c)
                time.sleep(0.01)

    def set_laser_enabled(self, enabled: bool, laser_power: int = 255) -> None:
        """Toggle laser emitter power (0x48D) while keeping UVC streaming active (0xB01 1)."""
        with self._io_lock:
            self.shell(preisp_cmd(0xB01, 1))
            pwr = max(0, min(255, int(laser_power))) if enabled else 0
            self.shell(preisp_cmd(0x48D, pwr))

    def activate_laser_stream(
        self,
        exposure_us: int = 1200,
        gain: int = 4,
        laser_power: int = 255,
        laser_on: bool = True,
        gain_reg: str = "0x40",
        b07: Optional[int] = None,
    ) -> None:
        """Re-apply laser mode/trigger registers on an already-open laser UVC stream (no 0x702/0x483)."""
        pulse_us = max(100, min(int(exposure_us), 3000))
        sensor_gain = max(1, min(int(gain), 20)) * 12
        pwr = max(0, min(255, int(laser_power))) if laser_on else 0
        ir_exp = max(int(exposure_us), 15000 if gain_reg != "0x10" else 7000)
        b07_val = int(b07) if b07 is not None else (58 if gain_reg == "0x10" else 81)
        cmds = [
            preisp_cmd(0x3001, 7),
            preisp_cmd(0xB07, b07_val),
            preisp_cmd(0xB05, 0),
            preisp_cmd(0xB03, 0),
            preisp_cmd(0x903, gain_reg),
            preisp_cmd(0xA05, gain, target="/dev/rk_preisp_1"),
            preisp_cmd(0xA05, gain, target="/dev/rk_preisp_2"),
            preisp_cmd(0x706, sensor_gain, target="/dev/rk_preisp_1"),
            preisp_cmd(0x706, sensor_gain, target="/dev/rk_preisp_2"),
            preisp_cmd(0xB01, 1),
            preisp_cmd(0x910, ir_exp),
            preisp_cmd(0x911, pulse_us),
            preisp_cmd(0x48D, pwr),
            preisp_cmd(0xB08, 1406),
            preisp_cmd(0xB04, 1),
        ]
        with self._io_lock:
            for c in cmds:
                self.shell(c)
                time.sleep(0.01)

    def soft_reset_device(self, width: int = 800, height: int = 600) -> None:
        """Reset pre-ISP sensor geometry and laser/projector enables without dropping USB."""
        with self._io_lock:
            self.shell(preisp_cmd(0x702, width, height, target="/dev/rk_preisp_1"))
            self.shell(preisp_cmd(0x702, width, height, target="/dev/rk_preisp_2"))
            self.shell(preisp_cmd(0xB01, 1))
            self.shell(preisp_cmd(0x484, 0))
            self.shell(preisp_cmd(0x48D, 0))

    def hard_reset_usb(self, use_reboot: bool = False, wait_s: float = 28.0) -> bool:
        """Recover from USB/UVC EP0 wedges via USB reset or scanner HID reboot, then reconnect."""
        import usb.core

        with self._io_lock:
            if self._dev is not None:
                try:
                    if use_reboot:
                        self.shell("reboot")
                    else:
                        self._dev.reset()
                except Exception:
                    pass
            try:
                self.close()
            except Exception:
                self._dev = None
                self._detached_hid = False

            time.sleep(6.0 if use_reboot else 3.0)
            backend = None
            try:
                import libusb_package
                backend = libusb_package.get_libusb1_backend()
            except ImportError:
                pass

            deadline = time.monotonic() + float(wait_s)
            while time.monotonic() < deadline:
                u = usb.core.find(idVendor=VENDOR_ID, idProduct=PRODUCT_ID, backend=backend)
                v4l = find_v4l2_devices()
                if u is not None and v4l.get("depth"):
                    time.sleep(1.5 if use_reboot else 1.0)
                    try:
                        self.connect()
                        self.send_uvc_xu_init()
                        return True
                    except Exception:
                        pass
                time.sleep(0.5)
            return False

    def set_exposure_gain(self, exposure_us: int, gain: int) -> None:
        """Update live exposure pulse (0x911, 100-3000us) and sensor gain (0x706) without restarting stream."""
        pulse_us = max(100, min(int(exposure_us), 3000))
        sensor_gain = max(1, min(int(gain), 20)) * 12
        with self._io_lock:
            for c in (
                preisp_cmd(0x911, pulse_us),
                preisp_cmd(0x706, sensor_gain, target="/dev/rk_preisp_1"),
                preisp_cmd(0x706, sensor_gain, target="/dev/rk_preisp_2"),
                preisp_cmd(0xA05, gain, target="/dev/rk_preisp_1"),
                preisp_cmd(0xA05, gain, target="/dev/rk_preisp_2"),
            ):
                self.shell(c)
                time.sleep(0.005)

    def trigger_frame(self) -> None:
        """Send a frame/laser pulse trigger (0xb04 1)."""
        with self._io_lock:
            self.shell(preisp_cmd(0xB04, 1))


def find_v4l2_devices() -> dict[str, list[str]]:
    """Locate Linux /dev/video* nodes belonging to the MetroX (2207:110c)."""
    result: dict[str, list[str]] = {"depth": [], "rgb": [], "other": []}
    v4l_sys = Path("/sys/class/video4linux")
    if not v4l_sys.exists():
        return result

    for node in sorted(v4l_sys.iterdir()):
        dev_dir = node / "device"
        if not dev_dir.exists():
            continue
        # Walk up to USB device directory to check idVendor/idProduct
        usb_dev = dev_dir.resolve().parent
        vid_file = usb_dev / "idVendor"
        pid_file = usb_dev / "idProduct"
        if not (vid_file.exists() and pid_file.exists()):
            continue
        if vid_file.read_text().strip().lower() != f"{VENDOR_ID:04x}":
            continue
        if pid_file.read_text().strip().lower() != f"{PRODUCT_ID:04x}":
            continue

        name = (node / "name").read_text().strip() if (node / "name").exists() else ""
        dev_path = f"/dev/{node.name}"
        low = name.lower()
        if "depth" in low:
            result["depth"].append(dev_path)
        elif "rgb" in low:
            result["rgb"].append(dev_path)
        else:
            result["other"].append(dev_path)
    return result


def grab_stereo_y16(dev_path: str, width: int = 800, height: int = 1200, count: int = 1):
    """Capture stacked Y16 frames from DepthCam via V4L2/OpenCV.

    On MetroX, an 800x1200 Y16 frame contains:
      - Top half (600x800 uint16): on-board 16-bit depth map
      - Bottom half (960,000 bytes): 8-bit IR left (600x800) + 8-bit IR right (600x800)

    Returns a list of (depth_u16, ir_left_u8, ir_right_u8) tuples.
    """
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(dev_path, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise MetroXError(f"Failed to open V4L2 device: {dev_path}")
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"Y16 "))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)

        frames = []
        sensor_h = height // 2
        plane_bytes = width * sensor_h
        for _ in range(count):
            ok, frame = cap.read()
            if not ok or frame is None:
                raise MetroXError(f"Failed to read frame from {dev_path}")
            arr = np.asarray(frame)
            if arr.dtype != np.uint16:
                arr = arr.view(np.uint16).reshape(height, width)
            depth_u16 = arr[:sensor_h].copy()
            raw_u8 = arr[sensor_h : sensor_h * 2].view(np.uint8).reshape(-1)
            ir_left = raw_u8[:plane_bytes].reshape(sensor_h, width).copy()
            ir_right = raw_u8[plane_bytes : plane_bytes * 2].reshape(sensor_h, width).copy()
            frames.append((depth_u16, ir_left, ir_right))
        return frames
    finally:
        cap.release()
