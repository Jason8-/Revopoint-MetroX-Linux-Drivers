"""Low-level USB/HID/UVC protocol definitions for the Revopoint MetroX (VID 0x2207, PID 0x110c)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Optional

VENDOR_ID = 0x2207
PRODUCT_ID = 0x110C

# USB Interfaces
IFACE_DEPTH_VC = 0
IFACE_DEPTH_VS = 1
IFACE_RGB_VC = 2
IFACE_RGB_VS = 3
IFACE_HID = 4

# Endpoints
EP_DEPTH_INT = 0x81
EP_DEPTH_ISO = 0x82
EP_RGB_INT = 0x83
EP_RGB_ISO = 0x84
EP_HID_IN = 0x85
EP_HID_OUT = 0x01

# UVC Extension Unit (Unit ID 4 on DepthCam VC interface 0)
UVC_XU_UNIT_ID = 4
UVC_XU_GUID_BYTES = bytes.fromhex("6d1a21c27e784a3cac067e434b676f9a")
UVC_XU_INIT_PAYLOAD = b"\x01/tmp/inited" + b"\x00" * (60 - 12)

# HID 1024-byte packet framing
HID_PACKET_SIZE = 1024
HID_MAGIC = 0x5A5A5A5A  # "ZZZZ"

# Wire command codes (little-endian uint16 at offset 4, uint16 sub at offset 6)
CMD_FILE_READ = 0x0500
CMD_FILE_READ_OK = 0x01
CMD_FILE_READ_ERR = 0x07

CMD_SHELL = 0x0101
SUB_SHELL = 0x1000

CMD_LONG_SHELL = 0x0100
CMD_IMU = 0x0104
CMD_REG_OP = 0x0506

# Embedded 100-byte ExtraInfo header at offset 0 of raw DepthCam UVC frames
FRAME_META_MAGIC = b"abcd"
FRAME_META_HEADER_LEN = 100

HW_KEY_CODE_PLAY = 0x72
HW_KEY_CODE_PLUS = 0x73
HW_KEY_CODE_MINUS = 0x8B
HW_KEY_CODE_MENU = 0x9E
HW_KEY_CODE_LEGACY_PLAY = 0x48
HW_KEY_CODE_LEGACY_PLUS = 0x60
HW_KEY_CODE_LEGACY_MINUS = 0x55
SWAPPED_PLAY_MENU_PREFIXES = ("1L3", "2L3", "0L5", "1L5")


@dataclass(frozen=True)
class FrameButtonState:
    """Button status fields embedded in the first 16 bytes of a DepthCam UVC frame."""

    key_code: int
    key_level: int
    key_time_ms: int
    frame_tag: int


@dataclass(frozen=True)
class HidResponse:
    """Parsed first packet of a HID IN (EP 0x85) response."""

    cmd: int
    status: int
    payload: bytes


def build_hid_packet(cmd: int, sub: int = 0, header_extra: bytes = b"", body: bytes = b"") -> bytes:
    """Build a 1024-byte HID OUT (EP 0x01) command packet."""
    buf = bytearray(HID_PACKET_SIZE)
    struct.pack_into("<IHH", buf, 0, HID_MAGIC, cmd, sub)
    if header_extra:
        buf[8 : 8 + min(len(header_extra), 32)] = header_extra[:32]
    if body:
        max_body = HID_PACKET_SIZE - 40
        buf[40 : 40 + min(len(body), max_body)] = body[:max_body]
    return bytes(buf)


def build_file_read_packet(remote_path: str) -> bytes:
    """Build a CMD_FILE_READ (0x0500) request for a path on the scanner."""
    path_bytes = remote_path.encode("utf-8") + b"\x00"
    body = struct.pack("<I", 0x00000100) + path_bytes
    return build_hid_packet(CMD_FILE_READ, sub=0, body=body)


def build_shell_packet(command: str) -> bytes:
    """Build a CMD_SHELL (0x0101 / 0x1000) command to execute on the scanner."""
    cmd_bytes = command.encode("utf-8") + b"\x00"
    body = struct.pack("<I", len(cmd_bytes)) + cmd_bytes
    return build_hid_packet(CMD_SHELL, sub=SUB_SHELL, body=body)


def build_imu_packet(query: str) -> bytes:
    """Build a CMD_IMU (0x0104) query (e.g. 'imu&get_IMUStatus')."""
    body = query.encode("utf-8") + b"\x00"
    return build_hid_packet(CMD_IMU, sub=0, body=body)


def parse_file_read_header(pkt: bytes) -> tuple[int, int, bytes]:
    """Parse the first 1024-byte response packet for CMD_FILE_READ.

    Returns (status_byte, total_file_len, initial_chunk).
    """
    if len(pkt) < 44:
        raise ValueError(f"HID packet too short: {len(pkt)} bytes")
    magic, cmd = struct.unpack_from("<IH", pkt, 0)
    if magic != HID_MAGIC or cmd != CMD_FILE_READ:
        raise ValueError(f"Unexpected HID header: magic=0x{magic:08x}, cmd=0x{cmd:04x}")
    status = pkt[6]
    if status != CMD_FILE_READ_OK:
        return status, 0, b""
    total_len = struct.unpack_from("<I", pkt, 40)[0]
    return status, total_len, pkt[44:]


def preisp_cmd(reg: int, *args: int | str, target: str = "/dev/rk_preisp") -> str:
    """Format an /dev/rk_preisp register write command string."""
    arg_str = " ".join(str(a) for a in args)
    if arg_str:
        return f"echo s 0x{reg:x} {arg_str} > {target}"
    return f"echo s 0x{reg:x} > {target}"


def parse_frame_button_header(buf: bytes | bytearray | memoryview) -> Optional[FrameButtonState]:
    """Parse the 16-byte hardware button prefix of a 100-byte DepthCam ExtraInfo frame header."""
    if len(buf) < 16 or bytes(buf[:4]) != FRAME_META_MAGIC:
        return None
    _, frame_tag, key_code, key_level, _, key_time_ms = struct.unpack_from("<4sIBBHI", buf, 0)
    return FrameButtonState(
        key_code=key_code,
        key_level=key_level,
        key_time_ms=key_time_ms,
        frame_tag=frame_tag,
    )


_FIXED_BUTTON_MAP: dict[int, str] = {
    HW_KEY_CODE_PLUS: "plus",
    HW_KEY_CODE_LEGACY_PLUS: "plus",
    HW_KEY_CODE_MINUS: "minus",
    HW_KEY_CODE_LEGACY_MINUS: "minus",
    HW_KEY_CODE_LEGACY_PLAY: "play",
}


def map_button_code(key_code: int, serial: str = "") -> Optional[str]:
    """Map a Linux ev.code hardware key value to 'play', 'plus', 'minus', 'menu', or None."""
    code = int(key_code) & 0xFF
    if code in _FIXED_BUTTON_MAP:
        return _FIXED_BUTTON_MAP[code]
    swapped = len(serial) >= 16 and serial[13:16] in SWAPPED_PLAY_MENU_PREFIXES
    if code == HW_KEY_CODE_PLAY:
        return "menu" if swapped else "play"
    if code == HW_KEY_CODE_MENU:
        return "play" if swapped else "menu"
    return None


class HardwareButtonTracker:
    """Stateful edge detector converting per-frame button headers into single press actions."""

    def __init__(self, serial: str = "") -> None:
        """Initialize the tracker with an optional scanner serial number."""
        self.serial = serial
        self._seen_frames = 0
        self._last_time_ms: Optional[int] = None
        self._pressed_active = False
        self._pressed_code: Optional[int] = None

    def reset(self) -> None:
        """Reset seeding state (e.g. after a full scanner reboot)."""
        self._seen_frames = 0
        self._last_time_ms = None
        self._pressed_active = False
        self._pressed_code = None

    def update(self, state: Optional[FrameButtonState]) -> Optional[str]:
        """Process one frame header and return a button name on a new press/tap, else None."""
        if state is None:
            return None
        self._seen_frames += 1
        if self._seen_frames <= 2:
            # Seed initial boot sentinel / prior button state without firing a spurious event
            self._last_time_ms = state.key_time_ms
            self._pressed_active = state.key_level == 1
            self._pressed_code = state.key_code if state.key_level == 1 else None
            return None
        if state.key_time_ms == self._last_time_ms:
            return None
        self._last_time_ms = state.key_time_ms
        if state.key_level == 1:
            self._pressed_active = True
            self._pressed_code = state.key_code
            return map_button_code(state.key_code, self.serial)
        was_matching_press = self._pressed_active and self._pressed_code == state.key_code
        self._pressed_active = False
        self._pressed_code = None
        if was_matching_press:
            return None
        # Handle fast taps where both down and up edges occurred between frames
        return map_button_code(state.key_code, self.serial)
