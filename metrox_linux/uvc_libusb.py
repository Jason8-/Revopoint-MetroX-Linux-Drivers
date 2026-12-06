"""Pure libusb-1.0 UVC Isochronous stream reader for Linux (works without uvcvideo / /dev/video*)."""

from __future__ import annotations

import ctypes
import ctypes.util
import struct
import time
from typing import Optional

import numpy as np

from .protocol import EP_DEPTH_ISO, IFACE_DEPTH_VS, PRODUCT_ID, VENDOR_ID

# libusb constants
LIBUSB_TRANSFER_TYPE_ISOCHRONOUS = 1
LIBUSB_TRANSFER_COMPLETED = 0


class _IsoPacketDescriptor(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_uint),
        ("actual_length", ctypes.c_uint),
        ("status", ctypes.c_int),
    ]


class _LibusbTransfer(ctypes.Structure):
    pass


_TransferCallback = ctypes.CFUNCTYPE(None, ctypes.POINTER(_LibusbTransfer))

_LibusbTransfer._fields_ = [
    ("dev_handle", ctypes.c_void_p),
    ("flags", ctypes.c_uint8),
    ("endpoint", ctypes.c_ubyte),
    ("type", ctypes.c_ubyte),
    ("timeout", ctypes.c_uint),
    ("status", ctypes.c_int),
    ("length", ctypes.c_int),
    ("actual_length", ctypes.c_int),
    ("callback", _TransferCallback),
    ("user_data", ctypes.c_void_p),
    ("buffer", ctypes.POINTER(ctypes.c_ubyte)),
    ("num_iso_packets", ctypes.c_int),
    ("iso_packet_desc", _IsoPacketDescriptor * 1),
]


class _Timeval(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_usec", ctypes.c_long)]


def _load_libusb():
    path = ctypes.util.find_library("usb-1.0")
    if not path:
        try:
            import libusb_package
            path = str(libusb_package.get_library_path())
        except ImportError:
            path = "libusb-1.0.so.0"
    lib = ctypes.CDLL(path)
    lib.libusb_init.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.libusb_init.restype = ctypes.c_int
    lib.libusb_exit.argtypes = [ctypes.c_void_p]
    lib.libusb_open_device_with_vid_pid.argtypes = [ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint16]
    lib.libusb_open_device_with_vid_pid.restype = ctypes.c_void_p
    lib.libusb_close.argtypes = [ctypes.c_void_p]
    lib.libusb_kernel_driver_active.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.libusb_kernel_driver_active.restype = ctypes.c_int
    lib.libusb_detach_kernel_driver.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.libusb_detach_kernel_driver.restype = ctypes.c_int
    lib.libusb_claim_interface.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.libusb_claim_interface.restype = ctypes.c_int
    lib.libusb_release_interface.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.libusb_release_interface.restype = ctypes.c_int
    lib.libusb_set_interface_alt_setting.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.libusb_set_interface_alt_setting.restype = ctypes.c_int
    lib.libusb_control_transfer.argtypes = [
        ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint16,
        ctypes.c_void_p, ctypes.c_uint16, ctypes.c_uint,
    ]
    lib.libusb_control_transfer.restype = ctypes.c_int
    lib.libusb_get_max_iso_packet_size.argtypes = [ctypes.c_void_p, ctypes.c_ubyte]
    lib.libusb_get_max_iso_packet_size.restype = ctypes.c_int
    lib.libusb_get_device.argtypes = [ctypes.c_void_p]
    lib.libusb_get_device.restype = ctypes.c_void_p
    lib.libusb_alloc_transfer.argtypes = [ctypes.c_int]
    lib.libusb_alloc_transfer.restype = ctypes.POINTER(_LibusbTransfer)
    lib.libusb_free_transfer.argtypes = [ctypes.POINTER(_LibusbTransfer)]
    lib.libusb_submit_transfer.argtypes = [ctypes.POINTER(_LibusbTransfer)]
    lib.libusb_submit_transfer.restype = ctypes.c_int
    lib.libusb_cancel_transfer.argtypes = [ctypes.POINTER(_LibusbTransfer)]
    lib.libusb_cancel_transfer.restype = ctypes.c_int
    lib.libusb_handle_events_timeout_completed.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(_Timeval), ctypes.POINTER(ctypes.c_int),
    ]
    lib.libusb_handle_events_timeout_completed.restype = ctypes.c_int
    return lib


def grab_depth_frames_libusb(
    width: int = 800,
    height: int = 1200,
    format_index: int = 2,  # 2 = Y16
    frame_index: int = 2,   # 2 = 800x1200
    count: int = 1,
    timeout_s: float = 5.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stream stacked Y16 stereo frames directly from DepthCam via libusb ISO EP 0x82."""
    lib = _load_libusb()
    ctx = ctypes.c_void_p()
    if lib.libusb_init(ctypes.byref(ctx)) != 0:
        raise RuntimeError("libusb_init failed")

    handle = None
    try:
        handle = lib.libusb_open_device_with_vid_pid(ctx, VENDOR_ID, PRODUCT_ID)
        if not handle:
            raise RuntimeError(f"Could not open {VENDOR_ID:04x}:{PRODUCT_ID:04x}")

        if lib.libusb_kernel_driver_active(handle, IFACE_DEPTH_VS) == 1:
            lib.libusb_detach_kernel_driver(handle, IFACE_DEPTH_VS)
        rc = lib.libusb_claim_interface(handle, IFACE_DEPTH_VS)
        if rc != 0:
            raise RuntimeError(f"claim_interface({IFACE_DEPTH_VS}) failed: {rc}")

        # UVC VS_PROBE_CONTROL & VS_COMMIT_CONTROL (26 bytes)
        probe = bytearray(26)
        struct.pack_into("<HBB I", probe, 0, 0x0001, format_index, frame_index, 0x001E8480)
        buf_c = (ctypes.c_ubyte * 26).from_buffer(probe)

        # SET_CUR VS_PROBE_CONTROL (wValue=0x0100, wIndex=1)
        rc = lib.libusb_control_transfer(handle, 0x21, 0x01, 0x0100, IFACE_DEPTH_VS, buf_c, 26, 1000)
        if rc < 0:
            raise RuntimeError(f"VS_PROBE SET_CUR failed: {rc}")
        # GET_CUR VS_PROBE_CONTROL
        rc = lib.libusb_control_transfer(handle, 0xA1, 0x81, 0x0100, IFACE_DEPTH_VS, buf_c, 26, 1000)
        if rc < 0:
            raise RuntimeError(f"VS_PROBE GET_CUR failed: {rc}")
        # SET_CUR VS_COMMIT_CONTROL (wValue=0x0200, wIndex=1)
        rc = lib.libusb_control_transfer(handle, 0x21, 0x01, 0x0200, IFACE_DEPTH_VS, buf_c, 26, 1000)
        if rc < 0:
            raise RuntimeError(f"VS_COMMIT SET_CUR failed: {rc}")

        # Switch to alt setting 1 (ISO EP 0x82)
        rc = lib.libusb_set_interface_alt_setting(handle, IFACE_DEPTH_VS, 1)
        if rc != 0:
            raise RuntimeError(f"set_interface_alt_setting(1, 1) failed: {rc}")

        dev_ptr = lib.libusb_get_device(handle)
        pkt_size = lib.libusb_get_max_iso_packet_size(dev_ptr, EP_DEPTH_ISO)
        if pkt_size <= 0:
            pkt_size = 30720

        num_iso_pkts = 8
        num_xfers = 4
        buf_size = pkt_size * num_iso_pkts
        expected_bytes = width * height * 2

        frames: list[tuple[np.ndarray, np.ndarray]] = []
        current_buf = bytearray()
        cur_fid: Optional[int] = None
        synced = False
        stopping = False

        def on_transfer(xfer_ptr):
            nonlocal current_buf, cur_fid, synced, stopping
            xfer = xfer_ptr.contents
            if xfer.status == LIBUSB_TRANSFER_COMPLETED and not stopping:
                descs = ctypes.cast(
                    ctypes.addressof(xfer.iso_packet_desc),
                    ctypes.POINTER(_IsoPacketDescriptor * num_iso_pkts),
                ).contents
                raw = ctypes.string_at(xfer.buffer, buf_size)
                for i in range(num_iso_pkts):
                    d = descs[i]
                    if d.status != 0 or d.actual_length < 2:
                        continue
                    off = i * pkt_size
                    pkt = raw[off : off + d.actual_length]
                    hlen = pkt[0]
                    info = pkt[1]
                    if hlen < 2 or hlen > len(pkt):
                        continue
                    fid = info & 1
                    eof = (info >> 1) & 1
                    if cur_fid is None:
                        cur_fid = fid
                    elif fid != cur_fid:
                        if synced and len(current_buf) >= expected_bytes:
                            arr = np.frombuffer(bytes(current_buf[:expected_bytes]), dtype=np.uint16).reshape(height, width)
                            half = height // 2
                            frames.append((arr[:half].copy(), arr[half : half * 2].copy()))
                            if len(frames) >= count:
                                stopping = True
                                break
                        current_buf.clear()
                        cur_fid = fid
                        synced = True

                    if synced:
                        current_buf.extend(pkt[hlen:])
                        if eof and len(current_buf) >= expected_bytes:
                            arr = np.frombuffer(bytes(current_buf[:expected_bytes]), dtype=np.uint16).reshape(height, width)
                            half = height // 2
                            frames.append((arr[:half].copy(), arr[half : half * 2].copy()))
                            current_buf.clear()
                            synced = False
                            if len(frames) >= count:
                                stopping = True
                                break

            if not stopping:
                lib.libusb_submit_transfer(xfer_ptr)

        cb = _TransferCallback(on_transfer)
        xfers = []
        buffers = []
        for _ in range(num_xfers):
            buf = (ctypes.c_ubyte * buf_size)()
            buffers.append(buf)
            xp = lib.libusb_alloc_transfer(num_iso_pkts)
            x = xp.contents
            x.dev_handle = handle
            x.endpoint = EP_DEPTH_ISO
            x.type = LIBUSB_TRANSFER_TYPE_ISOCHRONOUS
            x.timeout = 2000
            x.buffer = ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte))
            x.length = buf_size
            x.num_iso_packets = num_iso_pkts
            x.callback = cb
            descs = ctypes.cast(
                ctypes.addressof(x.iso_packet_desc),
                ctypes.POINTER(_IsoPacketDescriptor * num_iso_pkts),
            ).contents
            for i in range(num_iso_pkts):
                descs[i].length = pkt_size
            xfers.append(xp)

        for xp in xfers:
            rc = lib.libusb_submit_transfer(xp)
            if rc != 0:
                raise RuntimeError(f"libusb_submit_transfer failed: {rc}")

        deadline = time.monotonic() + timeout_s
        tv = _Timeval(0, 50000)
        while len(frames) < count and time.monotonic() < deadline:
            lib.libusb_handle_events_timeout_completed(ctx, ctypes.byref(tv), None)

        stopping = True
        for xp in xfers:
            lib.libusb_cancel_transfer(xp)
        for _ in range(5):
            lib.libusb_handle_events_timeout_completed(ctx, ctypes.byref(tv), None)
        for xp in xfers:
            lib.libusb_free_transfer(xp)

        lib.libusb_set_interface_alt_setting(handle, IFACE_DEPTH_VS, 0)
        lib.libusb_release_interface(handle, IFACE_DEPTH_VS)
        return frames
    finally:
        if handle:
            lib.libusb_close(handle)
        lib.libusb_exit(ctx)
