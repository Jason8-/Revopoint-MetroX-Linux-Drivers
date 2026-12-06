# Revopoint MetroX Linux Driver

Experimental userspace Linux driver, factory calibration extractor, and stereo frame grabber for the **Revopoint MetroX** 3D scanner (`VID 0x2207`, `PID 0x110c`).

> **No custom kernel module is required.** The MetroX exposes standard UVC video interfaces (`DepthCam` and `RGBCam`) handled by Linux `uvcvideo` / V4L2, plus a USB HID control interface (`Interface 4`) driven in userspace via `libusb` / `pyusb`.

---

## Hardware & USB Architecture

The MetroX enumerates as a USB 3.2 composite device (`Chishine3d REVO_PRODUCT`, `2207:110c`) with 5 interfaces:

| Interfaces | Name | Type | Details |
| :--- | :--- | :--- | :--- |
| **0 + 1** | `DepthCam` | UVC Video | `EP 0x82` Isochronous (`YUY2`: `800x600`, `1600x1200`; stacked `Y16` `800x1200` containing a `600x800` `uint16` on-board depth map + `600x800` `uint8` stereo IR left/right pair). Includes UVC Extension Unit `id=4` (`6d1a21c2-7e78-4a3c-ac06-7e434b676f9a`). |
| **2 + 3** | `RGBCam` | UVC Video | `EP 0x84` Isochronous (`MJPEG` `1600x1200`). |
| **4** | `HID Interface` | USB HID | 1024-byte bidirectional command channel (`EP 0x01` OUT / `EP 0x85` IN, magic `0x5a5a5a5a`). |

### Reverse-Engineered HID Protocol (`Interface 4`)
- **`0x0500` (`CMD_FILE_READ`)**: Reads files directly from the scanner's embedded Linux filesystem (`/data/camparam/camparam.yaml`, `Q.bin`, `LC_RT.bin`, `Distort.bin`, `Pl.bin`, `Prgb.bin`, `mapparamL.bin`, `mapparamR.bin`, `metroExtra.bin`).
- **`0x0101` / `sub=0x1000` (`CMD_SHELL`)**: Executes shell commands on the scanner (4-byte length prefix at offset 40, null-terminated command at offset 44), primarily writing registers to `/dev/rk_preisp`, `/dev/rk_preisp_1`, and `/dev/rk_preisp_2`:
  - `0x702 <w> <h>`: Sensor resolution (`800 600` or `1600 1200`)
  - `0x910 <us>` / `0x911 <us>`: Depth / laser exposure in microseconds
  - `0xa04` / `0xa05` / `0x705`: Gain & HDR parameters
  - `0xb01 <0|1>`, `0xb03 <0|1>`, `0x3001 7`, `0x48d <power>`, `0xb07 58`, `0xb08 1406`: Blue laser emitter control
  - `0xb05 <0|1>`: Structured-light projector enable
  - `0xb04 1` / `0x484 1`: Frame/stream trigger
- **`0x0104` (`CMD_IMU`)**: Queries IMU status and firmware version (`imu&get_IMUStatus`, `imu&get_IMUVersion`).

---

## Installation (Linux)

1. **Install udev rules** so non-root users can access the HID and USB interfaces:
   ```bash
   sudo cp udev/99-revopoint-metrox.rules /etc/udev/rules.d/
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```

2. **Install the package and dependencies**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e .
   ```
   *(Or `pip install -r requirements.txt` and run `python3 metrox_cli.py ...` directly.)*

3. **Connect the MetroX** with its **12V power adapter** directly to a native **USB 3.0+** port (avoid unpowered hubs).

---

## CLI Usage

```bash
# Check V4L2 /dev/video* nodes, USB speed ('super-speed'), and IMU status
metrox info

# Download all factory calibration files from the scanner into calib/
metrox dump-calib -o calib/

# Configure Full-Field mode and capture 3 stacked Y16 frames (depth + IR left + IR right) via V4L2
metrox capture --mode full-field --width 800 --height 600 --frames 3 -o out_frames/

# Configure Blue Laser mode (7000us exposure, laser power 255) and capture frames
metrox capture --mode laser --width 1600 --height 1200 --exposure 7000 --frames 3 -o out_frames/

# Rectify a captured stereo pair and export a .ply point cloud (viewable in CloudCompare / MeshLab / Blender)
metrox reconstruct out_frames/frame_001_left.npy out_frames/frame_001_right.npy --calib calib/camparam.yaml -o cloud.ply

# Extract calibration files offline from a Windows USBPcap .pcapng capture
metrox pcap-calib capture.pcapng -o extracted_calib/
```

---

## Repository Layout

- `metrox_linux/protocol.py` — USB IDs, HID packet builders/parsers, UVC XU init, and `/dev/rk_preisp` helpers.
- `metrox_linux/calibration.py` — OpenCV `camparam.yaml` parser, binary matrix reader, `.pcapng` calibration extractor, stereo rectification + `.ply` point-cloud reconstruction.
- `metrox_linux/device.py` — `MetroXDevice` (`pyusb` HID + UVC XU control), V4L2 `/dev/video*` discovery, and OpenCV `Y16` depth/stereo frame capture.
- `metrox_linux/uvc_libusb.py` — Experimental pure-`libusb` UVC Isochronous reader (for headless environments without `uvcvideo`).
- `metrox_cli.py` — Command-line interface (`metrox`).
- `udev/99-revopoint-metrox.rules` — Linux udev permissions rule.
- `tests/test_protocol_and_calib.py` — Offline unit tests for packet framing and calibration parsing.

---

## Verified Status

- **Verified live on Ubuntu (`uvcvideo` + `/dev/video0`)**:
  - `metrox info` & `metrox dump-calib`: Downloads all 9 factory calibration files from `/data/camparam/`.
  - `metrox capture --mode full-field`: Captures live `600x800` `uint16` on-board depth maps + `600x800` `uint8` stereo IR left/right pairs.
  - `metrox reconstruct`: Rectifies the vertical-baseline stereo pair and writes `.ply` point clouds (`456,471` points on test capture).
- **Experimental / Next**:
  - Dedicated blue-laser-line center extraction + multi-frame ICP/TSDF fusion for high-precision laser scanning.
