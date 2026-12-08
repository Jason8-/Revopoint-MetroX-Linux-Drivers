# Revopoint MetroX Linux (`Revopoint_MetroX_Linux`)

> **Experimental Project:** This is an unofficial, clean-room reverse-engineered, **experimental** userspace Linux utility and scanning suite for the **Revopoint MetroX** 3D scanner (`VID 0x2207`, `PID 0x110c`). It is not affiliated with, endorsed by, or supported by Revopoint. Expect rough edges, breaking changes, and hardware-dependent quirks.

Originally started as a minimal userspace driver, this project has grown into an all-in-one Linux utility providing:
- **Userspace device control** (no custom kernel module required)
- **Interactive local Web UI** (`metrox ui`) with live camera/3D preview, mode switching, exposure/gain tuning, and scan history/PLY export
- **CLI** (`metrox`) for diagnostics, calibration extraction, raw frame capture, and headless 3D turntable scanning
- **3D reconstruction & fusion** via Open3D (Full-Field ICP + Poisson meshing, plus experimental Blue Laser ridge/marker triangulation)
- **Bluetooth Low Energy (BLE) Dual-Axis Turntable control** (`REVO_DUAL_AXIS_TABLE`) with FPS-adaptive rotation speed
- **ROS 2 RGB-D bridge** (`ros2_metrox`) for RTAB-Map integration

---

## How It Works

### 1. Hardware & USB Architecture (No Kernel Module Required)
The MetroX enumerates as a USB 3.2 composite device (`Chishine3d REVO_PRODUCT`, `2207:110c`) with 5 interfaces:

| Interfaces | Name | Type | Details |
| :--- | :--- | :--- | :--- |
| **0 + 1** | `DepthCam` | UVC Video | `EP 0x82` Isochronous (`YUY2`: `800x600`, `1600x1200`; stacked `Y16` `800x1200` containing a `600x800` `uint16` **on-board depth map in `0.01 mm` units** + `600x800` `uint8` **Left/Right IR stereo pair**). Includes UVC Extension Unit `id=4` (`6d1a21c2-7e78-4a3c-ac06-7e434b676f9a`). |
| **2 + 3** | `RGBCam` | UVC Video | `EP 0x84` Isochronous (`MJPEG` `1600x1200`). |
| **4** | `HID Interface` | USB HID | 1024-byte bidirectional command channel (`EP 0x01` OUT / `EP 0x85` IN, magic `0x5a5a5a5a`). |

Standard Linux `uvcvideo` / V4L2 handles video streaming, while `metrox_linux` drives `Interface 4` in userspace via `pyusb` / `libusb`.

### 2. Reverse-Engineered HID Protocol (`Interface 4`)
- **`0x0500` (`CMD_FILE_READ`)**: Reads factory calibration files directly from the scanner's embedded Linux filesystem (`/data/camparam/camparam.yaml`, `Q.bin`, `LC_RT.bin`, `Distort.bin`, `Pl.bin`, `Prgb.bin`, `mapparamL.bin`, `mapparamR.bin`, `metroExtra.bin`).
- **`0x0101` / `sub=0x1000` (`CMD_SHELL`)**: Sends register configuration commands to `/dev/rk_preisp`, `/dev/rk_preisp_1`, and `/dev/rk_preisp_2`:
  - `0x702 <w> <h>`: Sensor resolution (`800 600` or `1600 1200`)
  - `0x910 <us>` / `0x911 <us>`: Depth / laser exposure in microseconds
  - `0xa04` / `0xa05` / `0x705`: Gain & HDR parameters
  - `0xb01 <0|1>`, `0xb03 <0|1>`, `0x3001 7`, `0x48d <power>`, `0xb07 58`, `0xb08 1406`: Blue laser emitter control
  - `0xb05 <0|1>`: Structured-light projector enable
  - `0xb04 1` / `0x484 1`: Frame/stream trigger
- **`0x0104` (`CMD_IMU`)**: Queries IMU status and firmware version (`imu&get_IMUStatus`, `imu&get_IMUVersion`).

### 3. Scanning & Fusion Pipeline
- **Full-Field Mode (`800x600`)**: Uses the scanner's on-board `uint16` depth map (`0.01 mm` units), projects frames into metric 3D point clouds using the factory stereo calibration (`camparam.yaml`), optionally samples color from `RGBCam`, and aligns consecutive frames via Open3D Point-to-Plane ICP (`IncrementalFuser`) with optional Poisson surface meshing.
- **Blue Laser Mode (`800x600` & `1600x1200` 2MP, experimental)**: Extracts sub-pixel laser line ridges and retro-reflective markers from the Left/Right IR stereo pair, aligns frames using marker RANSAC/Kabsch transforms + bundle adjustment, and triangulates laser curves into 3D points.
- **Turntable Automation (BLE)**: Connects to the Revopoint Dual-Axis Turntable (`REVO_DUAL_AXIS_TABLE`) over BLE GATT (`bleak`) and adjusts rotation speed (`18.0–90.0 s/rev`) dynamically based on live capture FPS.

---

## Current Project Status

### Working / Verified
- **Device discovery & control**: V4L2 `/dev/video*` detection, USB 3.0 speed reporting, IMU queries, and HID mode/exposure/gain configuration (`metrox info`).
- **Calibration extraction**: Live download of all 9 factory calibration files from `/data/camparam/` (`metrox dump-calib`) and offline extraction from Windows USBPcap `.pcapng` captures (`metrox pcap-calib`).
- **Full-Field capture & 3D scanning**: Live `600x800` `uint16` depth + `600x800` `uint8` IR stereo capture (`metrox capture`) and multi-frame turntable ICP fusion + Poisson meshing (`metrox scan --mode full-field --mesh`), verified on Ubuntu (`uvcvideo` + `/dev/video0`).
- **Interactive Web UI (`metrox ui`)**: Live camera stream, live 3D point-cloud preview, mode switching (`full-field`, `laser-800`, `laser-2mp`), manual/auto exposure & gain, tracking quality indicators, BLE turntable pairing/control, and `.ply` scan downloads.

### Experimental / Work in Progress
- **Blue Laser multi-frame scanning (`laser-800` / `laser-2mp`)**: Sub-pixel ridge extraction, marker alignment, and bundle adjustment are implemented in `metrox_linux/scanner.py` and actively being tuned for accuracy and tracking stability.
- **Vulkan GPU acceleration (`metrox_linux/gpu_accel.py`)**: Standalone vendor-agnostic `wgpu` compute shader implementation for laser ridge extraction; not yet wired into the main `scanner.py` pipeline.
- **ROS 2 bridge (`ros2_metrox/`)**: Experimental `ament_python` node and RTAB-Map launch file (`metrox_rtabmap.launch.py`).
- **Pure-`libusb` UVC reader (`metrox_linux/uvc_libusb.py`)**: Experimental headless Isochronous UVC reader for environments without `uvcvideo`.

---

## System Requirements & Installation (Linux)

### 1. System Packages (Ubuntu / Debian)
```bash
sudo apt-get update
sudo apt-get install -y python3-venv libusb-1.0-0 v4l-utils
```
*(Ensure your user is in the `video` group or using the udev rule below, and that the Linux `uvcvideo` kernel module is loaded.)*

### 2. Install udev Rules
```bash
sudo cp udev/99-revopoint-metrox.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

### 3. Install Python Package & Open3D
```bash
python3 -m venv .venv
source .venv/bin/activate

# Base utility + V4L2 capture + Web UI + BLE turntable support:
pip install -e .

# With Open3D 3D fusion, ICP registration & Poisson meshing ('metrox scan' / Web UI scanning):
pip install -e ".[scan]"
```

### 4. Connect the Hardware
- Plug in the MetroX's **12V power adapter** (required for enumeration).
- Connect the USB-C data cable directly to a native **USB 3.0+** port.
- If running inside a **KVM / Unraid VM**, set the VM USB Controller to **USB 3.0 (`qemu-xhci`)** and pass through `2207:110c` (`REVO_PRODUCT`).

---

## Usage

### Web UI (Recommended)
```bash
metrox ui --port 8080
# Open http://<host-or-vm-ip>:8080 in your browser
```

### CLI
```bash
# 1. Check V4L2 /dev/video* nodes, USB speed ('super-speed' / 'high-speed'), and IMU status
metrox info

# 2. Download all factory calibration files from the scanner into calib/
metrox dump-calib -o calib/

# 3. Run a headless multi-frame 3D turntable scan and export point cloud + Poisson mesh
metrox scan --mode full-field --frames 30 --interval 0.35 --voxel 0.8 --mesh -o scan_out/
# Outputs: scan_out/scan_cloud.ply and scan_out/scan_mesh.ply (open in CloudCompare, MeshLab, or Blender)

# 4. Capture raw stacked Y16 frames (depth_u16 + ir_left_u8 + ir_right_u8) to .npy files
metrox capture --mode full-field --width 800 --height 600 --exposure 15000 --gain 5 --frames 3 -o out_frames/

# 5. Configure Blue Laser mode (7000us exposure) and capture frames
metrox capture --mode laser --width 1600 --height 1200 --exposure 7000 --frames 3 -o out_frames/

# 6. Rectify a single stereo IR pair and export a .ply point cloud
metrox reconstruct out_frames/frame_001_left.npy out_frames/frame_001_right.npy --calib calib/camparam.yaml -o cloud.ply

# 7. Extract calibration files offline from a Windows USBPcap .pcapng capture
metrox pcap-calib capture.pcapng -o extracted_calib/
```

---

## Repository Layout

- `metrox_cli.py` — Command-line interface (`metrox`).
- `metrox_linux/protocol.py` — USB IDs, HID packet builders/parsers, UVC XU init, and `/dev/rk_preisp` helpers.
- `metrox_linux/device.py` — `MetroXDevice` (`pyusb` HID + UVC XU control), V4L2 `/dev/video*` discovery, and OpenCV `Y16` depth/stereo frame capture.
- `metrox_linux/calibration.py` — OpenCV `camparam.yaml` & RGB calibration parsers, binary matrix reader, `.pcapng` calibration extractor, and stereo `.ply` reconstruction.
- `metrox_linux/stereo.py` — Stereo rectification and disparity/depth helper (`MetroXStereoProcessor`).
- `metrox_linux/scanner.py` — `IncrementalFuser`, Open3D `0.01 mm` depth-to-pointcloud projection, multi-scale Point-to-Plane ICP, Poisson meshing, and experimental laser ridge + marker tracking pipeline.
- `metrox_linux/web_ui.py` — Local HTTP Web UI (`metrox ui`) for live preview, mode switching, scanning, turntable control, and `.ply` downloads.
- `metrox_linux/bluetooth.py` — BLE GATT client (`RevopointTurntableClient`) for the Revopoint Dual-Axis Turntable.
- `metrox_linux/gpu_accel.py` — Experimental Vulkan (`wgpu`) compute shader laser ridge extractor.
- `metrox_linux/uvc_libusb.py` — Experimental pure-`libusb` UVC Isochronous reader (for headless environments without `uvcvideo`).
- `ros2_metrox/` — Experimental ROS 2 RGB-D bridge package and RTAB-Map launch file.
- `scan_open3d.py` — Standalone Open3D TSDF/ICP test harness (`--live`, `--frames-dir`, `--synthetic`).
- `scripts/setup_ubuntu_vm.sh` — Helper setup script for Ubuntu 22.04/24.04 VMs.
- `udev/99-revopoint-metrox.rules` — Linux udev permissions rule.
- `tests/test_protocol_and_calib.py` — Offline unit tests for packet framing, calibration parsing, and laser/marker helpers.

---

## License

This project is 100% Free and Open Source Software (FOSS), written from scratch without using any proprietary vendor driver files or SDKs, and is licensed under the **[MIT License](LICENSE)**.
