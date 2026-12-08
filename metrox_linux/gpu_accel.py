"""Vendor-agnostic Vulkan compute acceleration (via wgpu) for MetroX laser ridge extraction."""

from __future__ import annotations

from typing import Optional

import numpy as np

_SHADER_PASS1 = """
struct Params {
    w: u32,
    h: u32,
    pad: u32,
    r_nms: i32,
    thresh: f32,
    min_raw: u32,
    half_w: i32,
    has_mask: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> img_packed: array<u32>;
@group(0) @binding(2) var<storage, read> mask_packed: array<u32>;
@group(0) @binding(3) var<storage, read_write> f_out: array<f32>;
@group(0) @binding(4) var<storage, read_write> flag_out: array<u32>;

fn get_img_u8(idx: u32) -> u32 {
    let word = img_packed[idx >> 2u];
    let shift = (idx & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

fn get_mask_u8(idx: u32) -> u32 {
    let word = mask_packed[idx >> 2u];
    let shift = (idx & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.w || y >= params.h) {
        return;
    }
    let idx = y * params.w + x;
    if (y < params.pad || y >= params.h - params.pad) {
        f_out[idx] = 0.0;
        flag_out[idx] = 0u;
        return;
    }
    let raw = f32(get_img_u8(idx));
    let v0 = f32(get_img_u8((y - params.pad) * params.w + x));
    let v1 = f32(get_img_u8((y - params.pad + 1u) * params.w + x));
    let v2 = f32(get_img_u8((y + params.pad - 1u) * params.w + x));
    let v3 = f32(get_img_u8((y + params.pad) * params.w + x));
    let vmin = min(min(v0, v1), min(v2, v3));
    let vmax = max(max(v0, v1), max(v2, v3));
    let bg = (v0 + v1 + v2 + v3 - vmin - vmax) * 0.5;
    let both_bg = max(min(v0, v1), min(v2, v3));
    var f_val = max(raw - bg, 0.0);
    if (params.has_mask != 0u && get_mask_u8(idx) > 0u) {
        f_val = 0.0;
    }
    f_out[idx] = f_val;
    let ok_raw = (raw - both_bg) >= 5.0 && u32(raw) >= params.min_raw;
    flag_out[idx] = select(0u, 1u, ok_raw);
}
"""

_SHADER_PASS2 = """
struct Params {
    w: u32,
    h: u32,
    pad: u32,
    r_nms: i32,
    thresh: f32,
    min_raw: u32,
    half_w: i32,
    has_mask: u32,
};

struct Peak {
    x: u32,
    ysub: f32,
    val: f32,
};

struct PeakBuffer {
    count: atomic<u32>,
    peaks: array<Peak>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> img_packed: array<u32>;
@group(0) @binding(2) var<storage, read> f_in: array<f32>;
@group(0) @binding(3) var<storage, read> flag_in: array<u32>;
@group(0) @binding(4) var<storage, read_write> out_buf: PeakBuffer;

fn get_img(idx: u32) -> u32 {
    let word = img_packed[idx >> 2u];
    let shift = (idx & 3u) * 8u;
    return (word >> shift) & 0xFFu;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= params.w || y < params.pad || y >= params.h - params.pad) {
        return;
    }
    let idx = y * params.w + x;
    if (flag_in[idx] == 0u) {
        return;
    }
    let f_val = f_in[idx];
    if (f_val < params.thresh) {
        return;
    }
    let yi = i32(y);
    let hi = i32(params.h);
    let r = params.r_nms;
    var dy: i32 = -r;
    loop {
        if (dy > r) { break; }
        let ny = yi + dy;
        if (ny >= 0 && ny < hi) {
            let nf = f_in[u32(ny) * params.w + x];
            if (nf > f_val) {
                return;
            }
            if (dy == -1 && nf == f_val && y > params.pad && flag_in[u32(ny) * params.w + x] != 0u) {
                return;
            }
        }
        dy = dy + 1;
    }

    // Zero-flank-bounded sub-pixel centroid
    var wsum: f32 = f_val;
    var ywsum: f32 = f_val * f32(y);
    let cut = 0.15 * f_val;
    var step: i32 = 1;
    loop {
        if (step > params.half_w) { break; }
        let uy = yi - step;
        if (uy < 0) { break; }
        let uidx = u32(uy) * params.w + x;
        if (get_img(uidx) == 0u || f_in[uidx] <= cut) { break; }
        let wf = f_in[uidx];
        wsum = wsum + wf;
        ywsum = ywsum + wf * f32(uy);
        step = step + 1;
    }
    step = 1;
    loop {
        if (step > params.half_w) { break; }
        let dy2 = yi + step;
        if (dy2 >= hi) { break; }
        let didx = u32(dy2) * params.w + x;
        if (get_img(didx) == 0u || f_in[didx] <= cut) { break; }
        let wf = f_in[didx];
        wsum = wsum + wf;
        ywsum = ywsum + wf * f32(dy2);
        step = step + 1;
    }
    let ysub = ywsum / max(wsum, 1e-6);
    let slot = atomicAdd(&out_buf.count, 1u);
    if (slot < 65536u) {
        out_buf.peaks[slot] = Peak(x, ysub, f_val);
    }
}
"""


class VulkanLaserExtractor:
    """Cross-vendor Vulkan compute accelerator (wgpu) for laser ridge peak & centroid extraction."""

    def __init__(self, prefer_discrete: bool = True) -> None:
        import wgpu

        adapters = wgpu.gpu.enumerate_adapters_sync()
        if not adapters:
            raise RuntimeError("No Vulkan/wgpu adapters available")
        chosen = adapters[0]
        if prefer_discrete:
            for a in adapters:
                if "DiscreteGPU" in str(a.info.get("adapter_type", "")):
                    chosen = a
                    break
        else:
            for a in adapters:
                if "IntegratedGPU" in str(a.info.get("adapter_type", "")):
                    chosen = a
                    break
        self.adapter_name = str(chosen.summary)
        self.device = chosen.request_device_sync()
        self.queue = self.device.queue
        self._m1 = self.device.create_shader_module(code=_SHADER_PASS1)
        self._m2 = self.device.create_shader_module(code=_SHADER_PASS2)
        self._p1 = self.device.create_compute_pipeline(
            layout="auto", compute={"module": self._m1, "entry_point": "main"}
        )
        self._p2 = self.device.create_compute_pipeline(
            layout="auto", compute={"module": self._m2, "entry_point": "main"}
        )
        self._alloc_shape: Optional[tuple[int, int]] = None
        self._bufs: dict[str, object] = {}

    def _ensure_buffers(self, w: int, h: int) -> None:
        import wgpu

        if self._alloc_shape == (w, h):
            return
        n_px = w * h
        img_bytes = ((n_px + 3) // 4) * 4
        # Max 65536 peaks * 12 bytes + 4 bytes count (padded to 16)
        peak_bytes = 16 + 65536 * 12
        self._bufs = {
            "params": self.device.create_buffer(
                size=32, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST
            ),
            "img": self.device.create_buffer(
                size=img_bytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
            ),
            "mask": self.device.create_buffer(
                size=img_bytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST
            ),
            "f": self.device.create_buffer(
                size=n_px * 4, usage=wgpu.BufferUsage.STORAGE
            ),
            "flag": self.device.create_buffer(
                size=n_px * 4, usage=wgpu.BufferUsage.STORAGE
            ),
            "peaks": self.device.create_buffer(
                size=peak_bytes, usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_SRC | wgpu.BufferUsage.COPY_DST
            ),
            "read": self.device.create_buffer(
                size=peak_bytes, usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST
            ),
        }
        self._bg1 = self.device.create_bind_group(
            layout=self._p1.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self._bufs["params"]}},
                {"binding": 1, "resource": {"buffer": self._bufs["img"]}},
                {"binding": 2, "resource": {"buffer": self._bufs["mask"]}},
                {"binding": 3, "resource": {"buffer": self._bufs["f"]}},
                {"binding": 4, "resource": {"buffer": self._bufs["flag"]}},
            ],
        )
        self._bg2 = self.device.create_bind_group(
            layout=self._p2.get_bind_group_layout(0),
            entries=[
                {"binding": 0, "resource": {"buffer": self._bufs["params"]}},
                {"binding": 1, "resource": {"buffer": self._bufs["img"]}},
                {"binding": 2, "resource": {"buffer": self._bufs["f"]}},
                {"binding": 3, "resource": {"buffer": self._bufs["flag"]}},
                {"binding": 4, "resource": {"buffer": self._bufs["peaks"]}},
            ],
        )
        self._alloc_shape = (w, h)

    def extract_peaks(
        self,
        img: np.ndarray,
        exclude_mask: Optional[np.ndarray],
        thresh: float,
        min_raw: int,
        pad: int,
        r_nms: int,
        half_w: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (xs_u32, ysubs_f32, vals_f32) for all laser ridge peaks using Vulkan compute."""
        h, w = img.shape[:2]
        self._ensure_buffers(w, h)

        params_arr = np.array(
            [(w, h, pad, r_nms, float(thresh), int(min_raw), int(half_w), 1 if exclude_mask is not None else 0)],
            dtype=np.dtype([
                ("w", "<u4"), ("h", "<u4"), ("pad", "<u4"), ("r_nms", "<i4"),
                ("thresh", "<f4"), ("min_raw", "<u4"), ("half_w", "<i4"), ("has_mask", "<u4"),
            ]),
        )
        self.queue.write_buffer(self._bufs["params"], 0, params_arr.tobytes())

        img_flat = np.ascontiguousarray(img, dtype=np.uint8).ravel()
        rem = (-len(img_flat)) % 4
        if rem:
            img_flat = np.pad(img_flat, (0, rem))
        self.queue.write_buffer(self._bufs["img"], 0, img_flat.data)

        if exclude_mask is not None:
            m_flat = np.ascontiguousarray(exclude_mask, dtype=np.uint8).ravel()
            if rem:
                m_flat = np.pad(m_flat, (0, rem))
            self.queue.write_buffer(self._bufs["mask"], 0, m_flat.data)

        # Reset atomic peak counter to 0
        self.queue.write_buffer(self._bufs["peaks"], 0, b"\x00\x00\x00\x00")

        enc = self.device.create_command_encoder()
        gx = (w + 15) // 16
        gy = (h + 15) // 16
        c1 = enc.begin_compute_pass()
        c1.set_pipeline(self._p1)
        c1.set_bind_group(0, self._bg1)
        c1.dispatch_workgroups(gx, gy, 1)
        c1.end()

        c2 = enc.begin_compute_pass()
        c2.set_pipeline(self._p2)
        c2.set_bind_group(0, self._bg2)
        c2.dispatch_workgroups(gx, gy, 1)
        c2.end()

        enc.copy_buffer_to_buffer(self._bufs["peaks"], 0, self._bufs["read"], 0, 16 + 65536 * 12)
        self.queue.submit([enc.finish()])

        self._bufs["read"].map_sync("READ")
        try:
            raw_mv = self._bufs["read"].read_mapped()
            cnt = min(int(np.frombuffer(raw_mv[:4], dtype=np.uint32)[0]), 65536)
            if cnt == 0:
                return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
            peak_dt = np.dtype([("x", "<u4"), ("ysub", "<f4"), ("val", "<f4")])
            arr = np.frombuffer(raw_mv[4 : 4 + cnt * 12], dtype=peak_dt).copy()
        finally:
            self._bufs["read"].unmap()

        return arr["x"].astype(np.int32), arr["ysub"], arr["val"]


_VULKAN_INSTANCE: Optional[VulkanLaserExtractor] = None
_VULKAN_FAILED = False


def get_vulkan_extractor() -> Optional[VulkanLaserExtractor]:
    """Lazily initialize singleton VulkanLaserExtractor, returning None if Vulkan/wgpu is unavailable."""
    global _VULKAN_INSTANCE, _VULKAN_FAILED
    if _VULKAN_FAILED:
        return None
    if _VULKAN_INSTANCE is None:
        try:
            _VULKAN_INSTANCE = VulkanLaserExtractor()
        except Exception:
            _VULKAN_FAILED = True
            return None
    return _VULKAN_INSTANCE
