"""RTSP受信 -> NVDEC -> GPU remap -> NVENC -> MediaMTX (映像はGPUから下ろさない)。

使い方: CUDA_VISIBLE_DEVICES=0 python gpu_remap_rtsp.py 1      (1 = camera_id, 0101)
"""
import json
import os
import sys
import time

import gi
import numpy as np
import PyNvVideoCodec as nvc
import torch
import torch.nn.functional as F

gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")
from gi.repository import Gst, GstApp  # noqa: E402,F401

W, H, FPS = 2160, 3840, 25
BITRATE = int(os.environ.get("OUT_BITRATE_KBPS", "10000")) * 1000
CONFIG = os.environ.get(
    "TRANSFORM_CONFIG",
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "camera_transform_config_feature_panorama_stitching_seam_codex2.json"),
)


def make_grid(cfg, out_w, out_h):
    x0 = cfg.get("crop_x_min", 0)
    x1 = cfg.get("crop_x_max", cfg["output_width"])
    Mi = torch.linalg.inv(torch.tensor(cfg["local_homography_matrix"], dtype=torch.float64))
    xs = x0 + (torch.arange(out_w, dtype=torch.float64) + 0.5) * (x1 - x0) / out_w - 0.5
    ys = (torch.arange(out_h, dtype=torch.float64) + 0.5) * cfg["output_height"] / out_h - 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    p = torch.stack([xx, yy, torch.ones_like(xx)], dim=-1) @ Mi.T
    sx, sy = p[..., 0] / p[..., 2], p[..., 1] / p[..., 2]
    grid = torch.stack([(sx + 0.5) / W * 2 - 1, (sy + 0.5) / H * 2 - 1], dim=-1)
    return grid.float().unsqueeze(0).cuda()


class Plane:
    def __init__(self, shape, strides, ptr):
        self.__cuda_array_interface__ = {
            "shape": shape, "strides": strides, "typestr": "|u1", "data": (ptr, False), "version": 3,
        }


class NV12Frame:
    def __init__(self):
        self.buf = torch.empty((H * 3 // 2, W), dtype=torch.uint8, device="cuda")
        ptr = self.buf.data_ptr()
        self.planes = [Plane((H, W, 1), (W, 1, 1), ptr), Plane((H // 2, W // 2, 2), (W, 2, 1), ptr + W * H)]

    def cuda(self):
        return self.planes


def sample_grid(src, grid):
    return F.grid_sample(src, grid, mode="nearest", padding_mode="zeros", align_corners=False)


def check_bus(pipeline, name):
    msg = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
    if msg is not None:
        text = msg.parse_error()[0].message if msg.type == Gst.MessageType.ERROR else "EOS"
        raise RuntimeError(f"{name}: {text}")


def main():
    camera_id = int(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("TARGET_CAMERA_ID", "1"))
    ch = f"{camera_id + 100:04d}"
    url_in = f"rtsp://192.168.10.148:554/cvcam/{ch}/stream1"
    url_out = f"rtsp://127.0.0.1:8554/out/{ch}"

    with open(CONFIG, encoding="utf-8") as f:
        cfg = next(c for c in json.load(f)["cameras"] if c["camera_id"] == camera_id)
    grid_y = make_grid(cfg, W, H)
    grid_uv = make_grid(cfg, W // 2, H // 2)

    dec = nvc.CreateDecoder(gpuid=0, codec=nvc.cudaVideoCodec.HEVC, usedevicememory=True)
    enc = nvc.CreateEncoder(W, H, "NV12", False, codec="hevc", preset="P1",
                            tuning_info="ultra_low_latency", bitrate=BITRATE, fps=FPS, gop=FPS)
    out = NV12Frame()

    Gst.init(None)
    pin = Gst.parse_launch(
        f"rtspsrc location={url_in} protocols=tcp latency=100 ! application/x-rtp,media=video ! "
        "rtph265depay ! h265parse config-interval=-1 ! video/x-h265,stream-format=byte-stream,alignment=au ! "
        "appsink name=sink max-buffers=50 drop=false sync=false")
    pout = Gst.parse_launch(
        "appsrc name=src is-live=true format=time do-timestamp=true ! "
        f"video/x-h265,stream-format=byte-stream,alignment=au,framerate={FPS}/1 ! "
        f"h265parse config-interval=-1 ! rtspclientsink location={url_out} protocols=tcp latency=0")
    sink, src = pin.get_by_name("sink"), pout.get_by_name("src")
    pout.set_state(Gst.State.PLAYING)
    pin.set_state(Gst.State.PLAYING)
    print(f"[{ch}] {url_in} -> {url_out}", flush=True)

    count, pts, ready = 0, 0, False
    t_stat = t_last = time.monotonic()
    try:
        with torch.inference_mode():
            while True:
                check_bus(pin, "input")
                check_bus(pout, "output")
                smp = sink.try_pull_sample(Gst.SECOND)
                if smp is None:
                    if time.monotonic() - t_last > 10:
                        raise RuntimeError("input: 10秒間データがありません")
                    continue
                t_last = time.monotonic()

                buf = smp.get_buffer()
                data = np.frombuffer(buf.extract_dup(0, buf.get_size()), dtype=np.uint8)
                packet = nvc.PacketData()
                packet.bsl_data = data.ctypes.data
                packet.bsl = data.size
                packet.pts = pts
                pts += 1

                for frame in dec.Decode(packet):
                    t = torch.from_dlpack(frame)
                    y = t[:H, :W].float()[None, None]
                    uv = t[H:H * 3 // 2, :W].reshape(H // 2, W // 2, 2).permute(2, 0, 1)[None].float() - 128
                    out.buf[:H] = sample_grid(y, grid_y)[0, 0].byte()
                    out.buf[H:] = sample_grid(uv, grid_uv)[0].add_(128).byte().permute(1, 2, 0).reshape(H // 2, W)
                    torch.cuda.synchronize()

                    bitstream = bytes(bytearray(enc.Encode(out)))
                    if bitstream:
                        src.emit("push-buffer", Gst.Buffer.new_wrapped(bitstream))
                    count += 1
                    if not ready:
                        ready = True
                        print(f"[{ch}] 準備完了", flush=True)

                now = time.monotonic()
                if now - t_stat >= 5:
                    print(f"[{ch}] fps={count / (now - t_stat):.1f}", flush=True)
                    count, t_stat = 0, now
    except KeyboardInterrupt:
        pass
    finally:
        pin.set_state(Gst.State.NULL)
        pout.set_state(Gst.State.NULL)


if __name__ == "__main__":
    main()
