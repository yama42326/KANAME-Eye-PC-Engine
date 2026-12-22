"""RTSP受信 -> NVDEC -> GPU remap -> YOLO (person, car) + 枠描画 -> NVENC -> MediaMTX (映像はGPUから下ろさない)。

使い方: CUDA_VISIBLE_DEVICES=0 python gpu_remap_yolo_rtsp.py 1      (1 = camera_id, 0101)
"""
import json
import os
import sys
import time

import cv2
import gi
import numpy as np
import PyNvVideoCodec as nvc
import torch
import torch.nn.functional as F

gi.require_version("Gst", "1.0")
gi.require_version("GstApp", "1.0")
from gi.repository import Gst, GstApp  # noqa: E402,F401
from ultralytics import YOLO  # noqa: E402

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


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("YOLO_MODEL", os.path.join(BASE_DIR, "yolo26l_imgsz640_fp16.engine"))
INFER_FPS = float(os.environ.get("INFER_FPS", "5"))
CONF = float(os.environ.get("CONF", "0.25"))
CLASSES = {0: ("person", (182, 30, 12)), 2: ("car", (169, 37, 183))}  # 名前, (Y, U, V)
NW, NH, SIZE = 360, 640, 640
PAD = (SIZE - NW) // 2


def yolo_input(buf):
    """NV12 (GPU) -> 1x3x640x640 RGB (0~1、フルレンジ BT.709)。"""
    y = buf[:H][None, None].float()
    uv = buf[H:].reshape(H // 2, W // 2, 2).permute(2, 0, 1)[None].float() - 128
    y = F.interpolate(y, (NH, NW), mode="area")
    uv = F.interpolate(uv, (NH, NW), mode="area")
    u, v = uv[:, :1], uv[:, 1:]
    rgb = torch.cat([y + 1.5748 * v, y - 0.1873 * u - 0.4681 * v, y + 1.8556 * u], 1).clamp_(0, 255) / 255
    return F.pad(rgb, (PAD, SIZE - NW - PAD, 0, 0), value=114 / 255)


def detect(model, buf):
    res = model.predict(yolo_input(buf), imgsz=SIZE, conf=CONF, classes=list(CLASSES),
                        half=True, device=0, verbose=False)[0]
    scale = W / NW
    dets = []
    for x1, y1, x2, y2, _, cls in res.boxes.data.tolist():
        x1, x2 = [int(min(max((x - PAD) * scale, 0), W - 1)) & ~1 for x in (x1, x2)]
        y1, y2 = [int(min(max(y * scale, 0), H - 1)) & ~1 for y in (y1, y2)]
        if x2 > x1 and y2 > y1:
            dets.append((x1, y1, x2, y2, int(cls)))
    return dets


def make_labels():
    """クラス名の文字画像を起動時に1回だけ作る。"""
    labels = {}
    for cls, (name, _) in CLASSES.items():
        img = np.zeros((48, 160), np.uint8)
        cv2.putText(img, name, (6, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 255, 3)
        labels[cls] = torch.from_numpy(img).cuda() > 127
    return labels


def draw(buf, dets, labels, t=6):
    y = buf[:H]
    uv = buf[H:].reshape(H // 2, W // 2, 2)

    def fill(x1, y1, x2, y2, color):
        y[y1:y2, x1:x2] = color[0]
        uv[y1 // 2:y2 // 2, x1 // 2:x2 // 2, 0] = color[1]
        uv[y1 // 2:y2 // 2, x1 // 2:x2 // 2, 1] = color[2]

    for x1, y1, x2, y2, cls in dets:
        color = CLASSES[cls][1]
        fill(x1, y1, x2, min(y1 + t, H), color)
        fill(x1, max(y2 - t, 0), x2, y2, color)
        fill(x1, y1, min(x1 + t, W), y2, color)
        fill(max(x2 - t, 0), y1, x2, y2, color)
        lh, lw = labels[cls].shape
        lx, ly = min(x1, W - lw), max(y1 - lh, 0)
        fill(lx, ly, lx + lw, ly + lh, color)
        y[ly:ly + lh, lx:lx + lw][labels[cls]] = 0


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
    model = YOLO(MODEL_PATH, task="detect")
    labels = make_labels()
    with torch.inference_mode():  # ウォームアップ
        out.buf.zero_()
        detect(model, out.buf)
    every = max(1, round(FPS / INFER_FPS))
    dets, frame_no = [], 0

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
                    if frame_no % every == 0:
                        dets = detect(model, out.buf)  # 枠を描く前の映像で推論
                    frame_no += 1
                    draw(out.buf, dets, labels)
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
