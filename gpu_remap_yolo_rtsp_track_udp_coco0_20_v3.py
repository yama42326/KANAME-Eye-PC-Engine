"""RTSP受信 -> NVDEC -> GPU remap -> YOLO (COCO 0-20) + 追跡/距離/速度/方向/UDP -> NVENC -> MediaMTX (映像はGPUから下ろさない)。

使い方:
  CUDA_VISIBLE_DEVICES=0 python gpu_remap_yolo_rtsp_track_udp_coco0_20_v3.py 1
  DRAW_RTSP_BBOX=0 python gpu_remap_yolo_rtsp_track_udp_coco0_20_v3.py 1
"""
from __future__ import annotations

import json
import os
from queue import Empty, Queue
import socket
import sys
import threading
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
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "camera_transform_config_feature_panorama_stitching_seam_codex2.json",
    ),
)

SYSTEM_SELECT = os.environ.get("SYSTEM_SELECT", "TONBO")
UDP_SERVER_IPS = [
    ip.strip()
    for ip in os.environ.get("UDP_SERVER_IPS", "192.168.10.241").split(",")
    if ip.strip()
]
UDP_PORT = int(os.environ.get("UDP_PORT", "5007"))


def _env_flag(name: str, default: bool = True) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


DRAW_RTSP_BBOX = _env_flag("DRAW_RTSP_BBOX", False)

# 対地距離・速度算出用パラメータ（必要に応じて環境変数で調整）
SENSOR_WIDTH_MM = float(os.environ.get("SENSOR_WIDTH_MM", "11.16"))
SENSOR_HEIGHT_MM = float(os.environ.get("SENSOR_HEIGHT_MM", "6.26"))
FOCAL_LENGTH_MM = float(os.environ.get("FOCAL_LENGTH_MM", "25.0"))
CAMERA_HEIGHT_M = float(os.environ.get("CAMERA_HEIGHT_M", "15.0"))
CAMERA_TILT_DEG = float(os.environ.get("CAMERA_TILT_DEG", "4.0"))

# カメラは90度回転して設置: 画像の縦 (H) はセンサーの長辺 (幅) に対応する
FY = FOCAL_LENGTH_MM * (H / SENSOR_WIDTH_MM)
CY = H / 2.0

# 速度・方向・静止判定パラメータ
STATIC_WINDOW_SEC = float(os.environ.get("STATIC_WINDOW_SEC", "1.2"))
STATIC_MAX_DISP_PX = float(os.environ.get("STATIC_MAX_DISP_PX", "20.0"))
DIR_WINDOW_SEC = float(os.environ.get("DIR_WINDOW_SEC", "1.0"))
DIR_MIN_DISP_PX = float(os.environ.get("DIR_MIN_DISP_PX", "16.0"))
MIN_SPEED_KMH = float(os.environ.get("MIN_SPEED_KMH", "1.5"))


def make_grid(cfg: dict, out_w: int, out_h: int) -> torch.Tensor:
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
            "shape": shape,
            "strides": strides,
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
        }


class NV12Frame:
    def __init__(self):
        self.buf = torch.empty((H * 3 // 2, W), dtype=torch.uint8, device="cuda")
        ptr = self.buf.data_ptr()
        self.planes = [
            Plane((H, W, 1), (W, 1, 1), ptr),
            Plane((H // 2, W // 2, 2), (W, 2, 1), ptr + W * H),
        ]

    def cuda(self):
        return self.planes


def sample_grid(src: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    return F.grid_sample(src, grid, mode="nearest", padding_mode="zeros", align_corners=False)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("YOLO_MODEL", os.path.join(BASE_DIR, "yolo26l_imgsz640_fp16.engine"))
INFER_FPS = float(os.environ.get("INFER_FPS", "5"))
CONF = float(os.environ.get("CONF", "0.25"))

# Ultralytics COCO クラス 0 〜 20: class_id -> (label_name, (Y, U, V))
CLASSES: dict[int, tuple[str, tuple[int, int, int]]] = {
    0: ("person", (182, 30, 12)),
    1: ("bicycle", (150, 120, 90)),
    2: ("car", (169, 37, 183)),
    3: ("motorcycle", (140, 140, 110)),
    4: ("airplane", (200, 120, 100)),
    5: ("bus", (120, 160, 140)),
    6: ("train", (130, 110, 150)),
    7: ("truck", (110, 150, 160)),
    8: ("boat", (160, 150, 80)),
    9: ("traffic light", (190, 60, 150)),
    10: ("fire hydrant", (80, 100, 210)),
    11: ("stop sign", (90, 105, 200)),
    12: ("parking meter", (140, 130, 130)),
    13: ("bench", (120, 110, 155)),
    14: ("bird", (210, 115, 135)),
    15: ("cat", (175, 105, 165)),
    16: ("dog", (155, 115, 150)),
    17: ("horse", (115, 125, 145)),
    18: ("sheep", (220, 125, 130)),
    19: ("cow", (105, 130, 140)),
    20: ("elephant", (110, 130, 132)),
}

NW, NH, SIZE = 360, 640, 640
PAD = (SIZE - NW) // 2


def yolo_input(buf: torch.Tensor) -> torch.Tensor:
    """NV12 (GPU) -> 1x3x640x640 RGB (0~1、フルレンジ BT.709)。"""
    y = buf[:H][None, None].float()
    uv = buf[H:].reshape(H // 2, W // 2, 2).permute(2, 0, 1)[None].float() - 128
    y = F.interpolate(y, (NH, NW), mode="area")
    uv = F.interpolate(uv, (NH, NW), mode="area")
    u, v = uv[:, :1], uv[:, 1:]
    rgb = torch.cat([y + 1.5748 * v, y - 0.1873 * u - 0.4681 * v, y + 1.8556 * u], 1).clamp_(0, 255) / 255
    return F.pad(rgb, (PAD, SIZE - NW - PAD, 0, 0), value=114 / 255)


def detect(model: YOLO, buf: torch.Tensor) -> list[tuple[int, int, int, int, int]]:
    res = model.predict(
        yolo_input(buf),
        imgsz=SIZE,
        conf=CONF,
        classes=list(CLASSES),
        half=True,
        device=0,
        verbose=False,
    )[0]
    scale = W / NW
    dets: list[tuple[int, int, int, int, int]] = []
    for x1, y1, x2, y2, _, cls in res.boxes.data.tolist():
        cls_id = int(cls)
        if cls_id not in CLASSES:
            continue
        x1, x2 = [int(min(max((x - PAD) * scale, 0), W - 1)) & ~1 for x in (x1, x2)]
        y1, y2 = [int(min(max(y * scale, 0), H - 1)) & ~1 for y in (y1, y2)]
        if x2 > x1 and y2 > y1:
            dets.append((x1, y1, x2, y2, cls_id))
    return dets


def calculate_ground_distance(px: float, py: float, h_camera: float, tilt_deg: float):
    tilt_rad = np.radians(tilt_deg)
    v_offset = py - CY
    angle_y = np.arctan(v_offset / FY)
    total_angle = tilt_rad + angle_y
    if total_angle <= 0:
        return None, None
    ground_distance = h_camera / np.tan(total_angle)
    direct_distance = float(np.sqrt(ground_distance**2 + h_camera**2))
    return float(ground_distance), direct_distance


def _estimate_ground_xy(fx: float, fy: float, h_camera: float, tilt_deg: float) -> tuple[float, float] | None:
    """足元画像座標 (fx, fy) からカメラ直下基準の平面座標 (X_right_m, Y_forward_m) を近似算出。"""
    g_dist, _ = calculate_ground_distance(fx, fy, h_camera, tilt_deg)
    if g_dist is None or g_dist <= 0.0:
        return None
    cx_img = W / 2.0
    x_right_m = (fx - cx_img) * (g_dist / FY)
    return float(x_right_m), float(g_dist)


class FastTrack:
    """足元基準の履歴・対地変位ベース速度・画面8方位判定を行う軽量トラッカ。"""

    def __init__(self, track_id: int, box_xyxy: tuple[int, int, int, int], cls_id: int, now_s: float):
        self.track_id = track_id
        self.box = box_xyxy  # (x1, y1, x2, y2) in 4K
        self.cls_id = cls_id
        self.age = 1
        self.missed = 0
        self.first_seen_s = now_s
        self.last_seen_s = now_s
        self.last_pos_s = now_s

        fx, fy = self._footpoint(box_xyxy)
        self.last_fx = fx
        self.last_fy = fy
        self.vx_px_s = 0.0
        self.vy_px_s = 0.0
        self.speed_mps_smooth = 0.0
        self._vel_stamp: float | None = None
        self._vel: tuple[float, float] = (0.0, 0.0)

        # 履歴要素: (timestamp_s, foot_x, foot_y)
        self.history: list[tuple[float, float, float]] = [(now_s, fx, fy)]
        self.is_static = False
        self.last_angle_deg: float | None = None

    @staticmethod
    def _footpoint(box) -> tuple[float, float]:
        fx = (box[0] + box[2]) * 0.5
        fy = float(box[3])
        return fx, fy

    @staticmethod
    def _iou(a, b) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        if inter == 0:
            return 0.0
        area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
        area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        return inter / float(area_a + area_b - inter + 1e-6)

    @staticmethod
    def _dist(a, b) -> float:
        af = FastTrack._footpoint(a)
        bf = FastTrack._footpoint(b)
        return float(np.hypot(af[0] - bf[0], af[1] - bf[1]))

    def step_unmatched(self) -> None:
        self.missed += 1

    def _window_samples(self, now_s: float, window_sec: float) -> list[tuple[float, float, float]]:
        cutoff = now_s - max(window_sec, 0.1)
        pts = [p for p in self.history if p[0] >= cutoff]
        if len(pts) >= 2:
            return pts
        return self.history[-2:] if len(self.history) >= 2 else self.history

    def update(self, box_xyxy: tuple[int, int, int, int], now_s: float) -> None:
        fx, fy = self._footpoint(box_xyxy)
        dt = max(now_s - self.last_pos_s, 1e-3)
        inst_vx = (fx - self.last_fx) / dt
        inst_vy = (fy - self.last_fy) / dt

        alpha_v = 0.45
        self.vx_px_s = alpha_v * inst_vx + (1.0 - alpha_v) * self.vx_px_s
        self.vy_px_s = alpha_v * inst_vy + (1.0 - alpha_v) * self.vy_px_s

        self.box = box_xyxy
        self.age += 1
        self.missed = 0
        self.last_seen_s = now_s
        self.last_pos_s = now_s
        self.last_fx = fx
        self.last_fy = fy

        self.history.append((now_s, fx, fy))
        # 最大約5秒分（最大125点）を保持
        if len(self.history) > 125:
            self.history.pop(0)

        # 直近時間窓（STATIC_WINDOW_SEC）内の足元移動量で静止/移動を判定
        win = self._window_samples(now_s, STATIC_WINDOW_SEC)
        if len(win) >= 2 and (win[-1][0] - win[0][0]) >= 0.5:
            disp_px = float(np.hypot(win[-1][1] - win[0][1], win[-1][2] - win[0][2]))
            self.is_static = disp_px < STATIC_MAX_DISP_PX
        else:
            self.is_static = False

    def get_velocity(self, ground_dist_m: float) -> tuple[float, float]:
        """推論で追跡が更新されたときだけ再計算し、それ以外は前回の値を返す。"""
        if self._vel_stamp != self.last_seen_s:
            self._vel = self._compute_velocity(ground_dist_m)
            self._vel_stamp = self.last_seen_s
        return self._vel

    def _compute_velocity(self, ground_dist_m: float) -> tuple[float, float]:
        """対地距離スケールと直近時間窓の変位を組み合わせた速度 (m/s, km/h) を返す。"""
        if self.is_static or self.age < 2 or ground_dist_m <= 0.0:
            self.speed_mps_smooth = 0.0
            return 0.0, 0.0

        win = self._window_samples(self.last_seen_s, STATIC_WINDOW_SEC)
        inst_mps = 0.0
        if len(win) >= 2:
            dt_w = win[-1][0] - win[0][0]
            if dt_w >= 0.15:
                p0 = _estimate_ground_xy(win[0][1], win[0][2], CAMERA_HEIGHT_M, CAMERA_TILT_DEG)
                p1 = _estimate_ground_xy(win[-1][1], win[-1][2], CAMERA_HEIGHT_M, CAMERA_TILT_DEG)
                if p0 is not None and p1 is not None:
                    ground_disp_m = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
                    inst_mps = ground_disp_m / dt_w

        if inst_mps <= 0.0:
            speed_px_s = float(np.hypot(self.vx_px_s, self.vy_px_s))
            if speed_px_s < 1.0:
                self.speed_mps_smooth = 0.0
                return 0.0, 0.0
            inst_mps = speed_px_s * (ground_dist_m / FY)

        alpha_s = 0.5
        self.speed_mps_smooth = alpha_s * inst_mps + (1.0 - alpha_s) * self.speed_mps_smooth
        kmh = self.speed_mps_smooth * 3.6
        if kmh < MIN_SPEED_KMH:
            return 0.0, 0.0

        return round(self.speed_mps_smooth, 2), round(kmh, 1)

    def get_direction(self, velocity_kmh: float) -> tuple[str, float | None]:
        """画面座標系（+X=East, +Y=South）基準の8方位と角度(deg)を返す。低速・静止時はStationary。"""
        if self.is_static or velocity_kmh <= 0.0 or len(self.history) < 2:
            self.last_angle_deg = None
            return "Stationary", None

        win = self._window_samples(self.last_seen_s, DIR_WINDOW_SEC)
        if len(win) >= 2 and (win[-1][0] - win[0][0]) >= 0.15:
            dx = win[-1][1] - win[0][1]
            dy = win[-1][2] - win[0][2]
        else:
            dx = self.vx_px_s
            dy = self.vy_px_s

        if float(np.hypot(dx, dy)) < DIR_MIN_DISP_PX:
            return "Stationary", None

        angle = float(np.degrees(np.arctan2(dy, dx)) % 360.0)
        # 8方位境界付近のチラつきを抑える微弱ヒステリシス
        if self.last_angle_deg is not None:
            diff = abs(((angle - self.last_angle_deg + 180.0) % 360.0) - 180.0)
            if diff < 3.0:
                angle = self.last_angle_deg
            else:
                self.last_angle_deg = angle
        else:
            self.last_angle_deg = angle

        sectors = [
            "East", "South-East", "South", "South-West",
            "West", "North-West", "North", "North-East",
        ]
        idx = int((angle + 22.5) / 45.0) % 8
        return sectors[idx], round(angle, 1)


class LightweightTracker:
    def __init__(self, max_missed: int = 5, iou_thresh: float = 0.25, max_dist_px: float = 240.0):
        self.max_missed = max_missed
        self.iou_thresh = iou_thresh
        self.max_dist_px = max_dist_px
        self.next_id = 0
        self.tracks: list[FastTrack] = []

    def _dynamic_max_dist(self, trk: FastTrack, box: tuple[int, int, int, int]) -> float:
        w1, h1 = max(1, trk.box[2] - trk.box[0]), max(1, trk.box[3] - trk.box[1])
        w2, h2 = max(1, box[2] - box[0]), max(1, box[3] - box[1])
        diag = max(float(np.hypot(w1, h1)), float(np.hypot(w2, h2)))
        dt = max(trk.missed + 1, 1) * (1.0 / max(INFER_FPS, 1.0))
        pred_move = float(np.hypot(trk.vx_px_s, trk.vy_px_s)) * dt
        return max(self.max_dist_px, diag * 1.15, pred_move * 1.4)

    def update(self, dets: list[tuple[int, int, int, int, int]], now_s: float) -> list[FastTrack]:
        matched_t: set[int] = set()
        matched_d: set[int] = set()
        pairs: list[tuple[float, int, int]] = []

        for ti, trk in enumerate(self.tracks):
            for di, (x1, y1, x2, y2, cls_id) in enumerate(dets):
                if trk.cls_id != cls_id:
                    continue
                box = (x1, y1, x2, y2)
                max_d = self._dynamic_max_dist(trk, box)
                iou = FastTrack._iou(trk.box, box)
                dist = FastTrack._dist(trk.box, box)
                if iou >= self.iou_thresh or dist <= max_d:
                    score = iou - (dist / max(max_d, 1.0)) * 0.25
                    pairs.append((score, ti, di))

        pairs.sort(key=lambda item: item[0], reverse=True)
        for _, ti, di in pairs:
            if ti in matched_t or di in matched_d:
                continue
            matched_t.add(ti)
            matched_d.add(di)
            x1, y1, x2, y2, _ = dets[di]
            self.tracks[ti].update((x1, y1, x2, y2), now_s)

        for ti, trk in enumerate(self.tracks):
            if ti not in matched_t:
                trk.step_unmatched()

        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]

        for di, (x1, y1, x2, y2, cls_id) in enumerate(dets):
            if di not in matched_d:
                self.tracks.append(FastTrack(self.next_id, (x1, y1, x2, y2), cls_id, now_s))
                self.next_id += 1

        return [t for t in self.tracks if t.missed == 0]


def make_labels():
    """クラス名の文字画像を起動時に1回だけ作る。"""
    labels = {}
    for cls, (name, _) in CLASSES.items():
        img = np.zeros((48, 260), np.uint8)
        cv2.putText(img, name, (6, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 255, 2)
        labels[cls] = torch.from_numpy(img).cuda() > 127
    return labels


def draw(buf: torch.Tensor, dets, labels, t: int = 6) -> None:
    y = buf[:H]
    uv = buf[H:].reshape(H // 2, W // 2, 2)

    def fill(x1, y1, x2, y2, color):
        if x2 <= x1 or y2 <= y1:
            return
        y[y1:y2, x1:x2] = color[0]
        uy1, uy2 = y1 // 2, y2 // 2
        ux1, ux2 = x1 // 2, x2 // 2
        if uy2 > uy1 and ux2 > ux1:
            uv[uy1:uy2, ux1:ux2, 0] = color[1]
            uv[uy1:uy2, ux1:ux2, 1] = color[2]

    for item in dets:
        x1, y1, x2, y2, cls = item[:5]
        color = CLASSES.get(cls, ("cls", (180, 128, 128)))[1]
        fill(x1, y1, x2, min(y1 + t, H), color)
        fill(x1, max(y2 - t, 0), x2, y2, color)
        fill(x1, y1, min(x1 + t, W), y2, color)
        fill(max(x2 - t, 0), y1, x2, y2, color)
        lbl = labels.get(cls)
        if lbl is not None:
            lh, lw = lbl.shape
            lx, ly = min(max(x1, 0), max(W - lw, 0)), max(y1 - lh, 0)
            rx, by = min(lx + lw, W), min(ly + lh, H)
            if rx > lx and by > ly:
                fill(lx, ly, rx, by, color)
                mask = lbl[: by - ly, : rx - lx]
                y[ly:by, lx:rx][mask] = 0


def udp_worker(udp_queue: Queue, server_ips: list[str], udp_port: int) -> None:
    udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        while True:
            payload = udp_queue.get()
            if payload is None:
                udp_queue.task_done()
                break
            try:
                for ip in server_ips:
                    udp_sock.sendto(payload, (ip, udp_port))
            except Exception as e:
                print(f"[UDP Worker] Send error: {e}", flush=True)
            finally:
                udp_queue.task_done()
    finally:
        udp_sock.close()


def _format_class_label(cls_id: int) -> str:
    raw_name = CLASSES.get(cls_id, (f"class_{cls_id}", None))[0]
    if raw_name == "person":
        return "Person"
    if raw_name == "car":
        return "Car"
    return raw_name


# 101: 人, 201: 自転車・車両・船, 301: 飛行機, それ以外は 202
ALERT_IDS = {0: 101, 1: 201, 2: 201, 3: 201, 4: 301, 5: 201, 6: 201, 7: 201, 8: 201}


def build_udp_payload(
    tracks: list[FastTrack],
    camera_id: int,
    ch: str,
    frame_num: int,
    now_unix: float,
    now_mono: float,
) -> bytes:
    udp_targets = []
    for trk in tracks:
        x1, y1, x2, y2 = trk.box
        w = max(0, x2 - x1)
        h = max(0, y2 - y1)
        footprint_x = x1 + (w // 2)
        footprint_y = y2
        g_dist, d_dist = calculate_ground_distance(
            footprint_x, footprint_y, CAMERA_HEIGHT_M, CAMERA_TILT_DEG
        )
        ground_distance_m = round(g_dist, 2) if g_dist is not None else 0.0
        direct_distance_m = round(d_dist, 2) if d_dist is not None else 0.0

        velocity_mps, velocity_kmh = trk.get_velocity(ground_distance_m)
        direction_compass, angle_deg = trk.get_direction(velocity_kmh)
        class_label = _format_class_label(trk.cls_id)

        stay_duration_sec = max(0.0, now_mono - trk.first_seen_s)
        alert_id = None
        if stay_duration_sec >= 30.0:
            alert_id = ALERT_IDS.get(trk.cls_id, 202)

        udp_targets.append({
            "id": trk.track_id,
            "class_id": trk.cls_id,
            "class": class_label,
            "bbox_4k": [int(x1), int(y1), int(w), int(h)],
            "is_static": trk.is_static,
            "direction": direction_compass,
            "direction_angle": angle_deg,
            "ground_distance_m": ground_distance_m,
            "direct_distance_m": direct_distance_m,
            "velocity_mps": velocity_mps,
            "velocity_kmh": velocity_kmh,
            "age": trk.age,
            "stay_duration_sec": round(stay_duration_sec, 1),
            "alert_id": alert_id,
        })

    metadata = {
        "system": SYSTEM_SELECT,
        "camera_id": camera_id,
        "tonbo_key": ch,
        "time": now_unix,
        "frame_num": frame_num,
        "targets": udp_targets,
    }
    return json.dumps(metadata, ensure_ascii=False).encode("utf-8")


def check_bus(pipeline, name: str) -> None:
    msg = pipeline.get_bus().pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
    if msg is not None:
        text = msg.parse_error()[0].message if msg.type == Gst.MessageType.ERROR else "EOS"
        raise RuntimeError(f"{name}: {text}")


def main() -> None:
    camera_id = int(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("TARGET_CAMERA_ID", "1"))
    ch = f"{camera_id + 100:04d}"
    url_in = f"rtsp://192.168.10.148:554/cvcam/{ch}/stream1"
    url_out = f"rtsp://127.0.0.1:8554/out/{ch}"

    with open(CONFIG, encoding="utf-8") as f:
        cfg = next(c for c in json.load(f)["cameras"] if c["camera_id"] == camera_id)
    grid_y = make_grid(cfg, W, H)
    grid_uv = make_grid(cfg, W // 2, H // 2)

    dec = nvc.CreateDecoder(gpuid=0, codec=nvc.cudaVideoCodec.HEVC, usedevicememory=True)
    enc = nvc.CreateEncoder(
        W,
        H,
        "NV12",
        False,
        codec="hevc",
        preset="P1",
        tuning_info="ultra_low_latency",
        bitrate=BITRATE,
        fps=FPS,
        gop=FPS,
    )
    out = NV12Frame()
    model = YOLO(MODEL_PATH, task="detect")
    labels = make_labels()
    tracker = LightweightTracker(max_missed=max(3, round(FPS / max(INFER_FPS, 1.0)) * 2))

    with torch.inference_mode():  # ウォームアップ
        out.buf.zero_()
        detect(model, out.buf)

    every = max(1, round(FPS / INFER_FPS))
    dets: list[tuple[int, int, int, int, int]] = []
    active_tracks: list[FastTrack] = []
    frame_no = 0

    udp_queue: Queue[bytes | None] = Queue(maxsize=16)
    udp_thread = threading.Thread(
        target=udp_worker,
        args=(udp_queue, UDP_SERVER_IPS, UDP_PORT),
        daemon=True,
    )
    udp_thread.start()

    Gst.init(None)
    pin = Gst.parse_launch(
        f"rtspsrc location={url_in} protocols=tcp latency=100 ! application/x-rtp,media=video ! "
        "rtph265depay ! h265parse config-interval=-1 ! video/x-h265,stream-format=byte-stream,alignment=au ! "
        "appsink name=sink max-buffers=50 drop=false sync=false"
    )
    pout = Gst.parse_launch(
        "appsrc name=src is-live=true format=time do-timestamp=true ! "
        f"video/x-h265,stream-format=byte-stream,alignment=au,framerate={FPS}/1 ! "
        f"h265parse config-interval=-1 ! rtspclientsink location={url_out} protocols=tcp latency=0"
    )
    sink, src = pin.get_by_name("sink"), pout.get_by_name("src")
    pout.set_state(Gst.State.PLAYING)
    pin.set_state(Gst.State.PLAYING)
    print(
        f"[{ch}] {url_in} -> {url_out} | classes=0..20 | rtsp_bbox={DRAW_RTSP_BBOX} | UDP -> {UDP_SERVER_IPS}:{UDP_PORT}",
        flush=True,
    )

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
                    now_mono = time.monotonic()
                    now_unix = time.time()

                    t = torch.from_dlpack(frame)
                    y = t[:H, :W].float()[None, None]
                    uv = t[H : H * 3 // 2, :W].reshape(H // 2, W // 2, 2).permute(2, 0, 1)[None].float() - 128
                    out.buf[:H] = sample_grid(y, grid_y)[0, 0].byte()
                    out.buf[H:] = (
                        sample_grid(uv, grid_uv)[0]
                        .add_(128)
                        .byte()
                        .permute(1, 2, 0)
                        .reshape(H // 2, W)
                    )

                    if frame_no % every == 0:
                        dets = detect(model, out.buf)  # 枠を描く前の映像で推論
                        active_tracks = tracker.update(dets, now_mono)

                    frame_no += 1
                    if DRAW_RTSP_BBOX:
                        draw(out.buf, dets, labels)
                    torch.cuda.synchronize()

                    payload = build_udp_payload(
                        tracks=active_tracks,
                        camera_id=camera_id,
                        ch=ch,
                        frame_num=frame_no,
                        now_unix=now_unix,
                        now_mono=now_mono,
                    )
                    if udp_queue.full():
                        try:
                            udp_queue.get_nowait()
                            udp_queue.task_done()
                        except Empty:
                            pass
                    try:
                        udp_queue.put_nowait(payload)
                    except Exception:
                        pass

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
        try:
            udp_queue.put_nowait(None)
        except Exception:
            pass
        udp_thread.join(timeout=2)
        pin.set_state(Gst.State.NULL)
        pout.set_state(Gst.State.NULL)


if __name__ == "__main__":
    main()
