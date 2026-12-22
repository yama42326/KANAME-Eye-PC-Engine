import cv2
import json
import os
import multiprocessing as mp
import numpy as np
from queue import Empty, Queue
from scipy.optimize import linear_sum_assignment
import signal
import socket
import threading
import time
import yaml
from pathlib import Path

# ==================================================
# Load YAML Config
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = Path("/home/kaname/work/python/config.yaml")
if not CONFIG_PATH.exists():
    CONFIG_PATH = BASE_DIR / "config.yaml"

with CONFIG_PATH.open("r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f) or {}

SYSTEM_SELECT = cfg.get("SYSTEM_SELECT", "TONBO")
target_camera_id = int(os.environ.get("TARGET_CAMERA_ID", cfg.get("TARGET_CAMERA_ID", 1)))
if not 1 <= target_camera_id <= 14:
    raise ValueError(f"TARGET_CAMERA_ID must be between 1 and 14, got {target_camera_id}")

cam_code = f"{target_camera_id+100:04d}"  # 1 -> "0101", 14 -> "0114"
tonbo_key = cam_code

SERVER_IPS = cfg.get("SERVER_IPS", ["192.168.10.250"])
if isinstance(SERVER_IPS, str):
    SERVER_IPS = [SERVER_IPS]
UDP_PORT = int(cfg.get("UDP_PORT", 5005))

RTSP_OUTPUT = cfg.get("RTSP_OUTPUT", "rtsp://127.0.0.1:8554/stream1")

if "TARGET_CAMERA_ID" in os.environ:  # CHごとに出力先を分ける
    RTSP_OUTPUT = f"rtsp://127.0.0.1:8554/out/{cam_code}"

#MODEL_PATH = cfg.get("MODEL_PATH", "/home/kaname/work/python/yolo26l.pt")
MODEL_PATH = "./yolo26l_imgsz640_int8.engine" #cfg.get("MODEL_PATH", "/home/kaname/work/python/yolo26l.pt")

WIDTH = int(cfg.get("OUTPUT_WIDTH", 2160))
HEIGHT = int(cfg.get("OUTPUT_HEIGHT", 3840))

FPS = int(cfg.get("FPS", 25))
BITRATE = int(cfg.get("BITRATE", 8000000))

YOLO_IMGSZ = int(cfg.get("YOLO_IMGSZ", 640))
CONF_THRESHOLD = float(cfg.get("CONF_THRESHOLD", 0.25))

SHOW_WINDOW = os.environ.get("SHOW_WINDOW", "1") != "0"

MASK_ENABLE = bool(cfg.get("MASK_ENABLE", True))
MASK_AREAS = cfg.get("MASK_AREAS", [])

COLOR_YOLO = tuple(cfg.get("COLOR_YOLO", [0, 255, 0]))
COLOR_MOTION = tuple(cfg.get("COLOR_MOTION", [255, 0, 0]))
COLOR_MASK = tuple(cfg.get("COLOR_MASK", [0, 0, 255]))

ENABLE_YOLO = bool(cfg.get("ENABLE_YOLO", True))
ENABLE_MOTION = bool(cfg.get("ENABLE_MOTION", True))
ENABLE_TEXT = bool(cfg.get("ENABLE_TEXT", True))
ENABLE_BOX = bool(cfg.get("ENABLE_BOX", True))
SHOW_MASK_ON_SCREEN = bool(cfg.get("SHOW_MASK_ON_SCREEN", True))
ENABLE_FPS_DISPLAY = bool(cfg.get("ENABLE_FPS_DISPLAY", True))

if not Path(MODEL_PATH).exists():
    MODEL_PATH = str(BASE_DIR / "yolo26l.pt")

FONT_STYLE = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = float(cfg.get("FONT_SCALE", 1.2))
FONT_THICKNESS = int(cfg.get("FONT_THICKNESS", 3))
BOX_THICKNESS = int(cfg.get("BOX_THICKNESS", 3))

SENSOR_WIDTH_MM = float(cfg.get("SENSOR_WIDTH_MM", 11.16))
SENSOR_HEIGHT_MM = float(cfg.get("SENSOR_HEIGHT_MM", 6.26))
FOCAL_LENGTH_MM = float(cfg.get("FOCAL_LENGTH_MM", 25.0))
CAMERA_HEIGHT_M = float(cfg.get("CAMERA_HEIGHT_M", 15.0))
CAMERA_TILT_DEG = float(cfg.get("CAMERA_TILT_DEG", 4.0))

# ==================================================
# JSON Transform Config & Remap Setup
# ==================================================

TRANSFORM_CONFIG_PATH = Path("/home/kaname/work/python/camera_transform_config.json")
if not TRANSFORM_CONFIG_PATH.exists():
    TRANSFORM_CONFIG_PATH = BASE_DIR / "camera_transform_config.json"

with TRANSFORM_CONFIG_PATH.open("r", encoding="utf-8") as f:
    transform_config = json.load(f)

cam_config = None
for cam in transform_config.get("cameras", []):
    if cam["camera_id"] == target_camera_id:
        cam_config = cam
        break

if cam_config is None:
    raise ValueError(f"Error: camera_id {target_camera_id} not found in {TRANSFORM_CONFIG_PATH}.")

M_local = np.array(cam_config["local_homography_matrix"], dtype=np.float64)
output_w = cam_config["output_width"]
output_h = cam_config["output_height"]

crop_x_min = cam_config.get("crop_x_min", 0)
crop_x_max = cam_config.get("crop_x_max", output_w)

ex_w = crop_x_max - crop_x_min
ex_h = output_h

PROCESS_WIDTH = 1080
PROCESS_HEIGHT = 1920

ORIGINAL_WIDTH = WIDTH
ORIGINAL_HEIGHT = HEIGHT

FX = FOCAL_LENGTH_MM * (ORIGINAL_HEIGHT / SENSOR_HEIGHT_MM)
FY = FOCAL_LENGTH_MM * (ORIGINAL_WIDTH / SENSOR_WIDTH_MM)
CX = ORIGINAL_WIDTH / 2.0
CY = ORIGINAL_HEIGHT / 2.0

SCALE_FACTOR_X = WIDTH / float(PROCESS_WIDTH)
SCALE_FACTOR_Y = HEIGHT / float(PROCESS_HEIGHT)
SCALE_FACTOR = (SCALE_FACTOR_X + SCALE_FACTOR_Y) / 2.0

xs = np.arange(crop_x_min, crop_x_max, dtype=np.float32)
ys = np.arange(0, output_h, dtype=np.float32)
xx, yy = np.meshgrid(xs, ys)

M_inv = np.linalg.inv(M_local)
points_dest = np.stack([xx.ravel(), yy.ravel(), np.ones_like(xx).ravel()], axis=0)
points_src = M_inv @ points_dest

map_x = (points_src[0, :] / points_src[2, :]).reshape(ex_h, ex_w).astype(np.float32)
map_y = (points_src[1, :] / points_src[2, :]).reshape(ex_h, ex_w).astype(np.float32)

# ==================================================
# Mask Initializer (in PROCESS_WIDTH x PROCESS_HEIGHT)
# ==================================================

common_mask = np.ones((PROCESS_HEIGHT, PROCESS_WIDTH), dtype=np.uint8) * 255
active_masks = MASK_AREAS[:4] if isinstance(MASK_AREAS, list) else []

if MASK_ENABLE:
    for rect in active_masks:
        x1, y1, x2, y2 = rect
        x1, x2 = max(0, min(int(x1), PROCESS_WIDTH)), max(0, min(int(x2), PROCESS_WIDTH))
        y1, y2 = max(0, min(int(y1), PROCESS_HEIGHT)), max(0, min(int(y2), PROCESS_HEIGHT))
        common_mask[y1:y2, x1:x2] = 0

# ==================================================
# GStreamer INPUT / OUTPUT PIPELINES
# ==================================================

stream_key = f"{(target_camera_id + 100):04d}"

if SYSTEM_SELECT.upper() == "TONBO":
    RTSP_IP = "192.168.10.148"
    RTSP_PORT = 554
    RTSP_INPUT = f"rtsp://{RTSP_IP}:{RTSP_PORT}/cvcam/{stream_key}/stream1"
elif SYSTEM_SELECT.upper() == "KANAME":
    RTSP_IP = 56 + target_camera_id - 1
    RTSP_PORT = 554
    RTSP_INPUT = f"rtsp://192.168.10.{RTSP_IP}:{RTSP_PORT}/stream_0"
elif SYSTEM_SELECT.upper() == "MP4":
    print("stream from MP4")
    RTSP_IP = "192.168.10.186"
    RTSP_PORT = 8554
    STREAM_NAME = f"stream{target_camera_id}"
    RTSP_INPUT = f"rtsp://{RTSP_IP}:{RTSP_PORT}/{STREAM_NAME}"
else:
    raise ValueError(f"Unknown SYSTEM_SELECT: {SYSTEM_SELECT}.")

# Desktop GPU (NVDEC/NVENC) pipelines
gst_in = (
    f"rtspsrc location={RTSP_INPUT} protocols=tcp latency=100 drop-on-latency=true ! "
    "application/x-rtp,media=video ! "
    "rtph265depay ! h265parse ! nvh265dec ! "
    "video/x-raw(memory:CUDAMemory) ! "
    "queue max-size-buffers=1 max-size-bytes=0 max-size-time=0 leaky=downstream ! "
    "cudadownload ! videoconvert n-threads=4 ! video/x-raw,format=BGR ! "
    "appsink sync=false drop=true max-buffers=1"
)

# nvh265enc takes kbit/s (BITRATE is in bit/s)
gst_out = (
    "appsrc name=src is-live=true format=time do-timestamp=true block=false ! "
    "queue max-size-buffers=2 leaky=downstream ! "
    "video/x-raw,format=BGR ! "
    "videoconvert ! "
    "video/x-raw,format=NV12 ! "
    f"nvh265enc bitrate={BITRATE // 1000} gop-size=30 zerolatency=true ! "
    "h265parse config-interval=-1 ! "
    f"rtspclientsink location={RTSP_OUTPUT} protocols=tcp latency=0"
)

print(f"SYSTEM_SELECT: {SYSTEM_SELECT} | TARGET_CAMERA_ID: {target_camera_id} -> cam_code: {cam_code}")
print(f"Remap output size: {ex_w}x{ex_h} -> output {WIDTH}x{HEIGHT}, proc {PROCESS_WIDTH}x{PROCESS_HEIGHT}")
print(f"RTSP_INPUT: {RTSP_INPUT}")
print(f"RTSP_OUTPUT: {RTSP_OUTPUT}")
print(f"UDP Metadata -> {SERVER_IPS}:{UDP_PORT}")

# ==================================================
# Helper Functions & Tracker Classes
# ==================================================

def calculate_ground_distance(px, py, h_camera, tilt_deg):
    tilt_rad = np.radians(tilt_deg)
    v_offset = py - CY
    angle_y = np.arctan(v_offset / FY)
    total_angle = tilt_rad + angle_y
    if total_angle <= 0:
        return None, None
    ground_distance = h_camera / np.tan(total_angle)
    direct_distance = np.sqrt(ground_distance**2 + h_camera**2)
    return ground_distance, direct_distance


def calculate_iou(box1, box2):
    b1 = [box1[0], box1[1], box1[0] + box1[2], box1[1] + box1[3]]
    b2 = [box2[0], box2[1], box2[0] + box2[2], box2[1] + box2[3]]
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter_area = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (b1[2] - b1[0]) * (b1[3] - b1[1])
    area2 = (b2[2] - b2[0]) * (b2[3] - b2[1])
    return inter_area / float(area1 + area2 - inter_area + 1e-6)


class KalmanTracker:
    def __init__(self, box, track_id, is_yolo=False, category="Motion_Object"):
        self.track_id = track_id
        self.is_yolo = is_yolo
        self.category = category
        self.age = 0

        self.kf = cv2.KalmanFilter(12, 4)
        self.kf.measurementMatrix = np.zeros((4, 12), dtype=np.float32)
        for i in range(4):
            self.kf.measurementMatrix[i, i] = 1.0

        dt = 1.0
        self.kf.transitionMatrix = np.eye(12, dtype=np.float32)
        for i in range(4):
            self.kf.transitionMatrix[i, i + 4] = dt
            self.kf.transitionMatrix[i, i + 8] = 0.5 * dt**2
        for i in range(4):
            self.kf.transitionMatrix[i + 4, i + 8] = dt

        self.kf.transitionMatrix[4:8, 4:8] *= 0.98
        self.kf.transitionMatrix[8:, 8:] *= 0.98

        p_noise = 0.03 if is_yolo else 0.05
        self.kf.processNoiseCov = np.eye(12, dtype=np.float32) * p_noise
        self.kf.processNoiseCov[4:8, 4:8] *= 0.2
        self.kf.processNoiseCov[8:, 8:] *= 0.05

        m_noise = 0.8 if is_yolo else 2.0
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * m_noise

        self.kf.errorCovPost = np.eye(12, dtype=np.float32) * 10.0
        self.kf.statePost = np.zeros((12, 1), dtype=np.float32)
        self.kf.statePost[0], self.kf.statePost[1] = float(box[0]), float(box[1])
        self.kf.statePost[2], self.kf.statePost[3] = float(box[2]), float(box[3])

        self.last_box = box
        self.smooth_box = [float(box[0]), float(box[1]), float(box[2]), float(box[3])]
        self.frames_without_update = 0
        self.history_centers = []
        self.is_static = False
        self.static_consecutive_count = 0

    def predict(self):
        self.frames_without_update += 1
        if self.frames_without_update > 15:
            self.is_static = False

        if self.is_static:
            self.kf.statePost[4:] = 0.0
            self.kf.processNoiseCov = np.eye(12, dtype=np.float32) * 0.00001
            prediction = self.kf.statePost[:4]
        else:
            prediction = self.kf.predict()

        self.last_box = [
            float(prediction[0][0]),
            float(prediction[1][0]),
            float(prediction[2][0]),
            float(prediction[3][0]),
        ]
        return prediction

    def update(self, box, is_yolo=False, category="Motion_Object"):
        self.frames_without_update = 0
        if is_yolo and not self.is_yolo:
            self.is_yolo = True
        if is_yolo or self.category == "Motion_Object":
            self.category = category

        curr_cx = self.last_box[0] + self.last_box[2] / 2
        curr_cy = self.last_box[1] + self.last_box[3] / 2
        new_cx = box[0] + box[2] / 2
        new_cy = box[1] + box[3] / 2
        jump_dist = np.sqrt((curr_cx - new_cx)**2 + (curr_cy - new_cy)**2)

        if (self.is_static or self.static_consecutive_count >= 2) and jump_dist > 15.0:
            return

        p_noise = 0.00001 if self.is_static else (0.03 if self.is_yolo else 0.05)
        self.kf.processNoiseCov = np.eye(12, dtype=np.float32) * p_noise
        self.kf.processNoiseCov[4:8, 4:8] *= 0.2
        self.kf.processNoiseCov[8:, 8:] *= 0.05

        self.kf.correct(
            np.array([[float(box[0])], [float(box[1])], [float(box[2])], [float(box[3])]], np.float32)
        )

        corrected_box = self.kf.statePost[:4]
        self.last_box = [
            float(corrected_box[0][0]),
            float(corrected_box[1][0]),
            float(corrected_box[2][0]),
            float(corrected_box[3][0]),
        ]

        alpha = 0.25
        for i in range(4):
            self.smooth_box[i] = alpha * self.last_box[i] + (1.0 - alpha) * self.smooth_box[i]

        self.age += 1

        cx = box[0] + box[2] / 2
        cy = box[1] + box[3] / 2
        self.history_centers.append((cx, cy))
        if len(self.history_centers) > 15:
            self.history_centers.pop(0)
            start_pt = self.history_centers[0]
            end_pt = self.history_centers[-1]
            move_dist_sq = (start_pt[0] - end_pt[0])**2 + (start_pt[1] - end_pt[1])**2

            if move_dist_sq < 16.0:
                self.static_consecutive_count += 1
                if self.static_consecutive_count >= 5:
                    self.is_static = True
            else:
                if move_dist_sq > 64.0:
                    self.is_static = False
                    self.static_consecutive_count = 0

    def get_projected_box(self, dt):
        if self.is_static or dt <= 0 or len(self.kf.statePost) < 6:
            return self.smooth_box

        vx = float(self.kf.statePost[4][0])
        vy = float(self.kf.statePost[5][0])

        proj_x = self.smooth_box[0] + (vx * dt)
        proj_y = self.smooth_box[1] + (vy * dt)

        return [proj_x, proj_y, self.smooth_box[2], self.smooth_box[3]]

    def get_direction(self):
        if self.is_static or len(self.history_centers) < 8:
            return "Stationary", None

        start_pt, end_pt = self.history_centers[0], self.history_centers[-1]
        dx, dy = end_pt[0] - start_pt[0], end_pt[1] - start_pt[1]

        if np.sqrt(dx**2 + dy**2) < 6.0:
            return "Stationary", None

        angle = float(np.degrees(np.arctan2(dy, dx)) % 360)
        compass_sectors = [
            "East", "South-East", "South", "South-West",
            "West", "North-West", "North", "North-East",
        ]
        idx = int((angle + 22.5) / 45) % 8
        return compass_sectors[idx], round(angle, 1)

    def calculate_velocity(self, fps=25.0):
        if self.is_static or fps <= 0 or self.age < 5:
            return 0.0, 0.0

        if self.static_consecutive_count > 0 and len(self.history_centers) >= 8:
            p_start = self.history_centers[0]
            p_end = self.history_centers[-1]
            p1_x, p1_y = p_start[0] * SCALE_FACTOR_X, p_start[1] * SCALE_FACTOR_Y
            p2_x, p2_y = p_end[0] * SCALE_FACTOR_X, p_end[1] * SCALE_FACTOR_Y

            g_dist1, _ = calculate_ground_distance(p1_x, p1_y, CAMERA_HEIGHT_M, CAMERA_TILT_DEG)
            g_dist2, _ = calculate_ground_distance(p2_x, p2_y, CAMERA_HEIGHT_M, CAMERA_TILT_DEG)

            if g_dist1 is not None and g_dist2 is not None:
                real_move_m = abs(g_dist1 - g_dist2)
                if real_move_m < 0.2:
                    return 0.0, 0.0

        if hasattr(self.kf, "statePost") and len(self.kf.statePost) >= 6:
            vx_proc = float(self.kf.statePost[4][0])
            vy_proc = float(self.kf.statePost[5][0])

            vx_out = vx_proc * SCALE_FACTOR_X * fps
            vy_out = vy_proc * SCALE_FACTOR_Y * fps

            pixel_speed = np.sqrt(vx_out**2 + vy_out**2)
            if pixel_speed < 0.5:
                return 0.0, 0.0

            cx = (self.smooth_box[0] + self.smooth_box[2] / 2) * SCALE_FACTOR_X
            cy = (self.smooth_box[1] + self.smooth_box[3] / 2) * SCALE_FACTOR_Y
            ground_dist, _ = calculate_ground_distance(cx, cy, CAMERA_HEIGHT_M, CAMERA_TILT_DEG)

            if ground_dist is None:
                return 0.0, 0.0

            velocity_mps = pixel_speed * (ground_dist / FY)
            velocity_kmh = velocity_mps * 3.6

            min_kmh_thresh = 3.0 if self.static_consecutive_count > 0 else 1.5
            if velocity_kmh < min_kmh_thresh:
                return 0.0, 0.0

            return round(velocity_mps, 2), round(velocity_kmh, 1)

        return 0.0, 0.0


def merge_close_boxes(boxes, distance_threshold=30):
    if not boxes:
        return []
    valid_boxes = [b for b in boxes if b[2] * b[3] >= 4]
    if not valid_boxes:
        return []
    boxes_np = np.array(valid_boxes, dtype=np.int32)
    x_min, y_min = np.min(boxes_np[:, 0]), np.min(boxes_np[:, 1])
    x_max = np.max(boxes_np[:, 0] + boxes_np[:, 2])
    y_max = np.max(boxes_np[:, 1] + boxes_np[:, 3])
    margin = distance_threshold + 10
    w_mask = (x_max - x_min) + 2 * margin
    h_mask = (y_max - y_min) + 2 * margin
    mask = np.zeros((h_mask, w_mask), dtype=np.uint8)
    for x, y, w, h in valid_boxes:
        mx = x - x_min + margin
        my = y - y_min + margin
        cv2.rectangle(mask, (mx, my), (mx + w, my + h), 255, -1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_CROSS, (5, 5)))
    if distance_threshold > 0:
        mask = cv2.dilate(
            mask, cv2.getStructuringElement(cv2.MORPH_RECT, (distance_threshold, distance_threshold))
        )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    first_pass_boxes = []
    for c in contours:
        hull = cv2.convexHull(c)
        mx, my, mw, mh = cv2.boundingRect(hull)
        if distance_threshold > 0:
            mx += distance_threshold // 2
            my += distance_threshold // 2
            mw -= distance_threshold
            mh -= distance_threshold
            mw, mh = max(4, mw), max(4, mh)
        abs_x = mx + x_min - margin
        abs_y = my + y_min - margin
        first_pass_boxes.append([abs_x, abs_y, mw, mh])
    return first_pass_boxes


def get_detections(frame, back_sub, yolo_vehicles=None):
    fg_mask = back_sub.apply(frame)
    _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
    fg_mask = cv2.bitwise_and(fg_mask, common_mask)

    vehicle_centers = []
    if yolo_vehicles is not None:
        for v_box in yolo_vehicles:
            vx, vy, vw, vh = map(int, v_box)
            vehicle_centers.append((vx + vw // 2, vy + vh // 2))
            pad_w, pad_h = int(vw * 0.35), int(vh * 0.35)
            x1 = max(0, vx - pad_w)
            y1 = max(0, vy - pad_h)
            x2 = min(frame.shape[1], vx + vw + pad_w)
            y2 = min(frame.shape[0], vy + vh + pad_h)
            cv2.rectangle(fg_mask, (x1, y1), (x2, y2), 0, -1)

    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    raw_detections = []
    DIST_THRESH_SQ = 90000
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        c_cx, c_cy = x + w // 2, y + h // 2
        is_near_vehicle = any(((c_cx - v_cx)**2 + (c_cy - v_cy)**2) < DIST_THRESH_SQ for v_cx, v_cy in vehicle_centers)
        if (is_near_vehicle and area >= 40) or (not is_near_vehicle and area >= 1):
            raw_detections.append((x, y, w, h))

    return merge_close_boxes(raw_detections, distance_threshold=35)

# ==================================================
# Workers: Writer Thread, UDP Thread & YOLO Process
# ==================================================

class GstWriter:
    """送る時点の時刻を付ける writer (cv2.VideoWriter はFPS固定の時刻を付ける)。"""

    def __init__(self, pipeline_str, fps, width, height):
        import gi
        gi.require_version("Gst", "1.0")
        from gi.repository import Gst
        Gst.init(None)
        self.Gst = Gst
        self.max_bytes = width * height * 3 * 2
        self.pipeline_str, self.fps, self.size = pipeline_str, fps, (width, height)
        self.retry_at = 0.0
        self._start()

    def _start(self):
        Gst, (width, height), fps = self.Gst, self.size, self.fps
        self.pipeline = Gst.parse_launch(self.pipeline_str)
        self.src = self.pipeline.get_by_name("src")
        self.src.set_property("caps", Gst.Caps.from_string(
            f"video/x-raw,format=BGR,width={width},height={height},framerate={fps}/1"))
        self.opened = self.pipeline.set_state(Gst.State.PLAYING) != Gst.StateChangeReturn.FAILURE

    def isOpened(self):
        return self.opened

    def write(self, frame):
        if self.pipeline is None:  # 3秒後に作り直す
            if time.monotonic() >= self.retry_at:
                self._start()
            return
        msg = self.pipeline.get_bus().pop_filtered(self.Gst.MessageType.ERROR | self.Gst.MessageType.EOS)
        if msg is not None:
            reason = msg.parse_error()[0].message if msg.type == self.Gst.MessageType.ERROR else "EOS"
            print(f"\n[RTSP out] {reason} -> 再接続します")
            self.pipeline.set_state(self.Gst.State.NULL)
            self.pipeline = None
            self.retry_at = time.monotonic() + 3.0
            return
        if self.src.get_property("current-level-bytes") >= self.max_bytes:
            return  # 詰まっているときは捨てる
        self.src.emit("push-buffer", self.Gst.Buffer.new_wrapped(frame.tobytes()))

    def release(self):
        self.opened = False
        if self.pipeline is not None:
            self.pipeline.set_state(self.Gst.State.NULL)


class LatestCapture:
    """別スレッドで受信して最新の1枚だけを保持し、切れたら再接続する。"""

    def __init__(self, pipeline_str):
        self.pipeline_str = pipeline_str
        self.cap = cv2.VideoCapture(pipeline_str, cv2.CAP_GSTREAMER)
        self.cond = threading.Condition()
        self.frame = None
        self.running = self.cap.isOpened()
        self.thread = threading.Thread(target=self._run, daemon=True)
        if self.running:
            self.thread.start()

    def _run(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.cond:
                    self.frame = frame
                    self.cond.notify()
                continue
            print("\n[RTSP in] 受信が切れたため再接続します")
            self.cap.release()
            time.sleep(2.0)
            if self.running:
                self.cap = cv2.VideoCapture(self.pipeline_str, cv2.CAP_GSTREAMER)
        self.cap.release()

    def isOpened(self):
        return self.running

    def read(self):
        with self.cond:
            if self.frame is None:
                self.cond.wait(timeout=0.5)
            frame, self.frame = self.frame, None
        return frame is not None, frame

    def release(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=3)


def writer_worker(out_writer, write_queue):
    while True:
        frame = write_queue.get()
        if frame is None:
            write_queue.task_done()
            break
        try:
            out_writer.write(frame)
        finally:
            write_queue.task_done()


def udp_worker(udp_queue, server_ips, udp_port):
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
                print(f"[UDP Worker] Send error: {e}")
            finally:
                udp_queue.task_done()
    finally:
        udp_sock.close()


def yolo_inference_process(frame_queue, result_queue, model_path, imgsz, conf_thresh, proc_w, proc_h):
    import torch
    from ultralytics import YOLO

    torch.backends.cudnn.benchmark = True
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[YOLO Process] Loading model from {model_path} on device={device}...")
    model = YOLO(model_path)
    model.predict(source=np.zeros((proc_h, proc_w, 3), np.uint8), imgsz=imgsz, device=device, half=(device == 0), verbose=False)
    print("[YOLO Process] 準備完了", flush=True)

    while True:
        try:
            item = frame_queue.get()
            if item is None:
                break

            frame, frame_time = item
            inference_start = time.perf_counter()

            results = model.predict(
                source=frame,
                imgsz=imgsz,
                conf=conf_thresh,
                device=device,
                half=(device == 0),
                verbose=False
            )
            inference_duration = time.perf_counter() - inference_start

            result = results[0]
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                boxes_xywh = boxes.xywh.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)
                names = result.names

                sx = proc_w / float(frame.shape[1])
                sy = proc_h / float(frame.shape[0])

                detections = []
                for (cx, cy, w, h), cls_id in zip(boxes_xywh, cls_ids):
                    x1 = (cx - w / 2.0) * sx
                    y1 = (cy - h / 2.0) * sy
                    bw = w * sx
                    bh = h * sy
                    cls_name = names.get(cls_id, f"Obj_{cls_id}") if isinstance(names, dict) else names[cls_id]
                    detections.append((x1, y1, bw, bh, cls_id, cls_name))

                if result_queue.full():
                    try:
                        result_queue.get_nowait()
                    except Empty:
                        pass
                result_queue.put((detections, frame_time, inference_duration))
            else:
                if result_queue.full():
                    try:
                        result_queue.get_nowait()
                    except Empty:
                        pass
                result_queue.put((None, frame_time, inference_duration))
        except Exception as e:
            print(f"[YOLO Process] Error: {e}")
            continue

# ==================================================
# Main Loop
# ==================================================

def main():
    frame_queue = mp.Queue(maxsize=1)
    result_queue = mp.Queue(maxsize=1)

    yolo_proc = None
    if ENABLE_YOLO:
        yolo_proc = mp.Process(
            target=yolo_inference_process,
            args=(frame_queue, result_queue, MODEL_PATH, YOLO_IMGSZ, CONF_THRESHOLD, PROCESS_WIDTH, PROCESS_HEIGHT),
            daemon=True
        )
        yolo_proc.start()

    # ランチャーの terminate() でも後始末する
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    cap = LatestCapture(gst_in)
    if not cap.isOpened():
        print(f"RTSP input connection failed ({RTSP_INPUT})")
        if yolo_proc is not None:
            yolo_proc.terminate()
            yolo_proc.join(timeout=2)
        return

    print(f"RTSP input connected ({RTSP_INPUT})")

    writer = GstWriter(gst_out, FPS, WIDTH, HEIGHT)
    if not writer.isOpened():
        print("RTSP output connection failed")
        cap.release()
        if yolo_proc is not None:
            yolo_proc.terminate()
            yolo_proc.join(timeout=2)
        return

    if not ENABLE_YOLO:
        print("準備完了", flush=True)
    print("RTSP output publishing:")
    print(RTSP_OUTPUT)

    write_queue = Queue(maxsize=1)
    writer_thread = threading.Thread(
        target=writer_worker,
        args=(writer, write_queue),
        daemon=True
    )
    writer_thread.start()

    udp_queue = Queue(maxsize=16)
    udp_thread = threading.Thread(
        target=udp_worker,
        args=(udp_queue, SERVER_IPS, UDP_PORT),
        daemon=True
    )
    udp_thread.start()

    back_sub = cv2.createBackgroundSubtractorMOG2(history=2000, varThreshold=1800, detectShadows=True)

    trackers = []
    next_id = 0
    frame_idx = 0
    latest_yolo_detections = None
    yolo_frame_time = None

    ema_alpha = 0.05
    smoothed_loop_fps = 0.0
    smoothed_yolo_fps = 0.0
    yolo_latency_ms = 0.0

    window_name = f"YOLO26L ({cam_code})"
    if SHOW_WINDOW:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, 720, 1280)

    if ENABLE_FPS_DISPLAY:
        print("\n" + "=" * 70)
        print(" [Performance Metrics Console Overlay Enabled]")
        print(f" {'Main Loop (FPS)':^18} | {'YOLO Process (FPS)':^20} | {'YOLO Latency':^18}")
        print("=" * 70)

    try:
        while True:
            loop_start_time = time.perf_counter()

            ret, frame = cap.read()
            if not ret:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
                continue

            if frame.ndim == 3 and frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            frame_remapped = cv2.remap(
                frame,
                map_x,
                map_y,
                cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_CONSTANT
            )
            frame_out = cv2.resize(
                frame_remapped,
                (WIDTH, HEIGHT),
                interpolation=cv2.INTER_NEAREST
            )
            frame_proc = cv2.resize(
                frame_remapped,
                (PROCESS_WIDTH, PROCESS_HEIGHT),
                interpolation=cv2.INTER_NEAREST
            )

            current_frame_time = time.perf_counter()

            if ENABLE_YOLO and frame_queue.empty():
                try:
                    frame_queue.put_nowait((frame_proc, current_frame_time))
                except Exception:
                    pass

            if ENABLE_YOLO:
                try:
                    latest_yolo_detections, yolo_frame_time, raw_yolo_time = result_queue.get_nowait()
                    inst_yolo_fps = 1.0 / raw_yolo_time if raw_yolo_time > 0 else 0.0
                    yolo_latency_ms = raw_yolo_time * 1000.0

                    if smoothed_yolo_fps == 0.0:
                        smoothed_yolo_fps = inst_yolo_fps
                    else:
                        smoothed_yolo_fps = (ema_alpha * inst_yolo_fps) + ((1.0 - ema_alpha) * smoothed_yolo_fps)
                except Empty:
                    pass
            else:
                latest_yolo_detections = None
                yolo_frame_time = None

            vehicle_cls_ids = {1, 2, 3, 5, 6, 7, 8}
            vehicle_categories = {"Bicycle", "Car", "Motorbike", "Bus", "Train", "Truck", "Boat"}

            current_vehicles = []
            if latest_yolo_detections is not None:
                for dx, dy, dw, dh, cls_id, _ in latest_yolo_detections:
                    if cls_id in vehicle_cls_ids:
                        current_vehicles.append([dx, dy, dw, dh])

            for trk in trackers:
                if trk.is_yolo and trk.category in vehicle_categories:
                    current_vehicles.append(trk.last_box)

            filtered_bg_detections = (
                get_detections(frame_proc, back_sub, yolo_vehicles=current_vehicles)
                if ENABLE_MOTION
                else []
            )

            for trk in trackers:
                trk.predict()

            all_detections, is_yolo_detection, detection_categories = [], [], []

            if latest_yolo_detections is not None:
                for dx, dy, dw, dh, _, cls_name in latest_yolo_detections:
                    cx, cy = int(dx + dw / 2), int(dy + dh / 2)
                    if 0 <= cx < PROCESS_WIDTH and 0 <= cy < PROCESS_HEIGHT:
                        if common_mask[cy, cx] == 255:
                            all_detections.append([dx, dy, dw, dh])
                            is_yolo_detection.append(True)
                            detection_categories.append(cls_name)

            for bg_det in filtered_bg_detections:
                all_detections.append(bg_det)
                is_yolo_detection.append(False)
                detection_categories.append("Motion")

            if len(trackers) > 0 and len(all_detections) > 0:
                cost_matrix = np.zeros((len(trackers), len(all_detections)), dtype=np.float64)
                for i, trk in enumerate(trackers):
                    t_cx = trk.last_box[0] + trk.last_box[2] / 2
                    t_cy = trk.last_box[1] + trk.last_box[3] / 2

                    for j, det in enumerate(all_detections):
                        iou = calculate_iou(trk.last_box, det)
                        if iou > 0.1:
                            cost_matrix[i, j] = -iou
                        else:
                            d_cx = det[0] + det[2] / 2
                            d_cy = det[1] + det[3] / 2
                            dist = np.sqrt((t_cx - d_cx)**2 + (t_cy - d_cy)**2)

                            max_dist = (
                                20
                                if (trk.is_static or trk.static_consecutive_count >= 2)
                                else (40 if trk.is_yolo else 30)
                            )

                            if dist < max_dist:
                                cost_matrix[i, j] = -0.1 * (1.0 - (dist / float(max_dist)))
                            else:
                                cost_matrix[i, j] = 0.0

                row_ind, col_ind = linear_sum_assignment(cost_matrix)
                matched_detections = set()
                for r, c in zip(row_ind, col_ind):
                    if cost_matrix[r, c] < 0:
                        trackers[r].update(
                            all_detections[c],
                            is_yolo=is_yolo_detection[c],
                            category=detection_categories[c]
                        )
                        matched_detections.add(c)

                for j, det in enumerate(all_detections):
                    if j not in matched_detections:
                        trackers.append(
                            KalmanTracker(
                                det,
                                next_id,
                                is_yolo=is_yolo_detection[j],
                                category=detection_categories[j]
                            )
                        )
                        next_id += 1
            elif len(all_detections) > 0:
                for j, det in enumerate(all_detections):
                    trackers.append(
                        KalmanTracker(
                            det,
                            next_id,
                            is_yolo=is_yolo_detection[j],
                            category=detection_categories[j]
                        )
                    )
                    next_id += 1

            trackers = [
                t for t in trackers
                if (t.is_static and t.frames_without_update < 25)
                or (not t.is_static and ((t.is_yolo and t.frames_without_update < 5) or (not t.is_yolo and t.frames_without_update < 2)))
            ]

            frame_idx += 1
            vis_frame = frame_out.copy()

            if MASK_ENABLE and SHOW_MASK_ON_SCREEN and active_masks:
                overlay = vis_frame.copy()
                for rect in active_masks:
                    x1 = int(rect[0] * SCALE_FACTOR_X)
                    y1 = int(rect[1] * SCALE_FACTOR_Y)
                    x2 = int(rect[2] * SCALE_FACTOR_X)
                    y2 = int(rect[3] * SCALE_FACTOR_Y)
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), COLOR_MASK, -1)
                cv2.addWeighted(overlay, 0.25, vis_frame, 0.75, 0, vis_frame)

            udp_targets = []
            dt_latency = (current_frame_time - yolo_frame_time) if yolo_frame_time is not None else 0.0
            current_fps = smoothed_loop_fps if smoothed_loop_fps > 1.0 else float(FPS)

            for trk in trackers:
                if not trk.is_yolo and trk.age < 2:
                    continue

                box_projected = trk.get_projected_box(dt_latency)

                x = max(0, int(box_projected[0] * SCALE_FACTOR_X))
                y = max(0, int(box_projected[1] * SCALE_FACTOR_Y))
                w = int(box_projected[2] * SCALE_FACTOR_X)
                h = int(box_projected[3] * SCALE_FACTOR_Y)

                color = COLOR_YOLO if trk.is_yolo else COLOR_MOTION
                if ENABLE_BOX:
                    cv2.rectangle(vis_frame, (x, y), (x + w, y + h), color, BOX_THICKNESS)

                footprint_x = x + (w // 2)
                footprint_y = y + h
                ground_dist, direct_dist = calculate_ground_distance(
                    footprint_x, footprint_y, CAMERA_HEIGHT_M, CAMERA_TILT_DEG
                )
                if ground_dist is None:
                    ground_dist = 0.0
                    direct_dist = 0.0

                velocity_mps, velocity_kmh = trk.calculate_velocity(fps=current_fps)
                class_label = trk.category if trk.is_yolo else "Motion"
                direction_compass, angle_deg = trk.get_direction()

                stay_duration_sec = trk.age / current_fps
                alert_id = None
                if stay_duration_sec >= 30.0:
                    if class_label == "Person":
                        alert_id = 101
                    elif class_label == "Aeroplane":
                        alert_id = 301
                    elif class_label in vehicle_categories:
                        alert_id = 201
                    else:
                        alert_id = 202

                udp_targets.append({
                    "id": trk.track_id,
                    "class": class_label,
                    "bbox_4k": [x, y, w, h],
                    "is_static": trk.is_static,
                    "direction": direction_compass,
                    "direction_angle": angle_deg,
                    "ground_distance_m": round(ground_dist, 2),
                    "direct_distance_m": round(direct_dist, 2),
                    "velocity_mps": velocity_mps,
                    "velocity_kmh": velocity_kmh,
                    "age": trk.age,
                    "stay_duration_sec": round(stay_duration_sec, 1),
                    "alert_id": alert_id
                })

                if ENABLE_TEXT:
                    if trk.is_yolo:
                        src_label = "Static_AI" if trk.is_static else "AI"
                        display_text = (
                            f"ID:{trk.track_id:02d} ({trk.category}) [{src_label}] "
                            f"Dist:{ground_dist:.1f}m {velocity_kmh:.1f}km/h"
                        )
                    else:
                        src_label = "Static_Motion" if trk.is_static else "Motion"
                        display_text = (
                            f"ID:{trk.track_id:02d} [{src_label}] "
                            f"Dist:{ground_dist:.1f}m {velocity_kmh:.1f}km/h"
                        )

                    if alert_id is not None:
                        display_text += f" | ALERT:{alert_id} ({stay_duration_sec:.1f}s)"

                    cv2.putText(
                        vis_frame,
                        display_text,
                        (x, max(y - 15, 20)),
                        FONT_STYLE,
                        FONT_SCALE,
                        color,
                        FONT_THICKNESS
                    )
                    cv2.circle(vis_frame, (footprint_x, footprint_y), 8, (0, 255, 255), -1)

            metadata = {
                "system": SYSTEM_SELECT,
                "camera_id": target_camera_id,
                "tonbo_key": tonbo_key,
                "time": time.time(),
                "frame_num": frame_idx,
                "targets": udp_targets
            }
            payload = json.dumps(metadata).encode("utf-8")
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

            if SHOW_WINDOW:
                cv2.imshow(window_name, cv2.resize(vis_frame, (720, 1280)))

            if writer.isOpened():
                if write_queue.full():  # 古いフレームを捨てて最新を残す
                    try:
                        write_queue.get_nowait()
                        write_queue.task_done()
                    except Empty:
                        pass
                try:
                    write_queue.put_nowait(np.ascontiguousarray(vis_frame, dtype=np.uint8))
                except Exception:
                    pass

            loop_end_time = time.perf_counter()
            raw_loop_time = loop_end_time - loop_start_time
            inst_loop_fps = 1.0 / raw_loop_time if raw_loop_time > 0 else 0.0

            if smoothed_loop_fps == 0.0:
                smoothed_loop_fps = inst_loop_fps
            else:
                smoothed_loop_fps = (ema_alpha * inst_loop_fps) + ((1.0 - ema_alpha) * smoothed_loop_fps)

            if ENABLE_FPS_DISPLAY:
                print(f" {smoothed_loop_fps:17.2f} | {smoothed_yolo_fps:20.2f} | {yolo_latency_ms:15.2f} ms", end="\r")

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    except KeyboardInterrupt:
        pass
    finally:
        try:
            frame_queue.put_nowait(None)
        except Exception:
            pass

        udp_queue.put(None)
        udp_thread.join(timeout=2)

        write_queue.put(None)
        writer_thread.join(timeout=3)

        cap.release()
        writer.release()
        cv2.destroyAllWindows()

        if yolo_proc is not None and yolo_proc.is_alive():
            yolo_proc.join(timeout=3)
            if yolo_proc.is_alive():
                yolo_proc.terminate()

        if ENABLE_FPS_DISPLAY:
            print("\n\n[Performance Monitor] Loop exited cleanly.")
        else:
            print("Stopped")


if __name__ == "__main__":
    main()

