#!/usr/bin/env python3
"""2160x3840 入力ストリーム（0101 / 0102 など）を各 720x1280 に縮小して水平タイル表示し、
タイルごとに別スレッド・別GPUで TensorRT .engine（なければ自動生成）を用いて推論し、
バウンディングボックスと Disp/YOLO FPS を表示する。

GPU 割り当て: タイル i -> cuda:(i % GPU数)  （RTX A5000 x2 なら タイル0=GPU0, タイル1=GPU1）

使い方:
  python3 gst_rtsp_view_frate_2win_6_yolo3_2gpu.py [URL_0] [URL_1]
終了: ウィンドウを閉じる / 'q' キー / Ctrl+C
"""
from __future__ import annotations

import gc
import os
import sys
import threading
import time
from typing import Tuple

import cv2
import gi
import numpy as np
import torch
from ultralytics import YOLO

gi.require_version("Gst", "1.0")
from gi.repository import Gst

try:
    gi.require_version("GstApp", "1.0")
    from gi.repository import GstApp
except (ValueError, ImportError):
    GstApp = None

Gst.init(None)

DEFAULT_URLS = [
    "rtsp://192.168.10.148:554/cvcam/0101/stream1",
    "rtsp://192.168.10.148:554/cvcam/0102/stream1",
]

SRC_W = 2160
SRC_H = 3840
TILE_W = 720
TILE_H = 1280

NUM_GPUS = max(torch.cuda.device_count(), 1)

MODEL_PATH = "yolo26l.pt"
ENGINE_PATH: str | None = None  # None の場合はモデル名・imgsz・half から自動決定
IMGSZ = 1280  # 各タイルは 720x1280 なので 1280 で十分（アップスケール不要）
HALF = True
CONF_THRES = 0.25
WINDOW_NAME = "RTSP tiles (2160x3840 -> 720x1280 each) + yolo26l Engine, multi-GPU"

Detection = Tuple[int, int, int, int, str, float]


def resolve_engine_path(model_path: str, imgsz: int, half: bool, explicit_path: str | None) -> str:
    if explicit_path:
        return explicit_path
    base, _ = os.path.splitext(model_path)
    prec = "fp16" if half else "fp32"
    return f"{base}_imgsz{imgsz}_{prec}.engine"


def ensure_engine(model_path: str, engine_path: str, imgsz: int, half: bool) -> str:
    """エンジンが無ければ GPU0 で生成する。生成後モデルは保持せず、パスだけ返す。"""
    if os.path.isfile(engine_path):
        print(f"[Engine] 既存のエンジンを使用します: {engine_path}")
        return engine_path

    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"ベースモデルが見つかりません: {model_path}")

    print(f"[Engine] エンジンが存在しないため生成します: {engine_path} (imgsz={imgsz}, half={half})")
    t0 = time.monotonic()
    torch.cuda.set_device(0)
    base_model = YOLO(model_path, task="detect")
    exported_path = base_model.export(format="engine", imgsz=imgsz, half=half, device=0)

    if (
        exported_path
        and os.path.isfile(exported_path)
        and os.path.abspath(exported_path) != os.path.abspath(engine_path)
    ):
        os.replace(exported_path, engine_path)

    del base_model
    torch.cuda.empty_cache()

    elapsed = time.monotonic() - t0
    print(f"[Engine] 生成完了 ({elapsed:.1f}s): {engine_path}")
    return engine_path


def build_pipeline_str(urls: list[str]) -> str:
    branches = []
    mixer_sinks = []

    for idx, url in enumerate(urls):
        xpos = idx * TILE_W
        branch = (
            f"rtspsrc location={url} protocols=tcp latency=100 ! "
            f"rtph265depay ! h265parse ! nvh265dec ! "
            f"video/x-raw(memory:CUDAMemory),width={SRC_W},height={SRC_H} ! "
            f"cudadownload ! video/x-raw ! "
            f"videoconvert ! videoscale method=bilinear ! "
            f"video/x-raw,width={TILE_W},height={TILE_H} ! "
            f"identity name=ts_stamp_{idx} ! "
            f"queue max-size-buffers=2 leaky=downstream ! mix.sink_{idx}"
        )
        branches.append(branch)
        mixer_sinks.append(f"sink_{idx}::xpos={xpos} sink_{idx}::ypos=0")

    total_w = TILE_W * len(urls)
    compositor_str = (
        f"compositor name=mix latency=100000000 background=black {' '.join(mixer_sinks)} ! "
        f"video/x-raw,width={total_w},height={TILE_H} ! "
        f"videoconvert ! video/x-raw,format=BGR ! "
        f"appsink name=sink emit-signals=false max-buffers=1 drop=true sync=false"
    )

    return " ".join(branches) + " " + compositor_str


def make_timestamp_probe(pipeline: Gst.Pipeline):
    def on_stamp(pad, info):
        buf = info.get_buffer()
        if buf is not None and buf.pts == Gst.CLOCK_TIME_NONE:
            clock = pipeline.get_clock()
            if clock is not None:
                now = clock.get_time()
                base = pipeline.get_base_time()
                if now != Gst.CLOCK_TIME_NONE and base != Gst.CLOCK_TIME_NONE and now >= base:
                    buf.pts = now - base
        return Gst.PadProbeReturn.OK

    return on_stamp


def pull_sample_safe(appsink):
    if hasattr(appsink, "pull_sample"):
        return appsink.pull_sample()
    if GstApp is not None and hasattr(GstApp, "Sink") and hasattr(GstApp.Sink, "pull_sample"):
        return GstApp.Sink.pull_sample(appsink)
    return appsink.emit("pull-sample")


class YoloInferenceWorker(threading.Thread):
    """指定GPU上で TensorRT エンジンを読み込み、最新フレームを非同期に推論するスレッド。

    TensorRT エンジンは「読み込み時にカレントだった CUDA デバイス」に紐づくため、
    モデルのロードは必ずこのスレッド内（set_device の後）で行う。
    """

    def __init__(
        self,
        engine_path: str,
        device: int,
        imgsz: int = IMGSZ,
        half: bool = HALF,
        conf: float = CONF_THRES,
        name: str = "",
    ) -> None:
        super().__init__(daemon=True, name=name or f"yolo-gpu{device}")
        self.engine_path = engine_path
        self.device = device
        self.imgsz = imgsz
        self.half = half
        self.conf = conf
        self.model: YOLO | None = None

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest_frame: np.ndarray | None = None
        self._frame_seq = 0
        self._last_processed_seq = 0

        self._detections: list[Detection] = []
        self._yolo_fps = 0.0
        self._stop_event = threading.Event()
        self.ready = threading.Event()

    def submit_frame(self, frame: np.ndarray) -> None:
        # frame は呼び出し側でコピー済み（連続メモリ）であること
        with self._cond:
            self._latest_frame = frame
            self._frame_seq += 1
            self._cond.notify()

    def get_results(self) -> tuple[list[Detection], float]:
        with self._lock:
            return list(self._detections), self._yolo_fps

    def stop(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()

    def _predict(self, frame: np.ndarray):
        return self.model.predict(
            source=frame,
            imgsz=self.imgsz,
            half=self.half,
            conf=self.conf,
            device=self.device,
            verbose=False,
        )

    def run(self) -> None:
        try:
            torch.cuda.set_device(self.device)
            print(f"[{self.name}] cuda:{self.device} ({torch.cuda.get_device_name(self.device)}) にエンジンを読み込みます")
            self.model = YOLO(self.engine_path, task="detect")

            # ウォームアップ（TensorRT コンテキスト作成をここで済ませる）
            dummy = np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8)
            self._predict(dummy)
            print(f"[{self.name}] 準備完了")
        except Exception as e:  # noqa: BLE001
            print(f"[{self.name}] 初期化に失敗: {e}", file=sys.stderr)
            return
        finally:
            self.ready.set()

        infer_count = 0
        last_time = time.monotonic()

        while not self._stop_event.is_set():
            with self._cond:
                while (
                    not self._stop_event.is_set()
                    and (self._latest_frame is None or self._frame_seq == self._last_processed_seq)
                ):
                    self._cond.wait(timeout=0.05)

                if self._stop_event.is_set():
                    break

                frame = self._latest_frame
                seq = self._frame_seq
                self._last_processed_seq = seq

            if frame is None:
                continue

            results = self._predict(frame)

            new_dets: list[Detection] = []
            if results:
                res = results[0]
                names = res.names if hasattr(res, "names") else {}
                boxes = res.boxes
                if boxes is not None and len(boxes) > 0:
                    xyxy = boxes.xyxy.cpu().numpy()
                    confs = boxes.conf.cpu().numpy()
                    clss = boxes.cls.cpu().numpy().astype(int)
                    for (x1, y1, x2, y2), c, cls_id in zip(xyxy, confs, clss):
                        label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                        new_dets.append((int(x1), int(y1), int(x2), int(y2), label, float(c)))

            infer_count += 1
            now = time.monotonic()
            elapsed = now - last_time
            with self._lock:
                self._detections = new_dets
                if elapsed >= 1.0:
                    self._yolo_fps = infer_count / elapsed
                    infer_count = 0
                    last_time = now

        self._release()

    def _release(self) -> None:
        """TensorRT のリソースを、このスレッド・このGPU上で、CUDA が生きているうちに解放する。"""
        try:
            torch.cuda.set_device(self.device)
            self.model = None
            self._latest_frame = None
            gc.collect()
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            print(f"[{self.name}] リソースを解放しました")
        except Exception as e:  # noqa: BLE001
            print(f"[{self.name}] 解放中にエラー: {e}", file=sys.stderr)


def draw_detections(frame: np.ndarray, detections: list[Detection]) -> None:
    for x1, y1, x2, y2, label, conf in detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top_y = max(y1 - th - 8, 0)
        cv2.rectangle(frame, (x1, top_y), (x1 + tw + 8, top_y + th + 6), (0, 255, 0), -1)
        cv2.putText(
            frame,
            text,
            (x1 + 4, top_y + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2,
            cv2.LINE_AA,
        )


def main() -> None:
    if len(sys.argv) >= 3:
        urls = sys.argv[1:3]
    elif len(sys.argv) == 2:
        urls = [sys.argv[1], DEFAULT_URLS[1]]
    else:
        urls = DEFAULT_URLS[:2]

    print(f"[GPU] 検出された GPU 数: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"[GPU] cuda:{i} = {torch.cuda.get_device_name(i)}")

    # エンジンを一度だけ GPU0 で用意（A5000 x2 なので同じエンジンを両GPUで使える）
    engine_path = ensure_engine(
        MODEL_PATH,
        resolve_engine_path(MODEL_PATH, IMGSZ, HALF, ENGINE_PATH),
        IMGSZ,
        HALF,
    )

    # タイルごとに 1 ワーカー、GPU はラウンドロビンで割り当て
    workers = [
        YoloInferenceWorker(
            engine_path=engine_path,
            device=i % NUM_GPUS,
            imgsz=IMGSZ,
            half=HALF,
            conf=CONF_THRES,
            name=f"yolo-tile{i}-gpu{i % NUM_GPUS}",
        )
        for i in range(len(urls))
    ]
    for w in workers:
        w.start()
    for w in workers:
        w.ready.wait()  # 全 GPU の準備ができてからストリームを開始

    pipeline = Gst.parse_launch(build_pipeline_str(urls))
    appsink = pipeline.get_by_name("sink")

    stamp_probe = make_timestamp_probe(pipeline)
    for idx in range(len(urls)):
        ts_elem = pipeline.get_by_name(f"ts_stamp_{idx}")
        if ts_elem is not None:
            ts_pad = ts_elem.get_static_pad("src")
            ts_pad.add_probe(Gst.PadProbeType.BUFFER, stamp_probe)

    bus = pipeline.get_bus()
    stop_requested = False

    def poll_bus() -> None:
        nonlocal stop_requested
        while True:
            msg = bus.pop()
            if msg is None:
                break
            t = msg.type
            if t == Gst.MessageType.EOS:
                print("\nEOS")
                stop_requested = True
            elif t == Gst.MessageType.ERROR:
                err, dbg = msg.parse_error()
                print(f"\nERROR from {msg.src.get_name()}: {err.message}", file=sys.stderr)
                if dbg:
                    print(f"Debug: {dbg}", file=sys.stderr)
                stop_requested = True
            elif t == Gst.MessageType.WARNING:
                warn, dbg = msg.parse_warning()
                print(f"\nWARNING from {msg.src.get_name()}: {warn.message}", file=sys.stderr)
            elif t == Gst.MessageType.STATE_CHANGED and msg.src == pipeline:
                old, new, _ = msg.parse_state_changed()
                print(f"state: {old.value_nick} -> {new.value_nick}")

    ret = pipeline.set_state(Gst.State.PLAYING)
    if ret == Gst.StateChangeReturn.FAILURE:
        for w in workers:
            w.stop()
        print("パイプラインを開始できません", file=sys.stderr)
        sys.exit(1)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, TILE_W * len(urls), TILE_H)

    disp_frame_count = 0
    last_time = time.monotonic()
    disp_fps = 0.0

    try:
        while not stop_requested:
            poll_bus()
            if stop_requested:
                break

            sample = pull_sample_safe(appsink)
            if sample is not None:
                buf = sample.get_buffer()
                caps = sample.get_caps()
                struct = caps.get_structure(0)
                w = struct.get_value("width")
                h = struct.get_value("height")

                ok, map_info = buf.map(Gst.MapFlags.READ)
                if ok:
                    try:
                        arr = np.frombuffer(map_info.data, dtype=np.uint8)
                        row_bytes = map_info.size // h
                        frame = arr.reshape((h, row_bytes))[:, : w * 3].reshape((h, w, 3)).copy()
                    finally:
                        buf.unmap(map_info)

                    # 各タイルを対応する GPU のワーカーへ渡す（スライスはコピーして連続メモリにする）
                    for i, wk in enumerate(workers):
                        tile = frame[:, i * TILE_W : (i + 1) * TILE_W].copy()
                        wk.submit_frame(tile)

                    # 結果を取得し、タイルの x オフセットを加えて描画
                    fps_list: list[float] = []
                    for i, wk in enumerate(workers):
                        dets, fps = wk.get_results()
                        fps_list.append(fps)
                        off = i * TILE_W
                        draw_detections(
                            frame,
                            [(x1 + off, y1, x2 + off, y2, lb, c) for x1, y1, x2, y2, lb, c in dets],
                        )
                    total_fps = sum(fps_list)
                    per_gpu = " / ".join(f"{f:.1f}" for f in fps_list)

                    disp_frame_count += 1
                    now = time.monotonic()
                    elapsed = now - last_time
                    if elapsed >= 1.0:
                        disp_fps = disp_frame_count / elapsed
                        print(
                            f"\rDisp: {disp_fps:6.2f} FPS | YOLO total: {total_fps:6.2f} FPS ({per_gpu})",
                            end="",
                            flush=True,
                        )
                        disp_frame_count = 0
                        last_time = now

                    cv2.putText(
                        frame,
                        f"Disp: {disp_fps:.1f} FPS | YOLO: {total_fps:.1f} FPS ({per_gpu})",
                        (16, 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2,
                        cv2.LINE_AA,
                    )
                    cv2.imshow(WINDOW_NAME, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        print()
        for wk in workers:
            wk.stop()
        for wk in workers:
            wk.join(timeout=15.0)  # 推論中なら完了＋解放まで待つ
        cv2.destroyAllWindows()
        pipeline.set_state(Gst.State.NULL)


if __name__ == "__main__":
    main()
