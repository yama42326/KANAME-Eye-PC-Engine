#!/usr/bin/env python3
"""2160x3840 入力ストリームを各 720x1280 に縮小して水平タイル表示し、
タイルごとに「別プロセス・別GPU」で TensorRT .engine を用いて推論し、
バウンディングボックスと Disp/YOLO FPS を表示する。

1プロセス内で複数GPUを切り替えると illegal memory access が起きることがあるため、
GPUごとにプロセスを分け、各プロセスに CUDA_VISIBLE_DEVICES で1枚だけ見せる。
  タイル0 -> プロセス0 (物理GPU0), タイル1 -> プロセス1 (物理GPU1)

使い方:
  python3 gst_rtsp_view_frate_2win_6_yolo3_2gpu_mp.py [URL_0] [URL_1]
終了: ウィンドウを閉じる / 'q' キー / Ctrl+C
"""
from __future__ import annotations

import gc
import multiprocessing as mp
import os
import queue
import sys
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
    "rtsp://192.168.10.148:554/cvcam/0102/stream1",
    "rtsp://192.168.10.148:554/cvcam/0102/stream1",
]

SRC_W = 2160
SRC_H = 3840
TILE_W = 720
TILE_H = 1280

MODEL_PATH = "yolo26l.pt"
ENGINE_PATH: str | None = None  # None の場合はモデル名・imgsz・half から自動決定
IMGSZ = 1280
HALF = True
CONF_THRES = 0.25
WINDOW_NAME = "RTSP tiles (2160x3840 -> 720x1280 each) + yolo26l Engine, 1 process per GPU"
READY_TIMEOUT_S = 300.0

Detection = Tuple[int, int, int, int, str, float]


# ----------------------------------------------------------------------------
# エンジン
# ----------------------------------------------------------------------------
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
    base_model = YOLO(model_path, task="detect")
    exported_path = base_model.export(format="engine", imgsz=imgsz, half=half, device=0)

    if (
        exported_path
        and os.path.isfile(exported_path)
        and os.path.abspath(exported_path) != os.path.abspath(engine_path)
    ):
        os.replace(exported_path, engine_path)

    del base_model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Engine] 生成完了 ({time.monotonic() - t0:.1f}s): {engine_path}")
    return engine_path


# ----------------------------------------------------------------------------
# GStreamer
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# GPU ワーカー（子プロセス）
# ----------------------------------------------------------------------------
def gpu_worker_main(
    label: str,
    engine_path: str,
    imgsz: int,
    half: bool,
    conf: float,
    in_q,
    out_q,
    stop_evt,
    ready_evt,
    ok_evt,
) -> None:
    """子プロセス本体。親が CUDA_VISIBLE_DEVICES を設定して起動するので、
    このプロセスからは担当GPUだけが cuda:0 として見える。"""
    model = None
    try:
        torch.cuda.set_device(0)
        print(f"[{label}] {torch.cuda.get_device_name(0)} にエンジンを読み込みます", flush=True)
        model = YOLO(engine_path, task="detect")
        dummy = np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8)
        model.predict(dummy, imgsz=imgsz, half=half, conf=conf, device=0, verbose=False)
        ok_evt.set()
        print(f"[{label}] 準備完了", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[{label}] 初期化に失敗: {e}", file=sys.stderr, flush=True)
    finally:
        ready_evt.set()

    if not ok_evt.is_set():
        return

    infer_count = 0
    last_time = time.monotonic()
    fps = 0.0

    while not stop_evt.is_set():
        try:
            frame = in_q.get(timeout=0.1)
        except queue.Empty:
            continue

        results = model.predict(source=frame, imgsz=imgsz, half=half, conf=conf, device=0, verbose=False)

        dets: list[Detection] = []
        if results:
            res = results[0]
            names = res.names if hasattr(res, "names") else {}
            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                clss = boxes.cls.cpu().numpy().astype(int)
                for (x1, y1, x2, y2), c, cls_id in zip(xyxy, confs, clss):
                    label_txt = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                    dets.append((int(x1), int(y1), int(x2), int(y2), label_txt, float(c)))

        infer_count += 1
        now = time.monotonic()
        elapsed = now - last_time
        if elapsed >= 1.0:
            fps = infer_count / elapsed
            infer_count = 0
            last_time = now

        try:
            out_q.put_nowait((dets, fps))
        except queue.Full:
            pass

    # CUDA が生きているうちに、このプロセス内で解放する
    try:
        model = None
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        print(f"[{label}] リソースを解放しました", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[{label}] 解放中にエラー: {e}", file=sys.stderr, flush=True)


class GpuWorker:
    """親プロセス側のハンドル。1 GPU = 1 プロセス。"""

    def __init__(self, ctx, gpu: int, engine_path: str) -> None:
        self.gpu = gpu
        self.label = f"gpu{gpu}"
        self.engine_path = engine_path
        self.in_q = ctx.Queue(maxsize=1)
        self.out_q = ctx.Queue(maxsize=4)
        self.stop_evt = ctx.Event()
        self.ready_evt = ctx.Event()
        self.ok_evt = ctx.Event()
        self._ctx = ctx
        self.proc = None
        self._last: tuple[list[Detection], float] = ([], 0.0)

    def start(self) -> None:
        # spawn は start() の時点の環境変数を子に引き継ぐ。
        # 子が import するより前に CUDA_VISIBLE_DEVICES を効かせるため、親側で一時的に設定する。
        old = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        try:
            self.proc = self._ctx.Process(
                target=gpu_worker_main,
                args=(
                    self.label,
                    self.engine_path,
                    IMGSZ,
                    HALF,
                    CONF_THRES,
                    self.in_q,
                    self.out_q,
                    self.stop_evt,
                    self.ready_evt,
                    self.ok_evt,
                ),
                daemon=True,
                name=f"yolo-{self.label}",
            )
            self.proc.start()
        finally:
            if old is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = old

    def submit_frame(self, tile: np.ndarray) -> None:
        try:
            self.in_q.put_nowait(tile)
        except queue.Full:
            # 古いフレームを捨てて最新に置き換える
            try:
                self.in_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self.in_q.put_nowait(tile)
            except queue.Full:
                pass

    def get_results(self) -> tuple[list[Detection], float]:
        while True:
            try:
                self._last = self.out_q.get_nowait()
            except queue.Empty:
                break
        return self._last

    def stop(self) -> None:
        self.stop_evt.set()

    def join(self, timeout: float = 15.0) -> None:
        if self.proc is None:
            return
        self.proc.join(timeout=timeout)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=3.0)
        for q in (self.in_q, self.out_q):
            q.cancel_join_thread()
            q.close()


# ----------------------------------------------------------------------------
# 描画
# ----------------------------------------------------------------------------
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


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main() -> None:
    if len(sys.argv) >= 3:
        urls = sys.argv[1:3]
    elif len(sys.argv) == 2:
        urls = [sys.argv[1], DEFAULT_URLS[1]]
    else:
        urls = DEFAULT_URLS[:2]

    num_gpus = max(torch.cuda.device_count(), 1)
    print(f"[GPU] 検出された GPU 数: {num_gpus}")
    for i in range(torch.cuda.device_count()):
        print(f"[GPU] cuda:{i} = {torch.cuda.get_device_name(i)}")

    # 1) パイプラインを先に作る（失敗してもワーカーは何も起動していない）
    pipeline = Gst.parse_launch(build_pipeline_str(urls))
    appsink = pipeline.get_by_name("sink")

    stamp_probe = make_timestamp_probe(pipeline)
    for idx in range(len(urls)):
        ts_elem = pipeline.get_by_name(f"ts_stamp_{idx}")
        if ts_elem is not None:
            ts_pad = ts_elem.get_static_pad("src")
            ts_pad.add_probe(Gst.PadProbeType.BUFFER, stamp_probe)

    # 2) エンジンを用意（無ければ GPU0 で生成）
    engine_path = ensure_engine(
        MODEL_PATH,
        resolve_engine_path(MODEL_PATH, IMGSZ, HALF, ENGINE_PATH),
        IMGSZ,
        HALF,
    )

    # 3) GPU ごとに子プロセスを起動（spawn）
    ctx = mp.get_context("spawn")
    workers = [GpuWorker(ctx, gpu=i % num_gpus, engine_path=engine_path) for i in range(len(urls))]
    for w in workers:
        w.start()

    def shutdown_workers() -> None:
        for w in workers:
            w.stop()
        for w in workers:
            w.join()

    # 4) 全ワーカーの準備完了を待つ（失敗したら中止）
    deadline = time.monotonic() + READY_TIMEOUT_S
    for w in workers:
        remaining = max(deadline - time.monotonic(), 0.1)
        if not w.ready_evt.wait(timeout=remaining) or not w.ok_evt.is_set():
            print(f"[{w.label}] の初期化に失敗したため終了します", file=sys.stderr)
            shutdown_workers()
            pipeline.set_state(Gst.State.NULL)
            sys.exit(1)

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
        shutdown_workers()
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

                    # 各タイルを対応するGPUプロセスへ
                    for i, wk in enumerate(workers):
                        wk.submit_frame(np.ascontiguousarray(frame[:, i * TILE_W : (i + 1) * TILE_W]))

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
        shutdown_workers()
        cv2.destroyAllWindows()
        pipeline.set_state(Gst.State.NULL)


if __name__ == "__main__":
    main()
