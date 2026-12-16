#!/usr/bin/env python3
"""14ストリーム (0101〜0114, 各 2160x3840) を各 720x1280 に縮小して 7列x2行 のグリッド表示し、
GPUごとに別プロセスで TensorRT .engine を用いて推論し、結果を描画する。

  タイル i -> GPU (i % GPU数)   ※ 14タイル / 2GPU なら GPU0: 偶数番  GPU1: 奇数番（各7タイル）
  各GPUプロセスは担当タイルを順番に推論する。
  フレームは共有メモリ経由で渡す（1GPUあたり7タイルで約19MB/フレームなので Queue のピクル化は避ける）。

使い方:
  python3 gst_rtsp_view_14ch_yolo3_2gpu_mp.py [URL ...]   （省略で 0101〜0114）
終了: ウィンドウを閉じる / 'q' キー / Ctrl+C
"""
from __future__ import annotations

import ctypes
import gc
import multiprocessing as mp
import os
import queue
import sys
import time
from typing import List, Tuple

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

#DEFAULT_URLS = [f"rtsp://192.168.10.148:554/cvcam/{n:04d}/stream1" for n in range(101, 115)]  # 0101..0114
DEFAULT_URLS = [f"rtsp://192.168.10.148:554/cvcam/{n:04d}/stream1" for n in range(101, 109)]  # 0101..0114

SRC_W = 2160
SRC_H = 3840
TILE_W = 720
TILE_H = 1280
COLS = 7  # 1行あたりのタイル数（14ストリーム -> 7列 x 2行）


def grid_shape(n: int) -> tuple[int, int]:
    cols = min(COLS, n)
    rows = (n + cols - 1) // cols
    return cols, rows


def tile_origin(idx: int, n: int) -> tuple[int, int]:
    """タイル idx の合成フレーム上での左上座標 (x, y)。"""
    cols, _ = grid_shape(n)
    return (idx % cols) * TILE_W, (idx // cols) * TILE_H

MODEL_PATH = "yolo26l.pt"
ENGINE_PATH: str | None = None  # None の場合はモデル名・imgsz・half から自動決定
IMGSZ = 640 #1280
HALF = True
CONF_THRES = 0.25
DISPLAY_SCALE = 0.5  # 5040x2560 を 2520x1280 に縮小して表示（推論・描画は元解像度）
WINDOW_NAME = "RTSP 0101-0114 (2160x3840 -> 720x1280 each) + yolo26l Engine, 1 process per GPU"
READY_TIMEOUT_S = 300.0

# True にすると、GPU1 以降に割り当てたストリームを nvh265device{N}dec でデコードする
# （要 gst-inspect-1.0 | grep nvh265 で存在確認）。デコードが GPU0 に偏って遅い場合に試す。
USE_MULTI_GPU_DECODE = False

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
def pick_decoder(gpu: int) -> str:
    if USE_MULTI_GPU_DECODE and gpu > 0:
        name = f"nvh265device{gpu}dec"
        if Gst.ElementFactory.find(name) is not None:
            return name
        print(f"[Decode] {name} が見つからないため nvh265dec を使用します", file=sys.stderr)
    return "nvh265dec"


def build_pipeline_str(urls: list[str], num_gpus: int) -> str:
    branches = []
    mixer_sinks = []

    for idx, url in enumerate(urls):
        xpos, ypos = tile_origin(idx, len(urls))
        decoder = pick_decoder(idx % num_gpus)
        branch = (
            f"rtspsrc location={url} protocols=tcp latency=100 ! "
            f"rtph265depay ! h265parse ! {decoder} ! "
            f"video/x-raw(memory:CUDAMemory),width={SRC_W},height={SRC_H} ! "
            f"cudadownload ! video/x-raw ! "
            f"videoconvert ! videoscale method=bilinear ! "
            f"video/x-raw,width={TILE_W},height={TILE_H} ! "
            f"identity name=ts_stamp_{idx} ! "
            f"queue max-size-buffers=2 leaky=downstream ! mix.sink_{idx}"
        )
        branches.append(branch)
        mixer_sinks.append(f"sink_{idx}::xpos={xpos} sink_{idx}::ypos={ypos}")

    cols, rows = grid_shape(len(urls))
    total_w = TILE_W * cols
    total_h = TILE_H * rows
    compositor_str = (
        f"compositor name=mix latency=100000000 background=black {' '.join(mixer_sinks)} ! "
        f"video/x-raw,width={total_w},height={total_h} ! "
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
    n_tiles: int,
    engine_path: str,
    imgsz: int,
    half: bool,
    conf: float,
    shm_arr,
    shm_lock,
    shm_seq,
    out_q,
    stop_evt,
    ready_evt,
    ok_evt,
) -> None:
    """子プロセス本体。親が CUDA_VISIBLE_DEVICES を設定して起動するので、
    このプロセスからは担当GPUだけが cuda:0 として見える。"""
    frames_view = np.frombuffer(shm_arr, dtype=np.uint8).reshape(n_tiles, TILE_H, TILE_W, 3)

    def predict(frame: np.ndarray):
        return model.predict(source=frame, imgsz=imgsz, half=half, conf=conf, device=0, verbose=False)

    model = None
    try:
        torch.cuda.set_device(0)
        print(f"[{label}] {torch.cuda.get_device_name(0)} にエンジンを読み込みます (担当 {n_tiles} タイル)", flush=True)
        model = YOLO(engine_path, task="detect")
        predict(np.zeros((TILE_H, TILE_W, 3), dtype=np.uint8))  # ウォームアップ
        ok_evt.set()
        print(f"[{label}] 準備完了", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[{label}] 初期化に失敗: {e}", file=sys.stderr, flush=True)
    finally:
        ready_evt.set()

    if not ok_evt.is_set():
        return

    last_seq = 0
    infer_count = 0
    last_time = time.monotonic()
    fps = 0.0  # このGPUの「タイル推論/秒」

    while not stop_evt.is_set():
        if shm_seq.value == last_seq:
            time.sleep(0.002)
            continue
        with shm_lock:
            snap = frames_view.copy()  # 最新フレーム群のスナップショット
            last_seq = shm_seq.value

        all_dets: list[list[Detection]] = []
        for j in range(n_tiles):
            results = predict(snap[j])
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
                        lb = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                        dets.append((int(x1), int(y1), int(x2), int(y2), lb, float(c)))
            all_dets.append(dets)
            infer_count += 1

        now = time.monotonic()
        elapsed = now - last_time
        if elapsed >= 1.0:
            fps = infer_count / elapsed
            infer_count = 0
            last_time = now

        try:
            out_q.put_nowait((all_dets, fps))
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
    """親プロセス側のハンドル。1 GPU = 1 プロセス。複数タイルを担当する。"""

    def __init__(self, ctx, gpu: int, tile_ids: List[int], engine_path: str, n_total: int) -> None:
        self.gpu = gpu
        self.n_total = n_total
        self.tile_ids = tile_ids
        self.label = f"gpu{gpu}"
        self.engine_path = engine_path
        n = len(tile_ids)
        self.shm_arr = ctx.RawArray(ctypes.c_uint8, n * TILE_H * TILE_W * 3)
        self.shm_lock = ctx.Lock()
        self.shm_seq = ctx.RawValue(ctypes.c_ulonglong, 0)
        self.view = np.frombuffer(self.shm_arr, dtype=np.uint8).reshape(n, TILE_H, TILE_W, 3)
        self.out_q = ctx.Queue(maxsize=4)
        self.stop_evt = ctx.Event()
        self.ready_evt = ctx.Event()
        self.ok_evt = ctx.Event()
        self._ctx = ctx
        self.proc = None
        self._last: tuple[list[list[Detection]], float] = ([[] for _ in tile_ids], 0.0)

    def start(self) -> None:
        # spawn は start() 時点の環境変数を子に引き継ぐ。
        # 子が import するより前に CUDA_VISIBLE_DEVICES を効かせるため、親側で一時的に設定する。
        old = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        try:
            self.proc = self._ctx.Process(
                target=gpu_worker_main,
                args=(
                    self.label,
                    len(self.tile_ids),
                    self.engine_path,
                    IMGSZ,
                    HALF,
                    CONF_THRES,
                    self.shm_arr,
                    self.shm_lock,
                    self.shm_seq,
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

    def submit_frame(self, frame: np.ndarray) -> None:
        """合成フレームから担当タイルを共有メモリへ書き込む。"""
        with self.shm_lock:
            for j, i in enumerate(self.tile_ids):
                ox, oy = tile_origin(i, self.n_total)
                self.view[j] = frame[oy : oy + TILE_H, ox : ox + TILE_W]
            self.shm_seq.value += 1

    def get_results(self) -> tuple[list[list[Detection]], float]:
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
        self.out_q.cancel_join_thread()
        self.out_q.close()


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
    urls = sys.argv[1:] if len(sys.argv) >= 2 else DEFAULT_URLS
    n_tiles = len(urls)

    num_gpus = max(min(torch.cuda.device_count(), n_tiles), 1)
    print(f"[GPU] 検出された GPU 数: {torch.cuda.device_count()} / 使用: {num_gpus} / ストリーム数: {n_tiles}")
    for i in range(torch.cuda.device_count()):
        print(f"[GPU] cuda:{i} = {torch.cuda.get_device_name(i)}")

    # 1) パイプラインを先に作る（失敗してもワーカーは何も起動していない）
    pipeline = Gst.parse_launch(build_pipeline_str(urls, num_gpus))
    appsink = pipeline.get_by_name("sink")

    stamp_probe = make_timestamp_probe(pipeline)
    for idx in range(n_tiles):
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

    # 3) GPU ごとに担当タイルを決めて子プロセスを起動（spawn）
    ctx = mp.get_context("spawn")
    workers: list[GpuWorker] = []
    for g in range(num_gpus):
        tile_ids = [i for i in range(n_tiles) if i % num_gpus == g]
        print(f"[Assign] gpu{g}: タイル {tile_ids}")
        workers.append(GpuWorker(ctx, gpu=g, tile_ids=tile_ids, engine_path=engine_path, n_total=n_tiles))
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

    cols, rows = grid_shape(n_tiles)
    win_w = int(TILE_W * cols * DISPLAY_SCALE)
    win_h = int(TILE_H * rows * DISPLAY_SCALE)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, win_w, win_h)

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

                    # 担当タイルを各GPUプロセスの共有メモリへ
                    for wk in workers:
                        wk.submit_frame(frame)

                    # 結果を取得し、タイルの x オフセットを加えて描画
                    gpu_fps: list[float] = []
                    for wk in workers:
                        dets_per_tile, fps = wk.get_results()
                        gpu_fps.append(fps)
                        for j, tile_idx in enumerate(wk.tile_ids):
                            ox, oy = tile_origin(tile_idx, n_tiles)
                            draw_detections(
                                frame,
                                [(x1 + ox, y1 + oy, x2 + ox, y2 + oy, lb, c) for x1, y1, x2, y2, lb, c in dets_per_tile[j]],
                            )
                    total_fps = sum(gpu_fps)  # 全タイルの推論回数/秒
                    per_stream = total_fps / n_tiles
                    per_gpu = " / ".join(f"{f:.1f}" for f in gpu_fps)

                    disp_frame_count += 1
                    now = time.monotonic()
                    elapsed = now - last_time
                    if elapsed >= 1.0:
                        disp_fps = disp_frame_count / elapsed
                        print(
                            f"\rDisp: {disp_fps:6.2f} FPS | YOLO: {total_fps:6.2f} infer/s "
                            f"(~{per_stream:.1f}/stream; gpu: {per_gpu})",
                            end="",
                            flush=True,
                        )
                        disp_frame_count = 0
                        last_time = now

                    cv2.putText(
                        frame,
                        f"Disp: {disp_fps:.1f} FPS | YOLO: ~{per_stream:.1f} FPS/stream ({total_fps:.1f} infer/s; gpu {per_gpu})",
                        (16, 48),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.4,
                        (0, 255, 0),
                        3,
                        cv2.LINE_AA,
                    )
                    if DISPLAY_SCALE != 1.0:
                        show = cv2.resize(frame, (win_w, win_h), interpolation=cv2.INTER_AREA)
                    else:
                        show = frame
                    cv2.imshow(WINDOW_NAME, show)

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
