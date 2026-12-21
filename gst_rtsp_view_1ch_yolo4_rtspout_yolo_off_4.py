#!/usr/bin/env python3
"""1ch版 (launcher_14ch.py から14個起動する想定。単独でも使える)。
  GPU_ID 環境変数で使う物理GPUを指定する（デコードも推論もそのGPU）。
  SHOW_WINDOW=0 でローカル表示なし（mediamtx への配信のみ）。
  YOLO 環境変数: 0(既定)=YOLO OFF。推論せず 2160x3840 のまま GPU 上で デコード→H.265再エンコード→mediamtx へ配信。
                  1 = YOLO 推論あり（1080x1920 で推論 / 検出枠を描いて OUT_W x OUT_H(既定 2160x3840) へリサイズして配信）。
                  YOLO OFF のときはローカル表示(SHOW_WINDOW)は無効。ビットレートは既定 16000kbps。
  URL は引数で指定（省略時は DEFAULT_URLS）。

ストリーム (各 2160x3840) を、推論用に 1080x1920 / 表示・配信用に 720x1280 へ縮小し、
GPUごとに別プロセスで TensorRT .engine (imgsz=640) を用いて推論して、検出結果を描画した映像を
「チャンネルごとに別の RTSP H.265 ストリーム」として mediamtx へ publish する。

  出力: mediamtx 経由で rtsp://<mediamtxのIP>:8554/out/0101 ... /out/0107  (各 720x1280, H.265)
  必要: mediamtx を先に起動しておく（./mediamtx）。
        sudo apt install gstreamer1.0-rtsp   （rtspclientsink 用）

  タイル i -> GPU (i % GPU数)   ※ 7タイル / 2GPU なら GPU0: 0,2,4,6  GPU1: 1,3,5
  各GPUプロセスは担当タイルを順番に推論する。
  フレームは共有メモリ経由で渡す（推論用 1080x1920 は1タイル約6.2MBなので Queue のピクル化は避ける）。

使い方:
  python3 gst_rtsp_view_7ch_yolo3_2gpu_mp_mediamtx.py [URL ...]   （省略で 0101〜0107）
終了: Ctrl+C （SHOW_WINDOW=True の場合は 'q' キー / ウィンドウを閉じる でも可）
"""
from __future__ import annotations

import ctypes
import gc
import multiprocessing as mp
import os
import queue
import re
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

from gi.repository import GLib

Gst.init(None)

DEFAULT_URLS = [f"rtsp://192.168.10.148:554/cvcam/{n:04d}/stream1" for n in range(101, 102)]  # 引数で指定しない場合は 0101

# YOLO のON/OFF。0(既定)=OFF: 推論なし・2160x3840 のまま配信 / 1=ON: 従来動作
YOLO_ENABLE = True #os.environ.get("YOLO", "0") not in ("0", "", "off", "OFF", "false", "False")

SRC_W = 2160
SRC_H = 3840
OUT_W = 2160   # 配信解像度 (YOLO ON/OFF 共通。SRC と同じなら縮小なし)
OUT_H = 3840
TILE_W = OUT_W   # 表示・配信用タイル（= OUT）。YOLO ON でもこのサイズへ縮小/拡大して RTSP 出力する
TILE_H = OUT_H
INF_W = 480 #1080   # 推論に渡すフレーム (imgsz=640 で letterbox される)
INF_H = 640 #1920

MODEL_PATH = "yolo26l.pt"
#MODEL_PATH = "yolo26l.engine_INT8_640"
ENGINE_PATH: str | None = None  # None の場合はモデル名・imgsz・half から自動決定
IMGSZ = 640
HALF = True
CONF_THRES = 0.25
DISPLAY_SCALE = 0.25  # 5040x1280 は大きすぎるので表示時に縮小（推論・描画は元解像度）
WINDOW_NAME = "RTSP 0101-0107 (2160x3840 -> infer 1080x1920 / show 720x1280) + yolo26l Engine imgsz640, 1 process per GPU"
READY_TIMEOUT_S = 300.0

# ---- RTSP 出力 ----
SHOW_WINDOW = os.environ.get("SHOW_WINDOW", "1") != "0"         # True: 7タイルをローカルのウィンドウにも表示する（mediamtx への配信と並行）
MEDIAMTX_HOST = os.environ.get("MEDIAMTX_HOST", "127.0.0.1")  # mediamtx が動いているホスト（環境変数で変更可）
MEDIAMTX_PORT = int(os.environ.get("MEDIAMTX_PORT", "8554"))  # mediamtx の RTSP ポート（既定 8554）
MEDIAMTX_AUTH = ""           # 認証を設定している場合 "user:pass@" の形式で指定
RECONNECT_S = 3.0            # mediamtx との接続が切れたときの再接続間隔(秒)
RTSP_OUT_PREFIX = "/out"   # 公開パス: /out/0101 ... /out/0107
OUT_FPS = 30               # 出力ストリームの公称フレームレート
OUT_BITRATE_KBPS = int(os.environ.get("OUT_BITRATE_KBPS", str(max(2000, int(16000 * OUT_W * OUT_H / (2160 * 3840))))))  # 1チャンネルあたりのビットレート (kbps)
OUT_GOP = 30               # キーフレーム間隔（フレーム数）

# True にすると、GPU1 以降に割り当てたストリームを nvh265device{N}dec でデコードする
# （要 gst-inspect-1.0 | grep nvh265 で存在確認）。デコードが GPU0 に偏って遅い場合に試す。
USE_MULTI_GPU_DECODE = False  # （1ch版では GPU_ID に応じて自動で切り替えるので未使用）

# 使う物理GPUの番号。launcher_14ch.py が空いているGPUを選んで設定する。
GPU_ID = int(os.environ.get("GPU_ID", "0"))

Detection = Tuple[int, int, int, int, str, float]


# ----------------------------------------------------------------------------
# エンジン
# ----------------------------------------------------------------------------
def resolve_engine_path(model_path: str, imgsz: int, half: bool, explicit_path: str | None) -> str:
    if explicit_path:
        return explicit_path
    base, _ = os.path.splitext(model_path)
    #prec = "fp16" if half else "fp32"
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
    """GPU_ID に対応するデコーダを返す。GPU0 は nvh265dec、GPU N は nvh265deviceNdec。"""
    g = gpu + GPU_ID
    if g > 0:
        name = f"nvh265device{g}dec"
        if Gst.ElementFactory.find(name) is not None:
            return name
        print(
            f"[Decode] {name} が見つからないため nvh265dec (GPU0) を使用します"
            f"（デコードは GPU0 に載ります。gst-inspect-1.0 | grep nvh265 で確認）",
            file=sys.stderr,
        )
    return "nvh265dec"


def build_pipeline_str(urls: list[str], num_gpus: int) -> str:
    branches = []
    mixer_sinks = []

    for idx, url in enumerate(urls):
        xpos = idx * TILE_W
        decoder = pick_decoder(idx % num_gpus)
        # デコード後すぐ 1080x1920 に縮小(YUVのまま)し、tee で
        #   (a) 720x1280 へ縮小 -> compositor（表示・配信用）
        #   (b) BGR 1080x1920 -> appsink（推論用）
        # に分岐する。
        branch = (
            f"rtspsrc location={url} protocols=tcp latency=100 ! "
            f"rtph265depay ! h265parse ! {decoder} ! "
            f"video/x-raw(memory:CUDAMemory),width={SRC_W},height={SRC_H} ! "
            f"cudadownload ! video/x-raw ! "
            f"tee name=t{idx} "
            f"t{idx}. ! queue max-size-buffers=2 leaky=downstream ! "
            f"videoconvert ! videoscale method=bilinear ! "
            f"video/x-raw,width={TILE_W},height={TILE_H} ! "
            f"identity name=ts_stamp_{idx} ! "
            f"queue max-size-buffers=2 leaky=downstream ! mix.sink_{idx} "
            f"t{idx}. ! queue max-size-buffers=1 leaky=downstream ! "
            f"videoscale method=bilinear ! video/x-raw,width={INF_W},height={INF_H} ! "
            f"videoconvert ! video/x-raw,format=BGR,width={INF_W},height={INF_H} ! "
            f"appsink name=inf_{idx} emit-signals=true max-buffers=1 drop=true sync=false"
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


def pull_sample_safe(appsink, timeout_ns: int = 200 * Gst.MSECOND):
    # タイムアウト付きで取得し、データが来ない間も bus 監視と Ctrl+C が効くようにする
    if hasattr(appsink, "try_pull_sample"):
        return appsink.try_pull_sample(timeout_ns)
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
    frames_view = np.frombuffer(shm_arr, dtype=np.uint8).reshape(n_tiles, INF_H, INF_W, 3)
    det_scale = TILE_W / INF_W  # 推論フレーム座標 -> 表示タイル座標 (1080->720 なので 2/3)

    def predict(frame: np.ndarray):
        return model.predict(source=frame, imgsz=imgsz, half=half, conf=conf, device=0, verbose=False)

    model = None
    try:
        torch.cuda.set_device(0)
        print(f"[{label}] {torch.cuda.get_device_name(0)} にエンジンを読み込みます (担当 {n_tiles} タイル)", flush=True)
        model = YOLO(engine_path, task="detect")
        predict(np.zeros((INF_H, INF_W, 3), dtype=np.uint8))  # ウォームアップ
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
                        dets.append((
                            int(x1 * det_scale), int(y1 * det_scale),
                            int(x2 * det_scale), int(y2 * det_scale),
                            lb, float(c),
                        ))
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

    def __init__(self, ctx, gpu: int, tile_ids: List[int], engine_path: str) -> None:
        self.gpu = gpu
        self.tile_ids = tile_ids
        self.label = f"gpu{gpu}"
        self.engine_path = engine_path
        n = len(tile_ids)
        self.shm_arr = ctx.RawArray(ctypes.c_uint8, n * INF_H * INF_W * 3)
        self.shm_lock = ctx.Lock()
        self.shm_seq = ctx.RawValue(ctypes.c_ulonglong, 0)
        self.view = np.frombuffer(self.shm_arr, dtype=np.uint8).reshape(n, INF_H, INF_W, 3)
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
        os.environ["CUDA_VISIBLE_DEVICES"] = str(self.gpu + GPU_ID)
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

    def write_tile(self, j: int, tile: np.ndarray) -> None:
        """担当タイル j の最新 1080x1920 BGR フレームを共有メモリへ書き込む（GStreamer スレッドから呼ばれる）。"""
        with self.shm_lock:
            self.view[j] = tile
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
# RTSP H.265 出力（チャンネルごとに別ストリーム）
# ----------------------------------------------------------------------------
def channel_name(url: str, idx: int) -> str:
    """入力URLの /cvcam/0101/ から '0101' を取り出す。取れなければ連番。"""
    m = re.search(r"/(\d{4})/", url)
    return m.group(1) if m else f"{idx + 1:04d}"


def pick_encoder() -> str:
    """使える H.265 エンコーダの記述を返す（NVENC 優先、無ければ x265enc）。"""
    candidates = []
    if GPU_ID > 0:  # GPU_ID のGPUでエンコードする（無ければ下の nvh265enc = GPU0 にフォールバック）
        nv = f"nvh265device{GPU_ID}enc"
        candidates.append(f"{nv} bitrate={OUT_BITRATE_KBPS} gop-size={OUT_GOP} zerolatency=true rc-mode=cbr")
        candidates.append(f"{nv} bitrate={OUT_BITRATE_KBPS} gop-size={OUT_GOP}")
    candidates += [
        f"nvh265enc bitrate={OUT_BITRATE_KBPS} gop-size={OUT_GOP} zerolatency=true rc-mode=cbr",
        f"nvh265enc bitrate={OUT_BITRATE_KBPS} gop-size={OUT_GOP}",
        f"x265enc tune=zerolatency speed-preset=ultrafast bitrate={OUT_BITRATE_KBPS} key-int-max={OUT_GOP}",
    ]
    for cand in candidates:
        try:
            test = Gst.parse_launch(f"{cand} ! fakesink")
            test.set_state(Gst.State.NULL)
        except GLib.Error:
            continue
        print(f"[RTSP out] エンコーダ: {cand}")
        return cand
    raise RuntimeError("H.265 エンコーダ (nvh265enc / x265enc) が見つかりません")


class MediaMtxChannel:
    """1チャンネル分の publisher: appsrc -> H.265 エンコード -> rtspclientsink -> mediamtx。
    mediamtx が未起動・切断された場合は RECONNECT_S 秒ごとに再接続を試みる。"""

    def __init__(self, name: str, enc: str) -> None:
        self.name = name
        self.enc = enc
        self.url = f"rtsp://{MEDIAMTX_AUTH}{MEDIAMTX_HOST}:{MEDIAMTX_PORT}{RTSP_OUT_PREFIX}/{name}"
        self.pipeline = None
        self.appsrc = None
        self.retry_at = 0.0
        self.max_level = TILE_W * TILE_H * 3 * 3  # appsrc に溜めてよい量（3フレーム分）

    def start(self) -> None:
        launch = (
            f"appsrc name=src is-live=true format=time do-timestamp=true block=false ! "
            f"queue max-size-buffers=2 leaky=downstream ! "
            f"videoconvert ! {self.enc} ! h265parse config-interval=-1 ! "
            f"rtspclientsink name=sink location={self.url} protocols=tcp latency=0"
        )
        try:
            self.pipeline = Gst.parse_launch(launch)
        except GLib.Error as e:
            print(f"\n[mediamtx] {self.name}: パイプライン作成に失敗: {e.message}", file=sys.stderr)
            self.pipeline = None
            self.retry_at = time.monotonic() + RECONNECT_S
            return
        appsrc = self.pipeline.get_by_name("src")
        appsrc.set_property(
            "caps",
            Gst.Caps.from_string(
                f"video/x-raw,format=BGR,width={TILE_W},height={TILE_H},framerate={OUT_FPS}/1"
            ),
        )
        self.pipeline.set_state(Gst.State.PLAYING)
        self.appsrc = appsrc

    def stop(self) -> None:
        self.appsrc = None
        if self.pipeline is not None:
            self.pipeline.set_state(Gst.State.NULL)
            self.pipeline = None

    def service(self) -> None:
        """毎フレーム呼ぶ。エラー検知と再接続。"""
        now = time.monotonic()
        if self.pipeline is None:
            if now >= self.retry_at:
                self.start()
            return
        bus = self.pipeline.get_bus()
        while True:
            msg = bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS)
            if msg is None:
                return
            if msg.type == Gst.MessageType.ERROR:
                err, _ = msg.parse_error()
                print(f"\n[mediamtx] {self.name}: {err.message} -> {RECONNECT_S:.0f}秒後に再接続します", file=sys.stderr)
            else:
                print(f"\n[mediamtx] {self.name}: EOS -> {RECONNECT_S:.0f}秒後に再接続します", file=sys.stderr)
            self.stop()
            self.retry_at = now + RECONNECT_S
            return


class MediaMtxPublisher:
    """全チャンネルを mediamtx に publish する。"""

    def __init__(self, names: list[str]) -> None:
        if Gst.ElementFactory.find("rtspclientsink") is None:
            raise RuntimeError("rtspclientsink がありません: sudo apt install gstreamer1.0-rtsp")
        enc = pick_encoder()
        self.channels = [MediaMtxChannel(n, enc) for n in names]
        for ch in self.channels:
            ch.start()
            print(f"[mediamtx] publish: {ch.url}")
        print(
            f"[mediamtx] 視聴: rtsp://<mediamtxのIP>:{MEDIAMTX_PORT}{RTSP_OUT_PREFIX}/<チャンネル> "
            f"(mediamtx を起動しておいてください)"
        )

    def push_tiles(self, frame: np.ndarray) -> None:
        """合成フレームから各チャンネルのタイルを切り出して送る。"""
        for i, ch in enumerate(self.channels):
            ch.service()
            appsrc = ch.appsrc
            if appsrc is None:
                continue
            if appsrc.get_property("current-level-bytes") >= ch.max_level:
                continue  # 送信側が詰まっているのでこのフレームは捨てる
            tile = np.ascontiguousarray(frame[:, i * TILE_W : (i + 1) * TILE_W])
            appsrc.emit("push-buffer", Gst.Buffer.new_wrapped(tile.tobytes()))

    def stop(self) -> None:
        for ch in self.channels:
            ch.stop()


def make_inference_sink_callback(worker: "GpuWorker", j: int):
    """タイルごとの推論用 appsink から BGR 1080x1920 を取り出し、担当GPUの共有メモリへ書く。"""

    def on_new_sample(sink):
        sample = sink.emit("pull-sample")
        if sample is None:
            return Gst.FlowReturn.OK
        buf = sample.get_buffer()
        ok, map_info = buf.map(Gst.MapFlags.READ)
        if ok:
            try:
                arr = np.frombuffer(map_info.data, dtype=np.uint8)
                row_bytes = map_info.size // INF_H
                tile = arr.reshape((INF_H, row_bytes))[:, : INF_W * 3].reshape((INF_H, INF_W, 3))
                worker.write_tile(j, tile)
            finally:
                buf.unmap(map_info)
        return Gst.FlowReturn.OK

    return on_new_sample


# ----------------------------------------------------------------------------
# 描画
# ----------------------------------------------------------------------------
def draw_detections(frame: np.ndarray, detections: list[Detection]) -> None:
    k = max(1.0, TILE_H / 1280)  # 720x1280 基準の線幅・文字サイズを、タイル高さに合わせて拡大
    fs = 0.6 * k
    th_line = max(2, int(round(2 * k)))
    for x1, y1, x2, y2, label, conf in detections:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), th_line)
        text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th_line)
        top_y = max(y1 - th - 8, 0)
        cv2.rectangle(frame, (x1, top_y), (x1 + tw + 8, top_y + th + 6), (0, 255, 0), -1)
        cv2.putText(
            frame,
            text,
            (x1 + 4, top_y + th + 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            fs,
            (0, 0, 0),
            th_line,
            cv2.LINE_AA,
        )


# ----------------------------------------------------------------------------
# YOLO OFF: 2160x3840 のまま GPU 上で デコード -> H.265 エンコード -> mediamtx
# （CPUコピー・BGR変換・縮小なし）
# ----------------------------------------------------------------------------
def run_passthrough(urls: list[str]) -> None:
    if Gst.ElementFactory.find("rtspclientsink") is None:
        print("rtspclientsink がありません: sudo apt install gstreamer1.0-rtsp", file=sys.stderr)
        sys.exit(1)
    if len(urls) > 1:
        print(f"[Warn] 1ch版なので先頭のURLのみ使用します: {urls[0]}", file=sys.stderr)
    url = urls[0]
    name = channel_name(url, 0)
    out_url = f"rtsp://{MEDIAMTX_AUTH}{MEDIAMTX_HOST}:{MEDIAMTX_PORT}{RTSP_OUT_PREFIX}/{name}"
    decoder = pick_decoder(0)
    enc = pick_encoder()
    # nvh265enc が CUDAMemory を受け付けない古い GStreamer の場合は、
    # 下の "! {enc}" の直前に "cudadownload ! videoconvert !" を入れる。
    # OUT が SRC と違うときだけ GPU 上でリサイズ（cudascale: GStreamer 1.22+）
    scale = ""
    if (OUT_W, OUT_H) != (SRC_W, SRC_H):
        scale = f"cudascale ! video/x-raw(memory:CUDAMemory),width={OUT_W},height={OUT_H} ! "
    launch = (
        f"rtspsrc location={url} protocols=tcp latency=100 ! "
        f"rtph265depay ! h265parse ! {decoder} ! "
        f"video/x-raw(memory:CUDAMemory),width={SRC_W},height={SRC_H} ! "
        f"{scale}{enc} ! h265parse config-interval=-1 ! "
        f"rtspclientsink location={out_url} protocols=tcp latency=0"
    )
    print(f"[YOLO OFF] {url} -> {out_url} ({OUT_W}x{OUT_H}, {OUT_BITRATE_KBPS}kbps)")
    if SHOW_WINDOW:
        print("[YOLO OFF] ローカル表示は無効です（配信のみ）")

    try:
        while True:
            pipeline = Gst.parse_launch(launch)
            if pipeline.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
                print("パイプラインを開始できません", file=sys.stderr)
            else:
                print("[YOLO OFF] 準備完了", flush=True)  # launcher_14ch.py が待つ文字列
                bus = pipeline.get_bus()
                while True:
                    msg = bus.timed_pop_filtered(
                        200 * Gst.MSECOND, Gst.MessageType.ERROR | Gst.MessageType.EOS
                    )
                    if msg is None:
                        continue
                    if msg.type == Gst.MessageType.ERROR:
                        err, dbg = msg.parse_error()
                        print(f"\nERROR from {msg.src.get_name()}: {err.message}", file=sys.stderr)
                        if dbg:
                            print(f"Debug: {dbg}", file=sys.stderr)
                    else:
                        print("\nEOS", file=sys.stderr)
                    break
            pipeline.set_state(Gst.State.NULL)
            print(f"{RECONNECT_S:.0f}秒後に再接続します", file=sys.stderr)
            time.sleep(RECONNECT_S)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            pipeline.set_state(Gst.State.NULL)
        except Exception:  # noqa: BLE001
            pass


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main() -> None:
    urls = sys.argv[1:] if len(sys.argv) >= 2 else DEFAULT_URLS
    if not YOLO_ENABLE:
        run_passthrough(urls)
        return
    n_tiles = len(urls)

    num_gpus = max(min(torch.cuda.device_count(), n_tiles), 1)
    print(f"[GPU] 検出された GPU 数: {torch.cuda.device_count()} / 使用: GPU{GPU_ID} / ストリーム数: {n_tiles}")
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

    # 1b) mediamtx への publisher（チャンネルごとに /out/xxxx）。失敗したらここで終了
    try:
        rtsp_out = MediaMtxPublisher([channel_name(u, i) for i, u in enumerate(urls)])
    except RuntimeError as e:
        print(f"[RTSP out] {e}", file=sys.stderr)
        pipeline.set_state(Gst.State.NULL)
        sys.exit(1)

    # 2) エンジンを用意（無ければ GPU0 で生成）
    engine_path = ensure_engine(
        MODEL_PATH,
        resolve_engine_path(MODEL_PATH, IMGSZ, HALF, ENGINE_PATH),
        IMGSZ,
        HALF,
    )
    #ENGINE_PATH = "./yolo26l.engine_INT8_640"

    # 3) GPU ごとに担当タイルを決めて子プロセスを起動（spawn）
    ctx = mp.get_context("spawn")
    workers: list[GpuWorker] = []
    for g in range(num_gpus):
        tile_ids = [i for i in range(n_tiles) if i % num_gpus == g]
        print(f"[Assign] gpu{g + GPU_ID}: タイル {tile_ids}")
        workers.append(GpuWorker(ctx, gpu=g, tile_ids=tile_ids, engine_path=engine_path))
    for w in workers:
        w.start()

    # 推論用 appsink -> 各GPUプロセスの共有メモリ
    for w in workers:
        for j, tile_idx in enumerate(w.tile_ids):
            inf_sink = pipeline.get_by_name(f"inf_{tile_idx}")
            inf_sink.connect("new-sample", make_inference_sink_callback(w, j))

    def shutdown_workers() -> None:
        rtsp_out.stop()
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

    window_name = f"{channel_name(urls[0], 0)} GPU{GPU_ID} infer {INF_W}x{INF_H} imgsz{IMGSZ} show {TILE_W}x{TILE_H}"
    win_w = int(TILE_W * n_tiles * DISPLAY_SCALE)
    win_h = int(TILE_H * DISPLAY_SCALE)
    if SHOW_WINDOW:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, win_w, win_h)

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

                    # 結果を取得し、タイルの x オフセットを加えて描画
                    gpu_fps: list[float] = []
                    for wk in workers:
                        dets_per_tile, fps = wk.get_results()
                        gpu_fps.append(fps)
                        for j, tile_idx in enumerate(wk.tile_ids):
                            off = tile_idx * TILE_W
                            draw_detections(
                                frame,
                                [(x1 + off, y1, x2 + off, y2, lb, c) for x1, y1, x2, y2, lb, c in dets_per_tile[j]],
                            )
                    # 検出描画済みの各タイルを mediamtx へ（FPS オーバーレイ前なので映像はきれいなまま）
                    rtsp_out.push_tiles(frame)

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

                    if SHOW_WINDOW:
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
                        cv2.imshow(window_name, show)

            if SHOW_WINDOW:
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        print()
        shutdown_workers()
        if SHOW_WINDOW:
            cv2.destroyAllWindows()
        pipeline.set_state(Gst.State.NULL)


if __name__ == "__main__":
    main()
