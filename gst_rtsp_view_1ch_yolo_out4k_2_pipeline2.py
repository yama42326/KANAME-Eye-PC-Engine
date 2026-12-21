#!/usr/bin/env python3
"""RTSP 入力 (1080x1920) を YOLO (TensorRT .engine) で推論し、検出結果を描画した映像を
2160x3840 に拡大して、H.265 の RTSP ストリームとして mediamtx へ publish する。

  入力: rtsp://192.168.10.148:554/cvcam/0101/stream1  (1080x1920, H.265)
  出力: rtsp://<mediamtxのIP>:8554/out/0101           (2160x3840, H.265)

  処理: 入力 1080x1920 のまま推論 -> 2160x3840 に拡大 -> 検出枠を x2 座標で描画（枠・文字が滲まない）
  複数URLを渡した場合は、1URL = 1スレッド、ストリーム i は GPU (i % GPU数) で推論する。

  パイプライン: PIPELINE_MODE で切り替え。
    "intel"  : Intel PC 用 (vah265dec/vah265enc, qsvh265dec/qsvh265enc, vaapih265dec/vaapih265enc を自動選択)
    "jetson" : test_gst_20261216_3_... と同じ nvv4l2decoder / nvvidconv / nvv4l2h265enc
    "x86"    : nvh265dec / nvh265enc

  必要: mediamtx を先に起動しておく（./mediamtx）。
        sudo apt install gstreamer1.0-rtsp   （rtspclientsink 用）

使い方:
  python3 gst_rtsp_view_1ch_yolo_out4k.py [URL ...]   （省略で 0101）
終了: Ctrl+C
"""
from __future__ import annotations

import gc
import os
import re
import sys
import threading
import time
from typing import List, Tuple

import cv2
import gi
import numpy as np
import torch
from ultralytics import YOLO

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst

try:
    gi.require_version("GstApp", "1.0")
    from gi.repository import GstApp  # これを import しないと appsink に try_pull_sample が生えない
except (ValueError, ImportError):
    GstApp = None

Gst.init(None)

DEFAULT_URLS = [f"rtsp://192.168.10.148:554/cvcam/{n:04d}/stream1" for n in range(101, 102)]  # 0101

# ---- サイズ ----
IN_W = 1080    # 入力（推論）サイズ
IN_H = 1920
OUT_W = 2160   # 出力サイズ
OUT_H = 3840
SCALE_X = OUT_W / IN_W
SCALE_Y = OUT_H / IN_H

# ---- YOLO ----
MODEL_PATH = "yolo26l.pt"
ENGINE_PATH: str | None = None  # None の場合はモデル名・imgsz・half から自動決定
IMGSZ = 1280
HALF = True
CONF_THRES = 0.25

# ---- RTSP 出力 ----
MEDIAMTX_HOST = "127.0.0.1"  # mediamtx が動いているホスト
MEDIAMTX_PORT = 8554         # mediamtx の RTSP ポート（既定 8554）
MEDIAMTX_AUTH = ""           # 認証を設定している場合 "user:pass@" の形式で指定
RTSP_OUT_PREFIX = "/out"     # 公開パス: /out/0101
RECONNECT_S = 3.0            # 切断時の再接続間隔(秒)
OUT_FPS = 25                 # 出力ストリームの公称フレームレート（参照スクリプトの FPS）
OUT_BITRATE_BPS = 8_000_000  # 出力ビットレート (bps)（参照スクリプトの BITRATE）
OUT_BITRATE_KBPS = OUT_BITRATE_BPS // 1000
OUT_GOP = 30                 # キーフレーム間隔（フレーム数）

# "intel" : Intel PC。VA-API (vah265dec / vah265enc) -> QSV -> 旧 vaapi の順に自動選択
# "jetson": nvv4l2decoder / nvvidconv / nvv4l2h265enc（参照スクリプトと同じ構成）
# "x86"   : nvh265dec / nvh265enc（NVIDIA dGPU 用）
# ※ YOLO の推論は引き続き CUDA (NVIDIA GPU) を使う。Intel 化するのはデコード/エンコードだけ。
PIPELINE_MODE = "intel"

# True にすると GPU1 以降に割り当てたストリームを nvh265device{N}dec でデコードする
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
    """エンジンが無ければ GPU0 で生成する。"""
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
# GStreamer ヘルパ
# ----------------------------------------------------------------------------
def channel_name(url: str, idx: int) -> str:
    """入力URLの /cvcam/0101/ から '0101' を取り出す。取れなければ連番。"""
    m = re.search(r"/(\d{4})/", url)
    return m.group(1) if m else f"{idx + 1:04d}"


def pick_decoder(gpu: int) -> str:
    if USE_MULTI_GPU_DECODE and gpu > 0:
        name = f"nvh265device{gpu}dec"
        if Gst.ElementFactory.find(name) is not None:
            return name
        print(f"[Decode] {name} が見つからないため nvh265dec を使用します", file=sys.stderr)
    return "nvh265dec"


def has_element(name: str) -> bool:
    return Gst.ElementFactory.find(name) is not None


def pick_intel_decoder() -> str:
    """Intel 用 H.265 デコーダ名。VA-API(新) -> QSV -> VA-API(旧) -> ソフトウェアの順。"""
    for name in ("vah265dec", "qsvh265dec", "vaapih265dec", "avdec_h265"):
        if has_element(name):
            print(f"[Decode] デコーダ: {name}")
            return name
    raise RuntimeError("H.265 デコーダが見つかりません (vah265dec / qsvh265dec / vaapih265dec / avdec_h265)")


def pick_encoder() -> str:
    """使える H.265 エンコーダの記述を返す。"""
    if PIPELINE_MODE == "intel":
        # bitrate は kbps。プロパティ名が合わない場合は parse_launch が失敗するので次の候補に進む。
        candidates = [
            f"vah265enc bitrate={OUT_BITRATE_KBPS} key-int-max={OUT_GOP} b-frames=0 rate-control=cbr",
            f"vah265enc bitrate={OUT_BITRATE_KBPS} key-int-max={OUT_GOP}",
            f"qsvh265enc bitrate={OUT_BITRATE_KBPS} gop-size={OUT_GOP} b-frames=0 rate-control=cbr",
            f"qsvh265enc bitrate={OUT_BITRATE_KBPS} gop-size={OUT_GOP}",
            f"vaapih265enc bitrate={OUT_BITRATE_KBPS} keyframe-period={OUT_GOP} max-bframes=0 rate-control=cbr",
            f"vaapih265enc bitrate={OUT_BITRATE_KBPS} keyframe-period={OUT_GOP}",
            f"x265enc tune=zerolatency speed-preset=ultrafast bitrate={OUT_BITRATE_KBPS} key-int-max={OUT_GOP}",
        ]
    elif PIPELINE_MODE == "jetson":
        # 参照スクリプト (gst_out) と同じエンコーダ設定
        candidates = [
            f"nvv4l2h265enc preset-level=1 control-rate=1 bitrate={OUT_BITRATE_BPS} "
            f"maxperf-enable=true insert-sps-pps=1 iframeinterval={OUT_GOP} num-B-Frames=0",
        ]
    else:
        candidates = [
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
    raise RuntimeError("H.265 エンコーダが見つかりません (vah265enc / qsvh265enc / vaapih265enc / nvv4l2h265enc / nvh265enc / x265enc)")


def build_input_launch(src_url: str, gpu: int) -> str:
    """入力: RTSP -> デコード -> IN_W x IN_H の BGR -> appsink"""
    sink = "appsink name=sink emit-signals=false sync=false drop=true max-buffers=1"
    if PIPELINE_MODE == "intel":
        dec = pick_intel_decoder()
        head = f"rtspsrc location={src_url} protocols=tcp latency=100 ! rtph265depay ! h265parse ! {dec} ! "
        if dec == "vah265dec":
            # GPU (vapostproc) でスケール + 色変換し、システムメモリの BGRx で取り出す
            return (
                head
                + f"vapostproc ! video/x-raw,format=BGRx,width={IN_W},height={IN_H} ! "
                + f"videoconvert ! video/x-raw,format=BGR ! {sink}"
            )
        if dec == "vaapih265dec":
            return (
                head
                + f"vaapipostproc ! video/x-raw,format=BGRx,width={IN_W},height={IN_H} ! "
                + f"videoconvert ! video/x-raw,format=BGR ! {sink}"
            )
        # qsvh265dec / avdec_h265: 汎用の videoconvert + videoscale
        return (
            head
            + f"videoconvert ! videoscale method=bilinear ! "
            + f"video/x-raw,format=BGR,width={IN_W},height={IN_H} ! {sink}"
        )
    if PIPELINE_MODE == "jetson":
        # 参照スクリプト (gst_in) と同じ: nvv4l2decoder -> nvvidconv -> BGRx。
        # nvvidconv でハードウェアスケール(IN_W x IN_H)し、videoconvert で BGR にする。
        return (
            f"rtspsrc location={src_url} protocols=tcp latency=100 ! "
            f"rtph265depay ! h265parse ! nvv4l2decoder ! "
            f"nvvidconv ! video/x-raw,format=BGRx,width={IN_W},height={IN_H} ! "
            f"videoconvert ! video/x-raw,format=BGR ! "
            f"{sink}"
        )
    return (
        f"rtspsrc location={src_url} protocols=tcp latency=100 ! "
        f"rtph265depay ! h265parse ! {pick_decoder(gpu)} ! "
        f"cudadownload ! video/x-raw ! "
        f"videoconvert ! videoscale method=bilinear ! "
        f"video/x-raw,format=BGR,width={IN_W},height={IN_H} ! "
        f"{sink}"
    )


def build_output_launch(enc: str, out_url: str) -> str:
    """出力: appsrc (BGR, OUT_W x OUT_H) -> H.265 エンコード -> rtspclientsink"""
    head = (
        "appsrc name=src is-live=true format=time do-timestamp=true block=false ! "
        "video/x-raw,format=BGR ! "
        "queue max-size-buffers=2 leaky=downstream ! "
    )
    if PIPELINE_MODE == "intel":
        # BGR -> NV12 (CPU) -> VA-API / QSV エンコーダ（NV12 はエンコーダ側でGPUへアップロードされる）
        return (
            head
            + "videoconvert ! video/x-raw,format=NV12 ! "
            + f"{enc} ! h265parse config-interval=-1 ! "
            + f"rtspclientsink name=sink location={out_url} protocols=tcp latency=0"
        )
    if PIPELINE_MODE == "jetson":
        # 参照スクリプト (gst_out) と同じ: BGR -> RGBA -> nvvidconv -> NVMM NV12 -> nvv4l2h265enc
        return (
            head
            + "videoconvert ! video/x-raw,format=RGBA ! "
            + "nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! "
            + f"{enc} ! h265parse ! "
            + f"rtspclientsink name=sink location={out_url} protocols=tcp async-handling=true"
        )
    return (
        head
        + f"videoconvert ! {enc} ! h265parse config-interval=-1 ! "
        + f"rtspclientsink name=sink location={out_url} protocols=tcp latency=0"
    )


def pull_sample_safe(appsink, timeout_ns: int = 200 * Gst.MSECOND):
    """タイムアウト付きで sample を取得する。古い gst-python でも動くようにフォールバックを持つ。"""
    if hasattr(appsink, "try_pull_sample"):
        return appsink.try_pull_sample(timeout_ns)
    if GstApp is not None and hasattr(GstApp, "AppSink") and hasattr(GstApp.AppSink, "try_pull_sample"):
        return GstApp.AppSink.try_pull_sample(appsink, timeout_ns)
    try:
        return appsink.emit("try-pull-sample", timeout_ns)  # GStreamer >= 1.10
    except TypeError:
        return appsink.emit("pull-sample")  # 最後の手段（ブロックする）


def drain_bus(pipeline: Gst.Pipeline, name: str, what: str) -> bool:
    """bus を処理する。ERROR / EOS があれば True（作り直しが必要）。"""
    bus = pipeline.get_bus()
    while True:
        msg = bus.pop_filtered(Gst.MessageType.ERROR | Gst.MessageType.EOS | Gst.MessageType.WARNING)
        if msg is None:
            return False
        if msg.type == Gst.MessageType.WARNING:
            warn, _ = msg.parse_warning()
            print(f"\n[{name}] {what} WARNING: {warn.message}", file=sys.stderr)
        elif msg.type == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            print(f"\n[{name}] {what} ERROR: {err.message}", file=sys.stderr)
            if dbg:
                print(f"Debug: {dbg}", file=sys.stderr)
            return True
        else:
            print(f"\n[{name}] {what} EOS", file=sys.stderr)
            return True


# ----------------------------------------------------------------------------
# 描画
# ----------------------------------------------------------------------------
def draw_detections(frame: np.ndarray, detections: list[Detection]) -> None:
    """frame は出力サイズ(2160x3840)。detections は入力サイズ(1080x1920)座標なので拡大して描画。"""
    for x1, y1, x2, y2, label, conf in detections:
        x1, x2 = int(x1 * SCALE_X), int(x2 * SCALE_X)
        y1, y2 = int(y1 * SCALE_Y), int(y2 * SCALE_Y)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
        text = f"{label} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
        top_y = max(y1 - th - 16, 0)
        cv2.rectangle(frame, (x1, top_y), (x1 + tw + 16, top_y + th + 12), (0, 255, 0), -1)
        cv2.putText(
            frame,
            text,
            (x1 + 8, top_y + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )


# ----------------------------------------------------------------------------
# 1ストリーム分の処理スレッド
# ----------------------------------------------------------------------------
class StreamWorker(threading.Thread):
    """入力RTSP(1080x1920) -> appsink -> YOLO -> 2160x3840に拡大+描画 -> appsrc -> H.265 -> mediamtx"""

    def __init__(self, idx: int, url: str, gpu: int, engine_path: str, enc: str) -> None:
        super().__init__(daemon=True, name=f"stream-{idx}")
        self.idx = idx
        self.src_url = url
        self.gpu = gpu
        self.engine_path = engine_path
        self.enc = enc
        self.name_ch = channel_name(url, idx)
        self.out_url = f"rtsp://{MEDIAMTX_AUTH}{MEDIAMTX_HOST}:{MEDIAMTX_PORT}{RTSP_OUT_PREFIX}/{self.name_ch}"
        self.stop_evt = threading.Event()
        self.ready_evt = threading.Event()
        self.ok = False

        self.in_pipe: Gst.Pipeline | None = None
        self.appsink = None
        self.out_pipe: Gst.Pipeline | None = None
        self.appsrc = None
        self.in_retry_at = 0.0
        self.out_retry_at = 0.0
        self.max_level = OUT_W * OUT_H * 3 * 3  # appsrc に溜めてよい量（3フレーム分）
        self.model = None

    # ---- 入力パイプライン ----
    def start_input(self) -> None:
        launch = build_input_launch(self.src_url, self.gpu)
        try:
            self.in_pipe = Gst.parse_launch(launch)
        except GLib.Error as e:
            print(f"\n[{self.name_ch}] 入力パイプライン作成に失敗: {e.message}", file=sys.stderr)
            self.in_pipe = None
            self.in_retry_at = time.monotonic() + RECONNECT_S
            return
        self.appsink = self.in_pipe.get_by_name("sink")
        if self.in_pipe.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            self.stop_input()
            self.in_retry_at = time.monotonic() + RECONNECT_S

    def stop_input(self) -> None:
        self.appsink = None
        if self.in_pipe is not None:
            self.in_pipe.set_state(Gst.State.NULL)
            self.in_pipe = None

    # ---- 出力パイプライン ----
    def start_output(self) -> None:
        launch = build_output_launch(self.enc, self.out_url)
        try:
            self.out_pipe = Gst.parse_launch(launch)
        except GLib.Error as e:
            print(f"\n[{self.name_ch}] 出力パイプライン作成に失敗: {e.message}", file=sys.stderr)
            self.out_pipe = None
            self.out_retry_at = time.monotonic() + RECONNECT_S
            return
        appsrc = self.out_pipe.get_by_name("src")
        appsrc.set_property(
            "caps",
            Gst.Caps.from_string(f"video/x-raw,format=BGR,width={OUT_W},height={OUT_H},framerate={OUT_FPS}/1"),
        )
        self.out_pipe.set_state(Gst.State.PLAYING)
        self.appsrc = appsrc

    def stop_output(self) -> None:
        self.appsrc = None
        if self.out_pipe is not None:
            self.out_pipe.set_state(Gst.State.NULL)
            self.out_pipe = None

    def service(self) -> None:
        """エラー検知と再接続（入力・出力とも）。"""
        now = time.monotonic()
        if self.in_pipe is None:
            if now >= self.in_retry_at:
                self.start_input()
        elif drain_bus(self.in_pipe, self.name_ch, "入力"):
            print(f"[{self.name_ch}] 入力を {RECONNECT_S:.0f}秒後に再接続します", file=sys.stderr)
            self.stop_input()
            self.in_retry_at = now + RECONNECT_S

        if self.out_pipe is None:
            if now >= self.out_retry_at:
                self.start_output()
        elif drain_bus(self.out_pipe, self.name_ch, "出力"):
            print(f"[{self.name_ch}] mediamtx へ {RECONNECT_S:.0f}秒後に再接続します", file=sys.stderr)
            self.stop_output()
            self.out_retry_at = now + RECONNECT_S

    # ---- 推論 ----
    def predict(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            source=frame, imgsz=IMGSZ, half=HALF, conf=CONF_THRES, device=self.gpu, verbose=False
        )
        dets: list[Detection] = []
        if not results:
            return dets
        res = results[0]
        names = res.names if hasattr(res, "names") else {}
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return dets
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), c, cls_id in zip(xyxy, confs, clss):
            lb = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            dets.append((int(x1), int(y1), int(x2), int(y2), lb, float(c)))
        return dets

    # ---- メインループ ----
    def run(self) -> None:
        try:
            torch.cuda.set_device(self.gpu)
            print(f"[{self.name_ch}] {torch.cuda.get_device_name(self.gpu)} にエンジンを読み込みます", flush=True)
            self.model = YOLO(self.engine_path, task="detect")
            self.model.predict(
                source=np.zeros((IN_H, IN_W, 3), dtype=np.uint8),
                imgsz=IMGSZ, half=HALF, conf=CONF_THRES, device=self.gpu, verbose=False,
            )  # ウォームアップ
            self.ok = True
            print(f"[{self.name_ch}] 準備完了", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"[{self.name_ch}] 初期化に失敗: {e}", file=sys.stderr, flush=True)
        finally:
            self.ready_evt.set()
        if not self.ok:
            return

        frame_count = 0
        last_time = time.monotonic()
        fps = 0.0

        try:
            while not self.stop_evt.is_set():
                self.service()
                if self.appsink is None:
                    time.sleep(0.05)
                    continue

                sample = pull_sample_safe(self.appsink)
                if sample is None:
                    continue
                buf = sample.get_buffer()
                struct = sample.get_caps().get_structure(0)
                w = struct.get_value("width")
                h = struct.get_value("height")

                ok, map_info = buf.map(Gst.MapFlags.READ)
                if not ok:
                    continue
                try:
                    arr = np.frombuffer(map_info.data, dtype=np.uint8)
                    row_bytes = map_info.size // h
                    small = arr.reshape((h, row_bytes))[:, : w * 3].reshape((h, w, 3)).copy()
                finally:
                    buf.unmap(map_info)

                dets = self.predict(small)

                # 2160x3840 へ拡大して、検出枠は拡大後の座標で描画
                big = cv2.resize(small, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
                draw_detections(big, dets)

                appsrc = self.appsrc
                if appsrc is not None and appsrc.get_property("current-level-bytes") < self.max_level:
                    appsrc.emit("push-buffer", Gst.Buffer.new_wrapped(big.tobytes()))

                frame_count += 1
                now = time.monotonic()
                if now - last_time >= 1.0:
                    fps = frame_count / (now - last_time)
                    frame_count = 0
                    last_time = now
                    print(f"\r[{self.name_ch}] {fps:6.2f} FPS ({len(dets)} 検出)   ", end="", flush=True)
        finally:
            self.stop_input()
            self.stop_output()
            self.model = None
            gc.collect()
            try:
                torch.cuda.synchronize(self.gpu)
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main() -> None:
    urls = sys.argv[1:] if len(sys.argv) >= 2 else DEFAULT_URLS
    n = len(urls)

    num_gpus = max(min(torch.cuda.device_count(), n), 1)
    print(f"[GPU] 検出された GPU 数: {torch.cuda.device_count()} / 使用: {num_gpus} / ストリーム数: {n}")
    for i in range(torch.cuda.device_count()):
        print(f"[GPU] cuda:{i} = {torch.cuda.get_device_name(i)}")

    if Gst.ElementFactory.find("rtspclientsink") is None:
        print("rtspclientsink がありません: sudo apt install gstreamer1.0-rtsp", file=sys.stderr)
        sys.exit(1)
    try:
        enc = pick_encoder()
    except RuntimeError as e:
        print(f"[RTSP out] {e}", file=sys.stderr)
        sys.exit(1)

    engine_path = ensure_engine(
        MODEL_PATH,
        resolve_engine_path(MODEL_PATH, IMGSZ, HALF, ENGINE_PATH),
        IMGSZ,
        HALF,
    )

    workers: List[StreamWorker] = [
        StreamWorker(i, u, gpu=i % num_gpus, engine_path=engine_path, enc=enc) for i, u in enumerate(urls)
    ]
    for w in workers:
        print(f"[{w.name_ch}] gpu{w.gpu}: {w.src_url} ({IN_W}x{IN_H}) -> {w.out_url} ({OUT_W}x{OUT_H})")
        w.start()

    for w in workers:
        w.ready_evt.wait(timeout=300.0)
        if not w.ok:
            print(f"[{w.name_ch}] の初期化に失敗したため終了します", file=sys.stderr)
            for x in workers:
                x.stop_evt.set()
            sys.exit(1)

    print(f"[mediamtx] 視聴: rtsp://<mediamtxのIP>:{MEDIAMTX_PORT}{RTSP_OUT_PREFIX}/<チャンネル>")

    try:
        while any(w.is_alive() for w in workers):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        print()
        for w in workers:
            w.stop_evt.set()
        for w in workers:
            w.join(timeout=15.0)


if __name__ == "__main__":
    main()
