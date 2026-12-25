#!/usr/bin/env python3
"""14ch ランチャー。

gst_rtsp_view_1ch_yolo4.py を 1ストリームにつき 1 プロセスで起動する。
起動のたびに NVML で GPU の空き状況（プロセス数 -> メモリ使用量）を調べ、
いちばん空いている GPU を GPU_ID として子に渡す。
子の「準備完了」を待ってから次を起動するので、直前に起動した分が次の判断に反映される。
子が落ちたら、その時点で空いている GPU を選び直して再起動する。

使い方:
  python3 launcher_14ch.py                 # 0101〜0114 を起動
  python3 launcher_14ch.py 101 114         # 範囲を指定（チャンネル番号）
  SHOW_WINDOW=1 python3 launcher_14ch.py   # 子のローカル表示も出す（14個は重いので既定はオフ）
終了: Ctrl+C（子も止める）
準備: pip install nvidia-ml-py
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time

import pynvml

#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gst_rtsp_view_1ch_yolo4_rtspout.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gst_rtsp_view_1ch_yolo4_rtspout_yolo_off_4.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gst_rtsp_view_1ch_yolo4_rtspout_int8.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gst_rtsp_view_1ch_yolo4_rtspout_int8_4k.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gst_rtsp_view_1ch_yolo4_rtspout_int8_paced.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gst_rtsp_view_1ch_yolo4_rtspout_int8_paced2.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gst_rtsp_view_1ch_yolo4_rtspout_4k_2.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gst_rtsp_view_1ch_yolo4_rtspout_4k_2_stat_fixed.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_gst_20261216_3_yolo_rtsp_out_id_remap_pipeline_loopmethod_metathread_motion_track_precision_latest_2.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_remap_rtsp.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_remap_yolo_rtsp.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_remap_yolo_rtsp_track_udp_gemini.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_remap_yolo_rtsp_track_udp_gemini-v3.py")
SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gpu_remap_yolo_rtsp_track_udp_coco0_20_v3.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gst_rtsp_view_1ch_yolo4_rtspout_4k_2_stat.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gst_rtsp_view_1ch_yolo4_rtspout_yolo_off_20261222_1.py")
#SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gst_rtsp_view_1ch_yolo4_rtspout_4k_2_YOLO_OFF.py")
URL_FMT = "rtsp://192.168.10.148:554/cvcam/{n:04d}/stream1"
FIRST, LAST = 101, 114          # 0101..0114
READY_TIMEOUT_S = 300.0         # 1本の準備(エンジン読込・ウォームアップ)を待つ上限
RESTART_DELAY_S = 5.0           # 落ちた子を再起動するまでの待ち
STATUS_INTERVAL_S = 30.0        # 状況表示の間隔
READY_MARK = "準備完了"          # 子が出力する準備完了の文字列


def pick_gpu() -> int:
    """プロセス数が少なく、メモリ使用量の少ない GPU の番号（物理番号）を返す。"""
    best, best_key = 0, None
    for i in range(pynvml.nvmlDeviceGetCount()):
        h = pynvml.nvmlDeviceGetHandleByIndex(i)
        try:
            n_procs = len(pynvml.nvmlDeviceGetComputeRunningProcesses(h))
        except pynvml.NVMLError:
            n_procs = 0
        used = pynvml.nvmlDeviceGetMemoryInfo(h).used
        key = (n_procs, used)
        if best_key is None or key < best_key:
            best, best_key = i, key
    return best


class Child:
    def __init__(self, n: int) -> None:
        self.n = n
        self.tag = f"{n:04d}"
        self.url = URL_FMT.format(n=n)
        self.proc: subprocess.Popen | None = None
        self.gpu = -1
        self.last_status = ""
        self.restart_at = 0.0

    def start(self) -> bool:
        """起動して準備完了まで待つ。成功なら True。"""
        self.gpu = pick_gpu()
        env = dict(
            os.environ,
            TARGET_CAMERA_ID=str(self.n - 100),
            CUDA_DEVICE_ORDER="PCI_BUS_ID",
            CUDA_VISIBLE_DEVICES=str(self.gpu),
        )
        env.setdefault("SHOW_WINDOW", "0")
        self.proc = subprocess.Popen(
            [sys.executable, "-u", SCRIPT],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        ready = threading.Event()
        proc = self.proc

        def pump() -> None:
            for line in proc.stdout:  # type: ignore[union-attr]
                line = line.rstrip("\n")
                if not line:
                    continue
                if READY_MARK in line:
                    ready.set()
                if line.endswith(" ms") and "|" in line:  # 性能表示 (FPS | YOLO FPS | 遅延)
                    self.last_status = line.strip()  # 毎秒の進捗は表示せず、定期表示に回す
                    continue
                print(f"[{self.tag}/GPU{self.gpu}] {line}", flush=True)

        threading.Thread(target=pump, daemon=True).start()

        deadline = time.monotonic() + READY_TIMEOUT_S
        while time.monotonic() < deadline:
            if ready.wait(0.5):
                print(f"[launcher] {self.tag} -> GPU{self.gpu} 起動完了", flush=True)
                return True
            if proc.poll() is not None:
                break
        print(f"[launcher] {self.tag} (GPU{self.gpu}) の起動に失敗しました", file=sys.stderr, flush=True)
        self.stop()
        return False

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def main() -> None:
    first, last = FIRST, LAST
    if len(sys.argv) == 3:
        first, last = int(sys.argv[1]), int(sys.argv[2])

    pynvml.nvmlInit()
    print(f"[launcher] GPU {pynvml.nvmlDeviceGetCount()} 枚 / チャンネル {first:04d}〜{last:04d}", flush=True)

    children = [Child(n) for n in range(first, last + 1)]
    try:
        for c in children:  # 1本ずつ順番に起動（直前の分が次のGPU選択に反映される）
            if not c.start():
                c.restart_at = time.monotonic() + RESTART_DELAY_S

        last_report = time.monotonic()
        while True:
            now = time.monotonic()
            for c in children:
                if not c.alive() and now >= c.restart_at:
                    print(f"[launcher] {c.tag} が停止中。GPUを選び直して再起動します", flush=True)
                    if not c.start():
                        c.restart_at = time.monotonic() + RESTART_DELAY_S
            if now - last_report >= STATUS_INTERVAL_S:
                last_report = now
                print("[launcher] ---- 状況 ----", flush=True)
                for c in children:
                    state = "稼働" if c.alive() else "停止"
                    print(f"  {c.tag} GPU{c.gpu} {state}  {c.last_status}", flush=True)
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        print("\n[launcher] 終了します", flush=True)
        for c in children:
            c.stop()
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
