#!/usr/bin/env python3
"""gst_rtsp_view_1ch_yolo_out4k_2.py を 7 本 (0101〜0107) 並列に起動するランチャー。

  - 1プロセス = 1ストリーム。各プロセスに URL を1本ずつ渡す。
  - GPU の割り当て: プロセス i -> GPU (i % GPU数)。
    子プロセスには CUDA_VISIBLE_DEVICES=<gpu> を設定するので、子からは担当GPUが cuda:0 に見える。
  - .engine が無い場合は、先に1本だけ起動して生成を終えてから残りを起動する（同時生成の衝突を防ぐ）。
  - 子プロセスが落ちたら RESTART_DELAY_S 秒後に自動で再起動する。
  - 各プロセスのログは logs/<チャンネル>.log に出力。
  - Ctrl+C で全プロセスを終了する。

使い方:
  python3 launch_7ch.py
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time

# ---- 設定 ----
#SCRIPT = "gst_rtsp_view_1ch_yolo_out4k_2.py"
SCRIPT = "gst_rtsp_view_1ch_yolo_out4k_2_pipeline3.py"
NUM_STREAMS = 2
FIRST_CH = 101                                   # 0101 から
URL_FMT = "rtsp://192.168.10.148:554/cvcam/{ch:04d}/stream1"
NUM_GPUS: int | None = None                      # None なら nvidia-smi から自動検出（失敗時は 1）
ENGINE_PATH = "yolo26l_imgsz1280_fp16.engine"    # スクリプト側の自動決定パスと同じ
ENGINE_WAIT_S = 900.0                            # エンジン生成を待つ最大秒数
START_INTERVAL_S = 2.0                           # 各プロセスの起動間隔（初期化が重ならないように）
RESTART_DELAY_S = 5.0                            # 落ちたときの再起動待ち
AUTO_RESTART = True
LOG_DIR = "logs"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def detect_gpus() -> int:
    if NUM_GPUS is not None:
        return NUM_GPUS
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10).stdout
        n = sum(1 for line in out.splitlines() if line.startswith("GPU "))
        return max(n, 1)
    except Exception:  # noqa: BLE001
        return 1


class Job:
    def __init__(self, idx: int, num_gpus: int) -> None:
        self.idx = idx
        self.ch = FIRST_CH + idx
        self.name = f"{self.ch:04d}"
        self.url = URL_FMT.format(ch=self.ch)
        self.gpu = idx % num_gpus
        self.proc: subprocess.Popen | None = None
        self.log = None
        self.restart_at = 0.0

    def start(self) -> None:
        os.makedirs(os.path.join(BASE_DIR, LOG_DIR), exist_ok=True)
        if self.log is not None:
            self.log.close()
        self.log = open(os.path.join(BASE_DIR, LOG_DIR, f"{self.name}.log"), "ab", buffering=0)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        env["PYTHONUNBUFFERED"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, "-u", os.path.join(BASE_DIR, SCRIPT), self.url],
            cwd=BASE_DIR,
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # 端末の Ctrl+C が直接届かないようにし、ランチャーから終了させる
        )
        print(f"[launch] {self.name}: pid={self.proc.pid} gpu={self.gpu} {self.url}", flush=True)

    def stop(self, sig: int = signal.SIGINT) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.send_signal(sig)
            except ProcessLookupError:
                pass


def main() -> None:
    num_gpus = detect_gpus()
    print(f"[launch] GPU数={num_gpus} / ストリーム数={NUM_STREAMS} / script={SCRIPT}")
    jobs = [Job(i, num_gpus) for i in range(NUM_STREAMS)]
    stopping = False

    def shutdown() -> None:
        print("\n[launch] 全プロセスを終了します...", flush=True)
        for j in jobs:
            j.stop(signal.SIGINT)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline and any(j.proc and j.proc.poll() is None for j in jobs):
            time.sleep(0.3)
        for j in jobs:
            if j.proc and j.proc.poll() is None:
                j.stop(signal.SIGKILL)
        for j in jobs:
            if j.log is not None:
                j.log.close()

    try:
        # 1) エンジンが無ければ、1本目だけ先に起動して生成完了を待つ
        engine_abs = os.path.join(BASE_DIR, ENGINE_PATH)
        remaining = list(jobs)
        if not os.path.isfile(engine_abs):
            print(f"[launch] {ENGINE_PATH} が無いため、{jobs[0].name} を先に起動してエンジン生成を待ちます")
            jobs[0].start()
            remaining = jobs[1:]
            deadline = time.monotonic() + ENGINE_WAIT_S
            while not os.path.isfile(engine_abs):
                if jobs[0].proc.poll() is not None:
                    print(f"[launch] {jobs[0].name} が終了しました。logs/{jobs[0].name}.log を確認してください", file=sys.stderr)
                    break
                if time.monotonic() > deadline:
                    print("[launch] エンジン生成待ちがタイムアウトしました", file=sys.stderr)
                    break
                time.sleep(1.0)
            time.sleep(START_INTERVAL_S)

        # 2) 残りを間隔をあけて起動
        for j in remaining:
            j.start()
            time.sleep(START_INTERVAL_S)

        # 3) 監視（落ちたら再起動）
        while not stopping:
            now = time.monotonic()
            for j in jobs:
                if j.proc is None:
                    continue
                rc = j.proc.poll()
                if rc is None:
                    continue
                if not AUTO_RESTART:
                    continue
                if j.restart_at == 0.0:
                    print(f"[launch] {j.name} が終了しました (code={rc}) -> {RESTART_DELAY_S:.0f}秒後に再起動", file=sys.stderr, flush=True)
                    j.restart_at = now + RESTART_DELAY_S
                elif now >= j.restart_at:
                    j.restart_at = 0.0
                    j.start()
            if not AUTO_RESTART and all(j.proc and j.proc.poll() is not None for j in jobs):
                break
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        stopping = True
        shutdown()


if __name__ == "__main__":
    main()
