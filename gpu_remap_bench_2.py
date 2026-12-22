"""clip.mp4 -> NVDEC -> GPU remap (grid_sample) -> NVENC の速度測定 (映像はGPUから下ろさない)。

使い方: CUDA_VISIBLE_DEVICES=0 python gpu_remap_bench.py clip.mp4 1 out.hevc
"""
import json
import os
import sys
import time

import PyNvVideoCodec as nvc
import torch
import torch.nn.functional as F

W, H = 2160, 3840
CONFIG = os.environ.get(
    "TRANSFORM_CONFIG",
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 "camera_transform_config_feature_panorama_stitching_seam_codex2.json"),
)


def make_grid(cfg, out_w, out_h):
    """出力画素 -> 入力画素の grid_sample 用グリッド (UVは半分の解像度)。"""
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
    """NVENC に GPU メモリを渡すための CUDA array interface。"""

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


def sample(src, grid):
    return F.grid_sample(src, grid, mode="nearest", padding_mode="zeros", align_corners=False)


def main():
    path, camera_id, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    with open(CONFIG, encoding="utf-8") as f:
        cfg = next(c for c in json.load(f)["cameras"] if c["camera_id"] == camera_id)
    grid_y = make_grid(cfg, W, H)
    grid_uv = make_grid(cfg, W // 2, H // 2)

    demux = nvc.CreateDemuxer(filename=path)
    dec = nvc.CreateDecoder(gpuid=0, codec=demux.GetNvCodecId(), usedevicememory=True)
    enc = nvc.CreateEncoder(W, H, "NV12", False, codec="hevc", preset="P1",
                            tuning_info="ultra_low_latency", bitrate=10_000_000, fps=25)
    out = NV12Frame()

    count, start = 0, None
    with open(out_path, "wb") as f, torch.inference_mode():
        for packet in demux:
            for frame in dec.Decode(packet):
                src = torch.from_dlpack(frame)
                if count == 0:
                    print("decoded tensor:", tuple(src.shape), src.dtype, src.device, src.stride())
                y = src[:H, :W].float()[None, None]
                uv = src[H:H * 3 // 2, :W].reshape(H // 2, W // 2, 2).permute(2, 0, 1)[None].float() - 128

                out.buf[:H] = sample(y, grid_y)[0, 0].byte()
                uv_out = sample(uv, grid_uv)[0].add_(128).byte()
                out.buf[H:] = uv_out.permute(1, 2, 0).reshape(H // 2, W)
                torch.cuda.synchronize()  # 書き込み完了後にエンコーダへ渡す

                f.write(bytearray(enc.Encode(out)))
                count += 1
                if count == 50:  # 最初の50枚は準備時間として除く
                    start = time.perf_counter()
        f.write(bytearray(enc.EndEncode()))

    if start is None:
        print(f"frames={count}: 50枚より多い動画を使ってください")
    else:
        print(f"frames={count} fps={(count - 50) / (time.perf_counter() - start):.1f}")


if __name__ == "__main__":
    main()
