for i in $(seq 1 7); do
  CUDA_VISIBLE_DEVICES=0 python gpu_remap_bench_2.py clip.mp4 $i out_$i.hevc > remap_$i.log 2>&1 &
done

