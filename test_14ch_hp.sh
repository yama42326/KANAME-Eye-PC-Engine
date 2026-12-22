for i in $(seq 1 14); do
  n=$(printf "%04d" $((100+i)))
  if ((i%2)); then D=nvh265dec; E=nvh265enc; else D=nvh265device1dec; E=nvh265device1enc; fi
  timeout 60 gst-launch-1.0 -v rtspsrc location=rtsp://192.168.10.148:554/cvcam/$n/stream1 protocols=tcp \
    ! "application/x-rtp,media=video" ! rtph265depay ! h265parse ! $D ! $E bitrate=10000 zerolatency=true preset=low-latency-hp \
    ! h265parse ! fpsdisplaysink video-sink=fakesink text-overlay=false sync=false > bench_$n.log 2>&1 &
done
sleep 45; nvidia-smi dmon -s u -c 10; wait
for f in bench_*.log; do echo "$f $(grep -o 'average: [0-9.]*' $f | tail -1)"; done



