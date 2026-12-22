for i in $(seq 1 7); do
  ffmpeg -nostdin -hide_banner -hwaccel cuda -hwaccel_device 0 -hwaccel_output_format cuda \
    -c:v hevc_cuvid -i clip.mp4 -c:v hevc_nvenc -gpu 0 -preset llhp -zerolatency 1 -b:v 10M \
    -f null - > ff_$i.log 2>&1 &
done
wait
for i in $(seq 1 7); do echo "$i $(tr '\r' '\n' < ff_$i.log | grep -o 'fps= *[0-9.]*' | tail -1)"; done

