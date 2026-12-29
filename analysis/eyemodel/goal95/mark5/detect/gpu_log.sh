while true; do echo "$(date '+%F %T') $(nvidia-smi --query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used --format=csv,noheader)" >> nets/gpu_health.log; sleep 15; done
