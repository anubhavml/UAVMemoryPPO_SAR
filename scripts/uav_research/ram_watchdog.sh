#!/bin/bash
# Host-RAM guard for parallel Isaac jobs (added after a global out-of-memory crash caused by torch.compile workers).
# Every 5 s: if MemAvailable < LIMIT_GB, kill -9 the largest-RSS training / evaluation python process (that one run
# is lost and run_grid.py restarts it on the next launch) instead of letting the kernel OOM-kill the desktop.
#   bash scripts/uav_research/ram_watchdog.sh <log file> [LIMIT_GB=3] &      (stop it with kill when the batch ends)
LOG=${1:-/dev/stdout}; LIMIT_GB=${2:-3}
limit_kb=$((LIMIT_GB * 1048576))
echo "$(date -Iseconds) ram_watchdog: limit ${LIMIT_GB} GB, pid $$" >> "$LOG"
while true; do
    avail=$(awk '/MemAvailable/{print $2}' /proc/meminfo)
    if [ "$avail" -lt "$limit_kb" ]; then
        victim=$(ps -eo pid,rss,args --sort=-rss | grep -E "python.*(train\.py|evaluate_sar\.py|evaluate_baselines\.py|record_episodes\.py|check_replay_kl\.py)" \
                 | grep -v grep | head -1)
        pid=$(echo "$victim" | awk '{print $1}')
        if [ -n "$pid" ]; then
            echo "$(date -Iseconds) LOW RAM: MemAvailable $((avail / 1024)) MB < ${LIMIT_GB} GB -> kill -9 $(echo "$victim" | cut -c1-200)" >> "$LOG"
            kill -9 "$pid"
            sleep 30
        fi
    fi
    sleep 5
done
