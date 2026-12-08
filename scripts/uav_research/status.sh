#!/bin/bash
# One-screen status of the UAV SAR experiments: what is running, done and still to come.
#   bash scripts/uav_research/status.sh            (from the repository root)
cd "$(dirname "$0")/../.."
T=Isaac-UAV-SAR-Arena12-Direct-v0
E=logs/eval/test_without_limit
TOTAL=1500
echo "=== $(date '+%Y-%m-%d %H:%M')   machine"
awk '/MemAvailable/{printf "RAM available: %.1f GB of 31.7 GB (watchdog acts below 3 GB)\n", $2/1048576}' /proc/meminfo
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader \
    | awk -F', ' '{printf "GPU %s: %s / %s, load %s, %s C\n", $1, $2, $3, $4, $5}'
df -h ~ | awk 'NR==2{print "disk free: "$4}'
echo
echo "=== training jobs running"
found=0
for p in $(pgrep -f "rsl_rl/train.py"); do
    [[ $(readlink /proc/$p/exe 2>/dev/null) == */python3* ]] || continue
    rn=$(tr '\0' ' ' < /proc/$p/cmdline | grep -o "run_name [^ ]*" | cut -d' ' -f2)
    task=$(tr '\0' ' ' < /proc/$p/cmdline | grep -o "task [^ ]*" | cut -d' ' -f2)
    log=logs/rsl_rl/_grid_stdout/${task}_${rn}.log
    it=$(grep -a "Learning iteration" $log 2>/dev/null | tail -1 | grep -o "[0-9]*/[0-9]*")
    eta=$(grep -a "ETA:" $log 2>/dev/null | tail -1 | awk '{print $2}')
    printf "  %-34s iteration %-10s ETA %s\n" "$rn" "$it" "$eta"; found=1
done
[ $found = 0 ] && echo "  none"
echo
REQ=$(cat $E/scheduler/requested.txt 2>/dev/null | tr '\n' ' ')
REQ_NETS=""; NOT_REQ=""
for l2 in mlp lstm gru gtrxl xlstm mamba; do
    [[ " $REQ " == *" $l2 "* ]] && REQ_NETS="$REQ_NETS $l2" || NOT_REQ="$NOT_REQ $l2"
done
nreq=$(echo $REQ_NETS | wc -w)
echo "=== requested runs: ${REQ_NETS:- none} ($((nreq * 20)) runs = $nreq network(s) x 4 PPO versions x 5 seeds)"
echo "    done = model_$((TOTAL-1)).pt   run@N = training now at iteration N   paused@N = stopped, resumes from checkpoint N"
echo "    FAILED@N = crashed 3 times, the scheduler gave up (needs a fix; checkpoint N kept)   . = upcoming"
running_its=""
for p in $(pgrep -f "rsl_rl/train.py"); do
    [[ $(readlink /proc/$p/exe 2>/dev/null) == */python3* ]] || continue
    rn=$(tr '\0' ' ' < /proc/$p/cmdline | grep -o "run_name [^ ]*" | cut -d' ' -f2)
    it=$(grep -a "Learning iteration" logs/rsl_rl/_grid_stdout/${T}_${rn}.log 2>/dev/null | tail -1 | grep -o "[0-9]*/" | tr -d /)
    running_its="$running_its $rn=$it"
done
nd=0; nr=0; np=0; nu=0; ng=0
TRIES=$(cat $E/scheduler/tries.json 2>/dev/null)
for l2 in $REQ_NETS; do
    for l1 in ppo dualclip lamsched dualclip_lamsched; do
        line=$(printf "  %-6s %-18s" "$l2" "$l1")
        for sd in 1 2 3 4 5; do
            rn=${l2}_${l1}_s${sd}
            exp=logs/rsl_rl/sar_arena12_${l2}_${l1}
            if ls $exp/*_${rn}/model_$((TOTAL-1)).pt > /dev/null 2>&1; then st="done"; nd=$((nd+1))
            elif [[ " $running_its " == *" $rn="* ]]; then it=${running_its##* $rn=}; it=${it%% *}; st="run@${it:-start}"; nr=$((nr+1))
            elif ck=$(ls $exp/*_${rn}/model_*.pt 2>/dev/null | grep -o "model_[0-9]*" | cut -d_ -f2 | sort -n | tail -1) && [ -n "$ck" ]; then
                if echo "$TRIES" | grep -q "\"train:$rn\": [3-9]"; then st="FAILED@$ck"; ng=$((ng+1))
                else st="paused@$ck"; np=$((np+1)); fi
            else st="."; nu=$((nu+1)); fi
            line="$line $(printf '%-11s' "$st")"
        done
        echo "$line"
    done
done
[ $nreq -gt 0 ] && echo "  total: $nd done, $nr running, $np paused (will resume), $nu upcoming$([ $ng -gt 0 ] && echo ", $ng FAILED")   (of $((nreq * 20)) requested)"
echo
echo "=== tests of requested networks (start once a network's 20 runs are done; test seed 6, 512 arenas each)"
for l2 in $REQ_NETS; do
    nt=$(ls logs/rsl_rl/sar_arena12_${l2}_{ppo,dualclip,lamsched,dualclip_lamsched}/*/model_$((TOTAL-1)).pt 2>/dev/null | wc -l)
    nc=$(ls $E/testseed6/t_*/$l2.csv 2>/dev/null | wc -l)
    printf "  %-6s training %2d/20 runs done   tests %2d/40 conditions\n" "$l2" "$nt" "$nc"
done
for p in $(pgrep -f "evaluate_sar.py|evaluate_baselines.py"); do
    [[ $(readlink /proc/$p/exe 2>/dev/null) == */python3* ]] || continue
    c=$(tr '\0' ' ' < /proc/$p/cmdline); echo "  test running now: $(echo "$c" | grep -o 'condition [^ ]*')  ($(echo "$c" | grep -o 'testseed6[a-z_]*/[a-z0-9_]*/[a-z0-9_]*.csv' | cut -d/ -f3 | cut -d. -f1))"
done
echo
if [ -n "$NOT_REQ" ]; then
    echo "=== not requested yet:$NOT_REQ"
    echo "    start with e.g.: bash scripts/uav_research/run_batch.sh${NOT_REQ}   (or: run_batch.sh memory / all)"
    echo
fi
echo "=== 15 m arena test (6 conditions x requested networks; start: run_batch.sh arena15)"
for l2 in $REQ_NETS; do
    na=0; for f in $E/testseed6/a15_*/$l2.csv; do [ -f "$f" ] && [ $(($(wc -l < "$f") - 1)) -ge 20 ] && na=$((na+1)); done
    printf "  %-6s 15 m tests %d/6 conditions\n" "$l2" "$na"
done
echo
if [[ " $REQ " == *" controls "* ]]; then
    echo "=== mechanism controls (seeds 1-5; then 46 tests each)"
    for cell in gru_ppo_floor05 lstm_ppo_floor05 mlp_ppo_floor05 mlp_dualclip_lamsched_cap1; do
        line=$(printf "  %-26s" "$cell")
        for sd in 1 2 3 4 5; do
            rn=${cell}_s${sd}; exp=logs/rsl_rl/sar_arena12_${cell}
            if ls $exp/*_${rn}/model_$((TOTAL-1)).pt > /dev/null 2>&1; then st="done"
            elif [[ " $running_its " == *" $rn="* ]]; then it=${running_its##* $rn=}; it=${it%% *}; st="run@${it:-start}"
            elif ck=$(ls $exp/*_${rn}/model_*.pt 2>/dev/null | grep -o "model_[0-9]*" | cut -d_ -f2 | sort -n | tail -1) && [ -n "$ck" ]; then
                echo "$TRIES" | grep -q "\"train:$rn\": [3-9]" && st="FAILED@$ck" || st="paused@$ck"
            else st="."; fi
            line="$line $(printf '%-11s' "$st")"
        done
        nc=0; for f in $E/testseed6_controls/*/$cell.csv; do [ -f "$f" ] && [ $(($(wc -l < "$f") - 1)) -ge 5 ] && nc=$((nc+1)); done
        echo "$line  tests $nc/46"
    done
    echo
fi
if [[ " $REQ " == *" baselines "* ]]; then
    nb=0; for f in $E/testseed6_baselines/*/baselines.csv; do [ -f "$f" ] && [ $(($(wc -l < "$f") - 1)) -ge 3 ] && nb=$((nb+1)); done
    echo "=== classical baselines (lawnmower, belief, privileged lawnmower): $nb/46 conditions"
    echo
fi
# --- one health line; details only when something needs attention (since the latest scheduler start)
SO=$E/scheduler.out; WL=$E/ram_watchdog.log
since=$(grep -a "scheduler started" $SO 2>/dev/null | tail -1 | cut -c2-20)
cur=$(tac $SO 2>/dev/null | sed '/scheduler started/q' | tac)
spid=$(pgrep -f "^python scripts/uav_research/scheduler.py$" | head -1)
wpid=$(pgrep -f "^bash scripts/uav_research/ram_watchdog.sh" | head -1)
nk=$(grep -a "LOW RAM" $WL 2>/dev/null | awk -v t="$since" 'substr($1,1,19) >= t' | wc -l)
nf=$(echo "$cur" | grep -c "FAILED")
ngu=$(echo "$TRIES" | grep -c "\"train:.*\": [3-9]")
echo "=== health: scheduler $([ -n "$spid" ] && echo "running since ${since/T/ }" || echo "STOPPED") | RAM watchdog $([ -n "$wpid" ] && echo on || echo OFF) | memory kills $nk | failures $nf"
[ -z "$spid" ] && [ "$nu$np$nr" != "000" ] && echo "  ! unfinished work and no scheduler: bash scripts/uav_research/run_batch.sh resume"
[ -n "$spid" ] && [ -z "$wpid" ] && echo "  ! RAM watchdog is off: bash scripts/uav_research/run_batch.sh resume (restarts it)"
[ "$nk" -gt 0 ] && echo "  memory kills since this start (each resumed from its checkpoint; last $(grep -a "LOW RAM" $WL | tail -1 | cut -c1-16 | tr T ' ')): see $WL"
[ "$ngu" -gt 0 ] && echo "  ! $ngu run(s) gave up after 3 crashes (FAILED@N above; not resumed by resume): see 'giving up' in $SO"
[ "$nf" -gt 0 ] && echo "$cur" | grep "FAILED" | tail -3 | sed 's/^/  ! /'
echo "$cur" | grep -a "waiting for\|] start " | tail -1 | grep "waiting for" | sed 's/^/  waiting now: /'   # only if no job started since
for f in $(grep -l "Traceback" logs/rsl_rl/_grid_stdout/${T}_*.log 2>/dev/null); do
    # only while the error is the latest thing in the (appended) log, i.e. the run has not trained again since
    tac $f | grep -am1 "Traceback\|Learning iteration" | grep -q Traceback || continue
    [ -z "$since" ] || [ "$(date -r $f +%Y-%m-%dT%H:%M:%S)" \> "$since" ] && echo "  ! Python error in: $f"
done
# programs outside this grid that take GPU memory (> 0.5 GB) or a lot of RAM (> 1.5 GB): the scheduler leaves room for
# them, but they can slow the grid or make a job restart
declare -A gidx; while IFS=', ' read -r i u; do gidx[$u]=$i; done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
while IFS=', ' read -r u p m; do
    cmd=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null); [[ "$cmd" == *"$PWD"/* ]] && continue
    [ "${m:-0}" -ge 512 ] && echo "  ! other program on GPU ${gidx[$u]}: $((m / 1024)).$(( (m % 1024) * 10 / 1024 )) GB  pid $p  $(echo $cmd | cut -c1-80)  (cwd $(readlink /proc/$p/cwd))"
done < <(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits)
ps -eo pid,rss,args --sort=-rss | awk 'NR>1 && $2 > 1572864' | grep -E "python|isaac|kit" | grep -v "$PWD/\|scripts/uav_research/scheduler.py" | while read -r p r c; do
    echo "  ! other program using RAM: $((r / 1048576)).$(( (r % 1048576) * 10 / 1048576 )) GB  pid $p  $(echo $c | cut -c1-80)  (cwd $(readlink /proc/$p/cwd))"
done
