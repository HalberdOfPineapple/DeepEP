#!/bin/bash
# E10 sweep 2: serial-issue kernel (per-lane before/after stamps) for three settings, plus a no-watcher baseline with the normal kernel.
source /root/miniconda3/etc/profile.d/conda.sh && conda activate deepep
export EP_DISABLE_GIN=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTHONPATH=/root/DeepEP/experiments/observability-exploration/h100x4/common/pkg
COMMON=/root/DeepEP/experiments/observability-exploration/h100x4/common
cd "$(dirname "$0")"
run() { name=$1; shift; [ -f results/$name.pt ] && { echo "skip $name"; return; }; echo "=== $name $(date)"; taskset -c 52-103 python e10_run.py --out results/$name.pt "$@" > logs/$name.log 2>&1; echo "exit $? $(date)"; grep "rank 0: kernel\|saved\|Error" logs/$name.log | head -3; }
python $COMMON/apply_trace_patch.py --serial-issue
run serial_sms16_tok4096 --num-sms 16 --num-tokens 4096 --num-max-tokens 4096 --words last,first,mid
run serial_sms32_tok4096 --num-sms 32 --num-tokens 4096 --num-max-tokens 4096 --words last,first,mid
run serial_sms16_tok256  --num-sms 16 --num-tokens 256  --num-max-tokens 256 --first 16 --every 32 --words last,first,mid
run serial_nowatch_sms16_tok4096 --num-sms 16 --num-tokens 4096 --num-max-tokens 4096 --first 0 --every 100000 --words last
python $COMMON/apply_trace_patch.py
run nowatch_sms16_tok4096 --num-sms 16 --num-tokens 4096 --num-max-tokens 4096 --first 0 --every 100000 --words last
echo ALL DONE $(date)
