#!/bin/bash
# E10 sweep: three settings, 8 ranks on GPUs 0-7, 5 traced repeats each, Kineto timing off/trace/trace+watch.
source /root/miniconda3/etc/profile.d/conda.sh && conda activate deepep
export EP_DISABLE_GIN=1 CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 PYTHONPATH=/root/DeepEP/experiments/observability-exploration/h100x4/common/pkg
cd "$(dirname "$0")"
run() { name=$1; shift; [ -f results/$name.pt ] && { echo "skip $name"; return; }; echo "=== $name $(date)"; taskset -c 52-103 python e10_run.py --out results/$name.pt --words last,first,mid "$@" > logs/$name.log 2>&1; echo "exit $? $(date)"; tail -12 logs/$name.log; }
run base_sms16_tok4096 --num-sms 16 --num-tokens 4096 --num-max-tokens 4096
run base_sms32_tok4096 --num-sms 32 --num-tokens 4096 --num-max-tokens 4096
run base_sms16_tok256  --num-sms 16 --num-tokens 256  --num-max-tokens 256 --first 16 --every 32
echo ALL DONE $(date)
