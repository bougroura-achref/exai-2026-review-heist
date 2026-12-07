#!/usr/bin/env bash
# One command for the whole pipeline. Two GPUs work in parallel:
#   GPU_A : xlm-roberta-large 5-fold + TF-IDF          (train_xlmr_tfidf.py)
#   GPU_B : Qwen fold0, then Qwen full                  (train_qwen.py)
# then blend.py writes out/submission_kongo_vps.csv
#
# Usage (from this folder):
#   PY=/path/to/python GPU_A=0 GPU_B=1 nohup bash run_all.sh > out/run_all.txt 2>&1 &
set -u
cd "$(dirname "$0")"
PY="${PY:-python}"
GPU_A="${GPU_A:-0}"
GPU_B="${GPU_B:-1}"
mkdir -p out
echo "[$(date +%T)] check_env"
CUDA_VISIBLE_DEVICES="$GPU_A,$GPU_B" "$PY" check_env.py || { echo "ENV NOT READY - stopping"; exit 1; }

echo "[$(date +%T)] start xlmr+tfidf on GPU $GPU_A, qwen on GPU $GPU_B"
CUDA_VISIBLE_DEVICES="$GPU_A" "$PY" train_xlmr_tfidf.py > out/stdout_xlmr.txt 2>&1 &
PID_A=$!
( CUDA_VISIBLE_DEVICES="$GPU_B" "$PY" train_qwen.py fold0 42 ; \
  CUDA_VISIBLE_DEVICES="$GPU_B" "$PY" train_qwen.py full 7 ) > out/stdout_qwen.txt 2>&1 &
PID_B=$!
wait $PID_A; RC_A=$?
echo "[$(date +%T)] xlmr+tfidf finished rc=$RC_A"
wait $PID_B; RC_B=$?
echo "[$(date +%T)] qwen finished rc=$RC_B"

echo "[$(date +%T)] blend"
"$PY" blend.py
echo "[$(date +%T)] DONE - see out/blend.log (SUMMARY) and out/submission_kongo_vps.csv"
