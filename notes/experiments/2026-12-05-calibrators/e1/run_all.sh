#!/bin/bash
# Runs the full e1 design in three single-threaded workers; raw records go to results.jsonl.
# Usage (from this folder): PYTHONPATH=<repo>/src:. bash run_all.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
S=0,1,2,3,4
(python calib_bench.py --cands hgb_qr,hgb_qr_tuned,split_conf,part_conf,hgb_clf,hgb_clf_tuned --seeds $S --out results.jsonl > /dev/null) &
(python calib_bench.py --cands catboost_qr --seeds $S --out results.jsonl > /dev/null
 python calib_bench.py --cands nn_qr --n 2000,10000 --seeds $S --out results.jsonl > /dev/null
 python calib_bench.py --cands hgb_clf_lf2iaug --n 2000,10000 --seeds $S --out results.jsonl > /dev/null
 python calib_bench.py --models M1,M2,M4 --cands hgb_clf_lf2iaug --n 50000 --seeds $S --out results.jsonl > /dev/null) &
(python calib_bench.py --cands linear_qr --n 2000,10000 --seeds $S --out results.jsonl > /dev/null
 python calib_bench.py --cands nn_cdf --n 2000 --seeds $S --out results.jsonl > /dev/null
 python calib_bench.py --models M2,M3 --cands nn_cdf --n 10000 --seeds 0,1,2 --out results.jsonl > /dev/null
 python calib_bench.py --models M2,M3 --cands nn_qr --n 50000 --seeds 0 --out results.jsonl > /dev/null) &
wait
