#!/bin/bash
# Full e2 design (hypothesis.md), first pass without round_best; raw records go to e2_results.jsonl.
# Usage (from this folder): PYTHONPATH=<repo>/src bash run_e2.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
(python e2_bench.py --models M1,M2 --n 2000,10000 --seeds 0,1,2,3,4 --out e2_results.jsonl > /dev/null
 python e2_bench.py --models M1,M2 --n 50000 --seeds 0,1 --out e2_results.jsonl > /dev/null) &
(python e2_bench.py --models M3,M4 --n 2000,10000 --seeds 0,1,2,3,4 --out e2_results.jsonl > /dev/null
 python e2_bench.py --models M3,M4 --n 50000 --seeds 0,1 --out e2_results.jsonl > /dev/null) &
wait
