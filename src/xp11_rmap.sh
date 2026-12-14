#!/bin/bash
# usage: rmap.sh NAME ARM [extra args]   -> maps river_eval (13 patches + oslo + cov_p0026), then p0011 alone
S=/tmp/claude-210017880/-data-P-Prosjekter2-155069-habloss-Geethen-recoverHabloss/c7ec0c2c-2d93-4dfb-8e5f-45290bd94bc7/scratchpad/xp11
cd /data/P-Prosjekter2/155069_habloss/Geethen/recoverHabloss/src
N=$1; ARM=$2; shift 2
export NATURE4_DEF=crib
PY=/home/geethen.singh/.pixi/envs/geo/bin/python
$PY infer_nature4.py --arm 20261118b/$ARM --weights-arm H_a10_W1ac25 --seeds 5 --nine --sharpen 1.0 --batch 50000 --aois oslo cov_p0026 --patches $S/river_eval.parquet "$@" > $S/${N}_main.log 2>&1
$PY infer_nature4.py --arm 20261118b/$ARM --weights-arm H_a10_W1ac25 --seeds 5 --nine --sharpen 1.0 --batch 50000 --aois cov_p0026 --patches $S/p0011.parquet "$@" > $S/${N}_p0011.log 2>&1
# p0008 OOMs at --batch 50000 inside the main run (it has 10.9 GB in use): rerun it alone, small batch
if grep -q "p0008\] FAILED" $S/${N}_main.log; then
$PY infer_nature4.py --arm 20261118b/$ARM --weights-arm H_a10_W1ac25 --seeds 5 --nine --sharpen 1.0 --batch 10000 --aois cov_p0026 --patches $S/p0008.parquet "$@" > $S/${N}_p0008.log 2>&1
fi
