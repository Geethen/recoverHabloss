#!/bin/bash
# runs after the training chain; one GPU job at a time
S=/tmp/claude-210017880/-data-P-Prosjekter2-155069-habloss-Geethen-recoverHabloss/c7ec0c2c-2d93-4dfb-8e5f-45290bd94bc7/scratchpad/xp11
export S NATURE4_DEF=crib TMPDIR=/tmp/claude-210017880
PY=/home/geethen.singh/.pixi/envs/geo/bin/python
M=/data/P-Prosjekter2/155069_habloss/Geethen/recoverHabloss/data/external/hard_negatives/memory_xp11
while [ ! -f /tmp/claude-210017880/chain.done ]; do sleep 20; done
run() { n=$1; shift; if [ ! -f $S/${n}.done ]; then $S/rmap.sh "$@" ; fi; }
go() { n=$1; shift; $S/rmap.sh $n "$@"; (cd $S && $PY rsum.py $n > $S/${n}_sum.log 2>&1); touch $S/$n.done; }
[ -f $S/aaq100_s0.done ] || go aaq100_s0 H_aaq100_wmb
[ -f $S/rdq100_s0.done ] || go rdq100_s0 H_rdq100_wmb
[ -f $S/mem_aa_t80.done ] || go mem_aa_t80 H_a10_W1ac25 --hardneg-mem $M/aa_train.parquet --hardneg-mem-only-from AA --mem-tau 0.80 --mem-width 0.10
[ -f $S/mem_aa_t85.done ] || go mem_aa_t85 H_a10_W1ac25 --hardneg-mem $M/aa_train.parquet --hardneg-mem-only-from AA --mem-tau 0.85 --mem-width 0.10
[ -f $S/aaq100_s5.done ] || go aaq100_s5 H_aaq100_wmb --seed-start 5
[ -f $S/rdq100_s5.done ] || go rdq100_s5 H_rdq100_wmb --seed-start 5
[ -f $S/mem_aa_t90.done ] || go mem_aa_t90 H_a10_W1ac25 --hardneg-mem $M/aa_train.parquet --hardneg-mem-only-from AA --mem-tau 0.90 --mem-width 0.10
[ -f $S/mem_rd_t80.done ] || go mem_rd_t80 H_a10_W1ac25 --hardneg-mem $M/rd_train.parquet --hardneg-mem-only-from AA --mem-tau 0.80 --mem-width 0.10
[ -f $S/mem_aaU_t85.done ] || go mem_aaU_t85 H_a10_W1ac25 --hardneg-mem $M/aa_train.parquet --mem-tau 0.85 --mem-width 0.10
[ -f $S/rds100_s0.done ] || go rds100_s0 H_rds100_wmb
[ -f $S/rdr100_s0.done ] || go rdr100_s0 H_rdr100_wmb
[ -f $S/aaq25_s0.done ] || go aaq25_s0 H_aaq25_wmb
[ -f $S/rdq25_s0.done ] || go rdq25_s0 H_rdq25_wmb
[ -f $S/aanb100_s0.done ] || go aanb100_s0 H_aanb100_wmb
[ -f $S/acq50_s0.done ] || go acq50_s0 H_acq50_wmb
[ -f $S/rdc50_s0.done ] || go rdc50_s0 H_rdc50_wmb
[ -f $S/aa05_s0.done ] || go aa05_s0 H_aa05_wmb
[ -f $S/aaq25_s5.done ] || go aaq25_s5 H_aaq25_wmb --seed-start 5
[ -f $S/mem_rd_t85.done ] || go mem_rd_t85 H_a10_W1ac25 --hardneg-mem $M/rd_train.parquet --hardneg-mem-only-from AA --mem-tau 0.85 --mem-width 0.10
echo done > $S/maps.done
