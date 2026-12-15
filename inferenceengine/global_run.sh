#!/usr/bin/env bash
# Global (or any many-tile) run of the deployed model with GNU parallel.
#
#   inferenceengine/global_run.sh OUT [TILES] [JOBS] [CHUNK] [-- extra worker args]
#
#   OUT    output root (records, rasters in OUT/<zone>/, OUT/_run/ for the driver)
#   TILES  'all' (default), a CITY_AOIS name, 'w,s,e,n', a boundary file, or
#          @FILE of 2018 keys
#   JOBS   concurrent workers on this host (default 1: one nature4 worker keeps
#          the GPU busy by itself; the deployed model gained a little from 2)
#   CHUNK  tiles per job (default 25: ~10 min of work, so the ~5 s model load
#          is ~1 % and a lost job costs little)
#
# The nature4 map of all land, every layer (README 2e):
#   NATURE4_DEF=crib inferenceengine/global_run.sh OUT LAND.shp.zip 1 200 -- \
#     --model nature4 --ensemble-dir ENS --conformal CP.pkl --probs
# With TILES=all and --model nature4, sea is skipped by default: the script adds
#   --clip $LAND --clip-buffer 2000 --own-zone
# (LAND = the pinned OSM land polygons; 2 km because 500 m cut real South African
# coast). Give your own --clip to override, or --clip none for whole tiles.
# (The worker needs --clip: a chunk is a key list, it cannot see the land file itself.)
#
# Why chunks of whole tiles: a tile is exactly 64 blocks per year, each used
# whole (1.0x fetch). Cutting INSIDE a tile refetched straddling blocks
# (+44 %, the earlier GNU-parallel test) -- this never does.
#
# Two layers of retry, one source of truth:
#   * inside a job the worker isolates each tile, retries failed tiles
#     (--tile-retries passes), and exits 3 if any is still failed;
#   * GNU parallel reruns a failed job (--retries), and a later invocation of
#     this script with the same OUT reruns only failed/unfinished jobs
#     (--resume-failed); inside the job, finished tiles are skipped.
# Whether a TILE is done is decided by its record (OUT/<zone>/<stem>.json),
# never by the job log. Failure details: OUT/_failures/*.jsonl.
#
# Re-running this script is always safe: the key list, chunks and pinned index
# are frozen in OUT/_run on the first call and reused.
set -euo pipefail

PY=${PY:-/home/geethen.singh/.pixi/envs/geo/bin/python}
OUT=${1:?usage: global_run.sh OUT [TILES] [JOBS] [CHUNK] [-- worker args]}
TILES=${2:-all}
JOBS=${3:-1}
CHUNK=${4:-25}
shift $(( $# < 4 ? $# : 4 ))
[[ "${1:-}" == "--" ]] && shift
EXTRA=("$@")
LAND=${LAND:-data/external/osm_land/land-polygons-split-4326_20261211.zip}
if [[ "$TILES" == "all" && " ${EXTRA[*]:-} " == *" nature4 "* && " ${EXTRA[*]:-} " != *" --clip "* ]]; then
  EXTRA+=(--clip "$LAND" --clip-buffer 2000 --own-zone)     # skip sea (paths relative to the repo root)
fi
TIMEOUT=${TIMEOUT:-$(( CHUNK * 120 > 5400 ? CHUNK * 120 : 5400 ))}   # s per job: a full tile takes ~30 s
HALT=${HALT:-soon,fail=5%}        # stop launching once 5 % of jobs failed for good

RUN="$OUT/_run"
mkdir -p "$RUN/chunks" "$RUN/logs"
cd "$(dirname "$0")/.."           # repo root, so `-m inferenceengine` resolves

# 1. Pin ONE copy of the AEF index for the whole run: every worker plans from
#    it and its sha256 goes into every tile record.
if [[ ! -s "$RUN/aef_index.parquet" ]]; then
  src=$("$PY" -c "import asyncio; from aef_loader import AEFIndex, DataSource; \
print(asyncio.run(AEFIndex(source=DataSource.SOURCE_COOP).download()))")
  cp "$src" "$RUN/.aef_index.parquet.part" && mv "$RUN/.aef_index.parquet.part" "$RUN/aef_index.parquet"
fi
IDX="$RUN/aef_index.parquet"

# 2. Freeze the key list and the chunks (sorted, de-duplicated by the worker).
if [[ ! -s "$RUN/keys.txt" ]]; then
  "$PY" -m inferenceengine --tiles "$TILES" --list-tiles --index "$IDX" ${EXTRA[*]:-} > "$RUN/.keys.part"
  mv "$RUN/.keys.part" "$RUN/keys.txt"
fi
if ! compgen -G "$RUN/chunks/c_*" > /dev/null; then
  split -l "$CHUNK" -d -a 5 "$RUN/keys.txt" "$RUN/chunks/c_"
fi
echo "$(wc -l < "$RUN/keys.txt") tiles in $(ls "$RUN/chunks" | wc -l) chunks -> $OUT" >&2

# 3. Run. --resume-failed: a second invocation skips succeeded jobs and reruns
#    failed or never-run ones. --termseq gives the worker 5 s after SIGTERM to
#    abort its open writers and remove its staging folder.
# NB: do not set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True here -- the
# RTX Pro 6000 DC-12Q vGPU slice rejects it ("CUDA driver error: operation not
# supported" on the first allocation, 2026-11-25). OOM is handled in-process
# (sub-batch halving, DeployedEnsemble._run_safe).
set +e
parallel --joblog "$RUN/joblog.tsv" --resume-failed --retries 2 \
  --timeout "$TIMEOUT" --termseq TERM,5000,KILL,25 --halt "$HALT" -j "$JOBS" \
  "\"$PY\" -m inferenceengine --tiles @{} --output-dir \"$OUT\" --index \"$IDX\" \
     --layout zone ${EXTRA[*]:-} >> \"$RUN/logs/{/}.log\" 2>&1" \
  ::: "$RUN"/chunks/c_*
rc=$?
set -e

# 4. The truth, from the records.
"$PY" -m inferenceengine --status --tiles @"$RUN/keys.txt" --output-dir "$OUT" \
  --index "$IDX" --layout zone ${EXTRA[*]:-} | tee "$RUN/status.json"
echo "parallel exit $rc (0 = every job exited 0; per-job exit codes in $RUN/joblog.tsv: 3 = tiles still failed, 4 = circuit opened, 143 = timed out)" >&2
echo "retry failures only:  $0 $OUT   (same arguments; --resume-failed)" >&2
exit $rc
