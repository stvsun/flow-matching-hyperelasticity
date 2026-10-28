#!/bin/bash
# R-10: refined Taylor bar on every member of an exported ensemble and on its
# posterior mean, then the summary (analyze_taylor_ensemble.py).
#
#   bash Mesh_based_representation/run_taylor_posterior.sh <ENS_DIR> <OUT_ROOT> <SET_NAME> \
#        [NUM_STEPS=5000] [DT=2e-8] [NPAR=16] [DEVICE=cpu]
#
# Writes <OUT_ROOT>/<SET_NAME>/{000..,mean}/{qoi.npz,meta.json,stdout.log}, the job
# list (jobs.txt), the status lines of this run's jobs (status.txt), the batch log
# (batch.log, appended over reruns) and <OUT_ROOT>/<SET_NAME>_summary.json
# (+ _force_histories.npz). Exit status 0 (TAYLOR_DONE) only when every job of
# this run reported rc=0, the neo-Hookean control (NH_MU_PA) did and the
# analysis did; otherwise TAYLOR_FAILED and exit status 1.
# Settings are those of the published refined bar (h 0.5 mm, 2160 particles); the
# window is NUM_STEPS x DT (5000 x 2e-8 = 0.1 ms; 0.35 ms = 17500 steps covers the
# 0.29 ms dilatational round trip). DEVICE: cpu = the NumPy per-particle solver of
# the published runs (about 1.1 s per step); torch-cpu = the vectorised solver on
# the CPU; cuda = the vectorised solver on a GPU (then CUDA_VISIBLE_DEVICES is
# left to the caller). Every job runs with nice -n 10 and one thread.
# Environment:
#   PY        python (default: python on PATH)
#   EXTRA     extra driver flags (e.g. material options of bvp_diagnostics)
#   N_LOG     logged states over the window (default 100)
#   NH_MU_PA  also run the analytic neo-Hookean control at this mu0 [Pa] with
#             experiments/20260925_fixes_and_retraining/scripts/taylor_analytic.py
#             and compare the set with it (TB_NH_DIFF)
#   NH_MESH   also run this exported neo-Hookean mesh as a second reference
set -u
ENS=${1:?ensemble dir}; ROOT=${2:?output root}; SET=${3:?set name}
NSTEPS=${4:-5000}; DT=${5:-2e-8}; NPAR=${6:-16}; DEVICE=${7:-cpu}
PY=${PY:-python}; N_LOG=${N_LOG:-100}; EXTRA=${EXTRA:-}
SRC=$(cd "$(dirname "$0")/.." && pwd)
OUT=$ROOT/$SET
mkdir -p "$OUT"
JOBS=$OUT/jobs.txt
: > "$JOBS"
for m in "$ENS"/sample_[0-9][0-9][0-9].npz "$ENS"/sample_mean.npz; do
  [ -f "$m" ] || continue
  b=$(basename "$m" .npz); b=${b#sample_}
  echo "$m|$OUT/$b" >> "$JOBS"
done
if [ ! -s "$JOBS" ]; then
  echo "TAYLOR_FAILED $SET (no sample_NNN.npz or sample_mean.npz in $ENS)" | tee -a "$OUT/batch.log"
  exit 1
fi
REFS=$ROOT/${SET}_refs
if [ -n "${NH_MESH:-}" ]; then mkdir -p "$REFS"; echo "$NH_MESH|$REFS/nh_mesh" >> "$JOBS"; fi
echo "$(date -u +%FT%TZ) $SET: $(wc -l < "$JOBS") jobs, $NSTEPS x $DT s, device $DEVICE, $NPAR in parallel, src $SRC" | tee -a "$OUT/batch.log"

run_one() {
  IFS="|" read -r mesh out <<< "$1"
  mkdir -p "$out"
  local cvd=""
  [ "$DEVICE" = "cuda" ] && cvd="${CUDA_VISIBLE_DEVICES:-0}"
  ( cd "$SRC" && CUDA_VISIBLE_DEVICES="$cvd" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 nice -n 10 \
      $PY Mesh_based_representation/mpm_rubber_taylor_bar.py --mesh_path "$mesh" --out_dir "$out" \
      --dt "$DT" --num_steps "$NSTEPS" --grid_spacing 0.0005 --no_vtk --log_F --n_log "$N_LOG" \
      --device "$DEVICE" $EXTRA > "$out/stdout.log" 2>&1 )
  local rc=$?
  echo "$(date -u +%FT%TZ) $(basename "$out") rc=$rc"
}
export -f run_one
export SRC PY DT NSTEPS N_LOG DEVICE EXTRA
# one argument per job (NUL-separated, no -I: BSD xargs limits an -I
# replacement to 255 bytes). A job counts as done only with its own 'rc=0'
# line in this run's status.txt (batch.log keeps the earlier runs' lines), so
# a job that failed, or never ran, is a failure.
tr '\n' '\0' < "$JOBS" | xargs -0 -r -n 1 -P "$NPAR" bash -c 'run_one "$1"' _ \
  | tee "$OUT/status.txt" | tee -a "$OUT/batch.log"
n_jobs=$(wc -l < "$JOBS" | tr -d ' ')
n_ok=$(grep -c ' rc=0$' "$OUT/status.txt" || true)
n_fail=$((n_jobs - n_ok))
[ "$n_fail" = 0 ] || echo "$(date -u +%FT%TZ) WARNING: $n_fail of $n_jobs member job(s) failed (see */stdout.log)" | tee -a "$OUT/batch.log"

REF_ARGS=""
rc_ref=0
if [ -n "${NH_MU_PA:-}" ]; then
  mkdir -p "$REFS/nh_analytic"
  ( cd "$SRC" && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 nice -n 10 $PY \
      flow_hyperelastic_v2/experiments/20260925_fixes_and_retraining/scripts/taylor_analytic.py "$SRC" "$NH_MU_PA" \
      --mesh_path "$ENS/sample_mean.npz" --out_dir "$REFS/nh_analytic" --dt "$DT" --num_steps "$NSTEPS" \
      --grid_spacing 0.0005 --no_vtk --log_F --n_log "$N_LOG" --device "$DEVICE" \
      > "$REFS/nh_analytic/stdout.log" 2>&1 )
  rc_ref=$?
  echo "$(date -u +%FT%TZ) nh_analytic rc=$rc_ref" | tee -a "$OUT/batch.log"
  REF_ARGS="--ref nh_analytic=$REFS/nh_analytic"
fi
[ -n "${NH_MESH:-}" ] && REF_ARGS="$REF_ARGS --ref nh_mesh=$REFS/nh_mesh"
( cd "$SRC" && $PY Mesh_based_representation/analyze_taylor_ensemble.py --root "$ROOT" --sets "$SET" \
    --primary "$SET" $REF_ARGS --out "$ROOT/${SET}_summary.json" \
    --histories "$ROOT/${SET}_force_histories.npz" ) | tee "$ROOT/${SET}_summary.txt"
rc_an=${PIPESTATUS[0]}
if [ "$rc_an" = 0 ] && [ "$n_fail" = 0 ] && [ "$rc_ref" = 0 ]; then
  echo "TAYLOR_DONE $SET" | tee -a "$OUT/batch.log"
else
  echo "TAYLOR_FAILED $SET (member failures $n_fail, nh_analytic rc $rc_ref, analysis rc $rc_an)" | tee -a "$OUT/batch.log"
  exit 1
fi
