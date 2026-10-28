#!/bin/bash
# Launch N parallel refined Taylor bar runs on Euler with the same
# dt / grid_spacing / stop-frame as the deterministic MAP rerun (§2.7.1
# of the verification manual).
#
# Usage:
#   bash run_taylor_refined_ensemble.sh <repo_root> <ens_dir> <out_dir> <n_samples> <n_parallel>
#
# Notes:
#   - Uses --no_vtk (we only need qoi.npz for the posterior figures).
#   - --max_vtk_frame 20 halts after 20 output frames (=5000 steps at
#     default vtk_every=250) regardless of whether VTK is written.
#
# Material options (env MATERIAL_ARGS, passed to every driver call; see
# bvp_diagnostics.add_material_args). Default: none, i.e. the units of mu0
# come from the mesh file: schema-v2 meshes (exported after 2026-09-25)
# record them, and an override that contradicts them is refused by the
# loader. The schema-v1 ensembles (e.g. the default ENS_DIR; mu0 stored as an
# MPa numeral without units) are refused without an override: run them with
# MATERIAL_ARGS="--mu0_units MPa". Pre-2026-09-25 runs are reproduced by
# MATERIAL_ARGS="--mu0_units legacy_numeral_as_Pa --mesh_coords file
#   --hyper_blend sequential --out_of_hull nearest --allow_unphysical_K_ratio
#   --mesh_triangulation delaunay --small_strain_check off"
# (without --mesh_triangulation delaunay the loader uses the grid_bs cell
# diagonals, not the qhull ones of those runs) plus the solver kinematics of
# the runs before the 2026-10 audit, --grid_node_spacing legacy_linspace --gimp_gradient legacy_sign
# (+ --velocity_gradient legacy_transposed with the NumPy solver, device cpu).
set -e
MATERIAL_ARGS=${MATERIAL_ARGS-}
export MATERIAL_ARGS
REPO_ROOT=${1:-/home/ws2414/MPM_integrated_solver}
ENS_DIR=${2:-flow_hyperelastic_v2/artifacts/rubber_mpm_ensemble}
OUT_DIR=${3:-flow_hyperelastic_v2/artifacts/rubber_taylor_refined_results}
N_SAMPLES=${4:-20}
N_PARALLEL=${5:-20}

cd "$REPO_ROOT"
mkdir -p "$OUT_DIR"

echo "==> Refined Taylor bar ensemble"
echo "    ensemble dir:  $ENS_DIR"
echo "    output dir:    $OUT_DIR"
echo "    n_samples:     $N_SAMPLES  (sample_000..sample_$(printf '%03d' $((N_SAMPLES - 1))))"
echo "    n_parallel:    $N_PARALLEL"
echo "    config:        dt=2e-8, h=0.5mm, 5000 steps, max_vtk_frame=20"
echo "    started:       $(date)"

JOBS="$OUT_DIR/jobs.txt"
> "$JOBS"
for i in $(seq -f "%03g" 0 $((N_SAMPLES - 1))); do
    MESH="$ENS_DIR/sample_${i}.npz"
    [ ! -f "$MESH" ] && { echo "  [SKIP] sample_${i} missing"; continue; }
    OUT="$OUT_DIR/sample_${i}"
    [ -f "$OUT/qoi.npz" ] && { echo "  [SKIP] sample_${i} already done"; continue; }
    echo "$i $MESH $OUT" >> "$JOBS"
done

run_one() {
    local idx="$1" mesh="$2" out="$3"
    mkdir -p "$out"
    local t0=$(date +%s)
    python Mesh_based_representation/mpm_rubber_taylor_bar.py \
        --mesh_path "$mesh" --out_dir "$out" \
        --dt 2e-8 --num_steps 5000 --grid_spacing 0.0005 \
        --frame_index_naming --max_vtk_frame 20 \
        --no_vtk $MATERIAL_ARGS \
        > "$out/stdout.log" 2>&1 && S="OK" || S="FAIL"
    local dt=$(($(date +%s) - t0))
    echo "  [$(date +%H:%M:%S)] sample_$idx: $S (${dt}s)"
    [ "$S" = "OK" ]
}
export -f run_one
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

RC=0
cat "$JOBS" | xargs -P "$N_PARALLEL" -I {} bash -c 'run_one {}' || RC=$?

if [ "$RC" -ne 0 ]; then
    echo "==> Refined Taylor ensemble finished WITH FAILURES at $(date) (xargs status $RC)"
    exit 1
fi
echo "==> Refined Taylor ensemble complete at $(date)"
