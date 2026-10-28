#!/bin/bash
# Parallel driver for rubber Taylor-bar + sphere-drop BVP ensembles.
# Uses xargs -P to fan out across cores on Euler (128 cores available).
#
# Usage:
#   ./run_rubber_ensemble_parallel.sh <repo_root> <ensemble_dir> <results_dir>
#                                     [n_samples] [n_parallel]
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
# diagonals, not the qhull ones of those runs). For the solver kinematics of
# the runs before the 2026-10 audit, add --grid_node_spacing legacy_linspace
# --gimp_gradient legacy_sign --velocity_gradient legacy_transposed to
# MATERIAL_ARGS (both drivers run the NumPy solver here), and set
# SPHERE_ARGS="--grid_nodes legacy".
# Sphere-drop-only options (env SPHERE_ARGS, default none) are appended to the
# mpm_rubber_sphere_drop.py calls only; the Taylor driver rejects them
# (e.g. --grid_nodes).
set -e
MATERIAL_ARGS=${MATERIAL_ARGS-}
SPHERE_ARGS=${SPHERE_ARGS-}
export MATERIAL_ARGS SPHERE_ARGS
REPO_ROOT=${1:-/home/ws2414/MPM_integrated_solver}
ENS_DIR=${2:-flow_hyperelastic_v2/artifacts/rubber_mpm_ensemble}
OUT_DIR=${3:-flow_hyperelastic_v2/artifacts/rubber_bvp_results}
N_SAMPLES=${4:-50}
N_PARALLEL=${5:-16}

cd "$REPO_ROOT"
mkdir -p "$OUT_DIR"/taylor "$OUT_DIR"/sphere "$OUT_DIR"/logs

echo "==> Rubber BVP ensemble (parallel)"
echo "    Ensemble dir:   $ENS_DIR"
echo "    Output dir:     $OUT_DIR"
echo "    N samples:      $N_SAMPLES"
echo "    N parallel:     $N_PARALLEL"
echo "    Material args:  $MATERIAL_ARGS"
echo "    Sphere args:    $SPHERE_ARGS"
echo "    Started:        $(date)"

# Generate jobs file: one line per BVP run (sample x {taylor, sphere})
JOBS="$OUT_DIR/jobs.txt"
> "$JOBS"
for i in $(seq -f "%03g" 0 $((N_SAMPLES - 1))); do
    MESH="$ENS_DIR/sample_${i}.npz"
    [ ! -f "$MESH" ] && continue
    TOUT="$OUT_DIR/taylor/sample_${i}"
    SOUT="$OUT_DIR/sphere/sample_${i}"
    [ ! -f "$TOUT/qoi.npz" ] && echo "taylor $i $MESH $TOUT" >> "$JOBS"
    [ ! -f "$SOUT/qoi.npz" ] && echo "sphere $i $MESH $SOUT" >> "$JOBS"
done

N_JOBS=$(wc -l < "$JOBS")
echo "    N jobs to run:  $N_JOBS"

run_one() {
    local kind="$1" idx="$2" mesh="$3" out="$4"
    mkdir -p "$out"
    local t0=$(date +%s)
    if [ "$kind" = "taylor" ]; then
        python Mesh_based_representation/mpm_rubber_taylor_bar.py \
            --mesh_path "$mesh" --out_dir "$out" --no_vtk $MATERIAL_ARGS \
            > "$out/stdout.log" 2>&1 \
            && STATUS="OK" || STATUS="FAIL"
    else
        python Mesh_based_representation/mpm_rubber_sphere_drop.py \
            --mesh_path "$mesh" --out_dir "$out" --no_vtk $MATERIAL_ARGS $SPHERE_ARGS \
            > "$out/stdout.log" 2>&1 \
            && STATUS="OK" || STATUS="FAIL"
    fi
    local t1=$(date +%s)
    echo "  [$(date +%H:%M:%S)] $kind sample_$idx: $STATUS ($((t1 - t0))s)"
    [ "$STATUS" = "OK" ]
}
export -f run_one

# Fan out jobs across N_PARALLEL workers using xargs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# xargs exits 123 (BSD: 1) when any job returned non-zero; report it instead
# of claiming success. One job line per call, split into run_one's arguments
# (NUL-separated, no -I: BSD xargs refuses an -I replacement over 255 bytes;
# -r: nothing to run when every output exists).
RC=0
tr '\n' '\0' < "$JOBS" | xargs -0 -r -n 1 -P "$N_PARALLEL" bash -c 'run_one $1' _ || RC=$?

if [ "$RC" -ne 0 ]; then
    echo "==> Ensemble finished WITH FAILURES at $(date) (xargs status $RC; see */stdout.log)"
    exit 1
fi
echo "==> Ensemble complete at $(date)"
