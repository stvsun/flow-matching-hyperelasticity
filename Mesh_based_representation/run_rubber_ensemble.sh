#!/bin/bash
# Run the full rubber Taylor-bar + sphere-drop BVP ensemble across all
# generated (lambda_1, lambda_3) meshes. Each BVP runs sequentially on
# the same node (single-threaded NumPy), ~5-15 minutes per BVP × 50 samples
# × 2 BVPs  = ~8-25 hours total.
#
# Inputs:
#   $1 : repo root (e.g. /home/ws2414/MPM_integrated_solver)
#   $2 : ensemble dir (e.g. flow_hyperelastic_v2/artifacts/rubber_mpm_ensemble)
#   $3 : results dir (e.g. flow_hyperelastic_v2/artifacts/rubber_bvp_results)
#   $4 : number of samples to run (optional, default = all)
#   $5 : which bvp: taylor | sphere | both (default = both)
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
set -o pipefail
MATERIAL_ARGS=${MATERIAL_ARGS-}
SPHERE_ARGS=${SPHERE_ARGS-}
N_FAIL=0
REPO_ROOT=${1:-/home/ws2414/MPM_integrated_solver}
ENS_DIR=${2:-flow_hyperelastic_v2/artifacts/rubber_mpm_ensemble}
OUT_DIR=${3:-flow_hyperelastic_v2/artifacts/rubber_bvp_results}
N_SAMPLES=${4:-50}
WHICH=${5:-both}

cd "$REPO_ROOT"
mkdir -p "$OUT_DIR"/taylor "$OUT_DIR"/sphere

echo "==> BVP ensemble run"
echo "    Repo root:      $REPO_ROOT"
echo "    Ensemble dir:   $ENS_DIR"
echo "    Output dir:     $OUT_DIR"
echo "    N samples:      $N_SAMPLES"
echo "    BVPs:           $WHICH"
echo "    Material args:  $MATERIAL_ARGS"
echo "    Sphere args:    $SPHERE_ARGS"

for i in $(seq -f "%03g" 0 $((N_SAMPLES - 1))); do
    MESH="$ENS_DIR/sample_${i}.npz"
    if [ ! -f "$MESH" ]; then
        echo "  [SKIP] sample_${i} missing"
        continue
    fi
    echo "  [$(date +%H:%M:%S)] --- sample_${i} ---"

    if [ "$WHICH" = "taylor" ] || [ "$WHICH" = "both" ]; then
        TOUT="$OUT_DIR/taylor/sample_${i}"
        if [ -f "$TOUT/qoi.npz" ]; then
            echo "    [taylor] already done, skipping"
        else
            mkdir -p "$TOUT"
            python Mesh_based_representation/mpm_rubber_taylor_bar.py \
                --mesh_path "$MESH" --out_dir "$TOUT" --no_vtk $MATERIAL_ARGS \
                2>&1 | tail -n 30 > "$TOUT/stdout.log" \
                && echo "    [taylor] OK" || { echo "    [taylor] FAIL"; N_FAIL=$((N_FAIL + 1)); }
        fi
    fi

    if [ "$WHICH" = "sphere" ] || [ "$WHICH" = "both" ]; then
        SOUT="$OUT_DIR/sphere/sample_${i}"
        if [ -f "$SOUT/qoi.npz" ]; then
            echo "    [sphere] already done, skipping"
        else
            mkdir -p "$SOUT"
            python Mesh_based_representation/mpm_rubber_sphere_drop.py \
                --mesh_path "$MESH" --out_dir "$SOUT" --no_vtk $MATERIAL_ARGS $SPHERE_ARGS \
                2>&1 | tail -n 30 > "$SOUT/stdout.log" \
                && echo "    [sphere] OK" || { echo "    [sphere] FAIL"; N_FAIL=$((N_FAIL + 1)); }
        fi
    fi
done

echo "==> BVP ensemble run complete at $(date) ($N_FAIL failed)"
[ "$N_FAIL" -eq 0 ] || exit 1
