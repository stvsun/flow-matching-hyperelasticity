#!/bin/bash
# R-11 (Fig. 9): refined Taylor bar on one mesh with VTK output (21 frames,
# 00000..00020, over the window), then the PyVista montage with
# render_pyvista_3d.py.
#
#   bash Mesh_based_representation/run_taylor_fig9.sh <MESH.npz> <VTK_DIR> \
#        [NUM_STEPS=5000] [DT=2e-8] [DEVICE=cpu] [PNG=<VTK_DIR>/taylor_pyvista_3d.png]
#
# The simulation uses the settings of the published refined bar (h 0.5 mm) and
# needs no GPU (DEVICE cpu: NumPy solver, about 1.1 s per step; torch-cpu: the
# vectorised solver). The render needs pyvista, which the Euler venv does not
# have: when pyvista cannot be imported the command to run elsewhere is printed
# (copy <VTK_DIR> there first). The manuscript's Fig. 9 file is
# manuscript/figures/taylor_000_pyvista_3d.png.
# Environment: PY (python for the simulation), PY_RENDER (python with pyvista,
# default PY), EXTRA (extra driver flags).
set -u
MESH=${1:?mesh}; VTK=${2:?vtk dir}; NSTEPS=${3:-5000}; DT=${4:-2e-8}; DEVICE=${5:-cpu}
PNG=${6:-$VTK/taylor_pyvista_3d.png}
PY=${PY:-python}; PY_RENDER=${PY_RENDER:-$PY}; EXTRA=${EXTRA:-}
SRC=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$VTK"
CVD=""; [ "$DEVICE" = "cuda" ] && CVD="${CUDA_VISIBLE_DEVICES:-0}"
echo "$(date -u +%FT%TZ) fig9: mesh $MESH, $NSTEPS x $DT s, device $DEVICE, src $SRC" | tee "$VTK/fig9_run.txt"
( cd "$SRC" && CUDA_VISIBLE_DEVICES="$CVD" OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} nice -n 10 \
    $PY Mesh_based_representation/mpm_rubber_taylor_bar.py --mesh_path "$MESH" --out_dir "$VTK" \
    --dt "$DT" --num_steps "$NSTEPS" --grid_spacing 0.0005 --frame_index_naming --max_vtk_frame 20 \
    --log_F --device "$DEVICE" $EXTRA > "$VTK/stdout.log" 2>&1 )
rc_sim=$?
echo "$(date -u +%FT%TZ) simulation rc=$rc_sim ($(ls "$VTK"/*.vtk 2>/dev/null | wc -l) VTK frames)" | tee -a "$VTK/fig9_run.txt"
[ "$rc_sim" = 0 ] || { echo "simulation failed; see $VTK/stdout.log" >&2; exit 1; }
RENDER="$PY_RENDER $SRC/Mesh_based_representation/render_pyvista_3d.py --vtk_dir $VTK --out_png $PNG \
--color_by pressure --n_cols 7 --wall_y 0.0 --camera_preset taylor_side"
if $PY_RENDER -c "import pyvista" > /dev/null 2>&1; then
  $RENDER | tee -a "$VTK/fig9_run.txt"
else
  echo "pyvista is not importable by $PY_RENDER; render elsewhere with:" | tee -a "$VTK/fig9_run.txt"
  echo "  $RENDER" | tee -a "$VTK/fig9_run.txt"
fi
