#!/bin/bash
# Final pass over the pilot once the stage jobs have written their results:
# stage-3 figures + separability, GIS layers, and the assembled PILOT_REPORT.md.
set -euo pipefail
S=/scratch/xe2/cb8590/tree-species-full-nora
cd /home/147/cb8590/Projects/tree-species-full-nora-opus
CF=$S/jobids/cmd_finalise.sh
cat > $CF <<'EOC'
python -u -m treespec.stage3_fig --out output/pilot/stage3
python -u -m treespec.pilot_gis --out output/pilot
python -u -m treespec.pilot_report --out output/pilot
EOC
qsub -N pil_final -l ncpus=4 -l mem=48GB -l walltime=02:00:00 \
     -v CMDFILE=$CF,TREESPEC_TS=ts2,PYEXTRA=$S/pylibs -o $S/logs/pilot_final.o jobs/run_py.pbs
