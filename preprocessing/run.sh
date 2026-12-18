#!/bin/bash
#SBATCH -J nest-preprocess -c 16 --mem 64G -t 1-00:00:00 -o nest-preprocess-%A_%a.out
# Preprocess one subject: fMRIPrep, then our BOLD/EEG filtering, then MAISI encoding.
#
#   bash preprocessing/run.sh sub-NDARAA306NT2                         one subject
#   sbatch --array=1-998 preprocessing/run.sh                          line N of subjects.txt
#
# Needs HBN (download.sh output), OUT (the data folder), FMRIPREP_SIF, FS_LICENSE and NEST_MAISI_CKPT.
set -euo pipefail
: "${HBN:?}" "${OUT:?}" "${FMRIPREP_SIF:?}" "${FS_LICENSE:?}" "${NEST_MAISI_CKPT:?}"
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
SUB=${1:-$(sed -n "${SLURM_ARRAY_TASK_ID}p" preprocessing/subjects.txt)}
HBN=$(realpath "$HBN"); OUT=$(realpath -m "$OUT")
mkdir -p "$OUT/fmriprep/$SUB" "$OUT/work"

echo '{"bold": {"task": ["movieDM", "movieTP"]}}' > "$OUT/work/$SUB.filter.json"
apptainer run --cleanenv -B "$HBN" -B "$OUT" -B "$FS_LICENSE:/license.txt" \
    --env TEMPLATEFLOW_HOME="$HBN/templateflow" "$FMRIPREP_SIF" \
    "$HBN/HBN_BIDS" "$OUT/fmriprep/$SUB" participant --participant-label "${SUB#sub-}" \
    --bids-filter-file "$OUT/work/$SUB.filter.json" --output-spaces T1w --fs-no-reconall \
    --fs-license-file /license.txt --ignore t2w flair --bold2anat-dof 6 --random-seed 20260911 \
    --nprocs 16 --omp-nthreads 8 --mem 58000 --notrack -w "$OUT/work/$SUB"
rm -rf "$OUT/work/$SUB" "$OUT/work/$SUB.filter.json"

python preprocessing/prepare.py --subject "$SUB" --hbn "$HBN" --out "$OUT"
python preprocessing/encode.py --subject "$SUB" --out "$OUT"
