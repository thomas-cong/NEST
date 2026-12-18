#!/bin/bash
# Download the raw HBN inputs into $1 (default ./hbn): the MRI (T1w, movie BOLD, fieldmaps) via
# DataLad, the HBN-EEG movie recordings from the public fcp-indi S3 bucket, the TemplateFlow
# templates and DiFuMo-64. Needs datalad, the AWS CLI, templateflow and nilearn.
set -euo pipefail
mkdir -p "${1:-hbn}" && cd "${1:-hbn}"

[ -d HBN_BIDS ] || datalad clone https://github.com/ReproBrainChart/HBN_BIDS.git HBN_BIDS -b complete-pass-0.1
(cd HBN_BIDS && datalad get -J 8 sub-*/ses-*/anat/*_T1w.* sub-*/ses-*/func/*task-movie[DT][MP]_* sub-*/ses-*/fmap/*)

for release in R1 R2 R3 R4 R5 R6 R7 R8 R9 R10 R11; do
    aws s3 cp "s3://fcp-indi/data/Projects/HBN/BIDS_EEG/cmi_bids_$release" "cmi_bids_$release" --recursive \
        --no-sign-request --exclude "*" --include "*task-DespicableMe_*" --include "*task-ThePresent_*"
done

TEMPLATEFLOW_HOME=$PWD/templateflow python -c "
from templateflow import api
api.get('MNI152NLin2009cAsym', raise_empty=True)
api.get('MNI152NLin6Asym', resolution=2, raise_empty=True)
import shutil
from nilearn.datasets import fetch_atlas_difumo
shutil.copy(fetch_atlas_difumo(dimension=64, resolution_mm=2).maps, 'difumo64_2mm_maps.nii.gz')"
