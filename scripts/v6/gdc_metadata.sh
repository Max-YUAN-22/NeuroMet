#!/usr/bin/env bash
set -euo pipefail
mkdir -p data/v6/gdc
curl -fLsS --retry 3 --get https://api.gdc.cancer.gov/cases \
  --data-urlencode 'filters={"op":"in","content":{"field":"project.project_id","value":["CPTAC-3","CPTAC-2"]}}' \
  --data-urlencode 'fields=case_id,submitter_id,project.project_id,primary_site,samples.sample_id,samples.submitter_id,samples.sample_type' \
  --data-urlencode 'size=10000' --output data/v6/gdc/cptac_cases.json
curl -fLsS --retry 3 https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/gbm_cptac_2021/data_clinical_sample.txt \
  --output data/v6/gdc/gbm_cptac_clinical.tsv
