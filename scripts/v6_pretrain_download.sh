#!/usr/bin/env bash
set -euo pipefail
out=${1:-data/v6/gtex}
mkdir -p "$out"
curl --fail --location --retry 3 --continue-at - \
  --output "$out/gene_tpm.gct.gz" \
  https://storage.googleapis.com/adult-gtex/bulk-gex/v8/rna-seq/GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_tpm.gct.gz
curl --fail --location --retry 3 \
  --output "$out/sample_attributes.tsv.part" \
  https://storage.googleapis.com/adult-gtex/annotations/v8/metadata-files/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt
mv "$out/sample_attributes.tsv.part" "$out/sample_attributes.tsv"
