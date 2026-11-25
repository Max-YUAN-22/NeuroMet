#!/usr/bin/env Rscript
# Export the authors' released CountDataSet without installing retired DESeq.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: Rscript scripts/export_imvigor210.R cds.RData data/raw")
source <- normalizePath(args[[1]])
out <- args[[2]]
dir.create(out, recursive = TRUE, showWarnings = FALSE)
release <- new.env(parent = emptyenv())
if (!identical(load(source, envir = release), "cds")) stop("Unexpected object in release")
counts <- attr(release$cds, "assayData")$counts
patients <- attr(attr(release$cds, "phenoData"), "data")
genes <- attr(attr(release$cds, "featureData"), "data")
stopifnot(identical(colnames(counts), rownames(patients)), identical(rownames(counts), rownames(genes)),
          is.numeric(counts), all(is.finite(counts)), all(counts >= 0), all(counts == trunc(counts)))
sample <- rownames(patients)
patient <- as.character(patients$ANONPT_ID)
bor <- as.character(patients[["Best Confirmed Overall Response"]])
stopifnot(!anyDuplicated(sample), !anyNA(patient), all(nzchar(patient)),
          all(bor %in% c("CR", "PR", "SD", "PD", "NE")),
          identical(as.character(patients$binaryResponse),
                    ifelse(bor %in% c("CR", "PR"), "CR/PR", ifelse(bor == "NE", NA_character_, "SD/PD"))))
ok <- is.finite(genes$length) & genes$length > 0
rate <- counts[ok, , drop = FALSE] / genes$length[ok]
denom <- colSums(rate)
stopifnot(all(is.finite(denom)), all(denom > 0))
tpm <- sweep(rate, 2L, denom / 1e6, "/")
# Keep only unambiguous source symbols after computing TPM on all positive-length rows.
symbols <- as.character(genes$symbol[ok])
valid_symbol <- !is.na(symbols) & nzchar(symbols) & symbols != "---"
use <- valid_symbol & !duplicated(symbols) & !duplicated(symbols, fromLast = TRUE)
stopifnot(any(use))
rownames(tpm) <- symbols
keep <- bor != "NE"
stopifnot(!anyDuplicated(patient[keep]))
write.table(data.frame(sample = sample[keep], patient = patient[keep], BOR = bor[keep]),
            file.path(out, "imvigor210_clinical.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
conn <- gzfile(file.path(out, "imvigor210_tpm.tsv.gz"), "wt")
write.table(tpm[use, keep, drop = FALSE], conn, sep = "\t", quote = FALSE, col.names = NA)
close(conn)
qc <- data.frame(assayed = length(bor), nonevaluable = sum(!keep), count_rows = nrow(counts), repeat_patient_specimens = sum(duplicated(patient)),
                 no_positive_length = sum(!ok), ambiguous_or_missing_symbols = sum(!use))
write.table(qc, file.path(out, "imvigor210_export_qc.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
