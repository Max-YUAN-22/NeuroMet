# Validate the author's network/enrichment APIs without reading any assay file.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 1L)
suppressPackageStartupMessages(library(corto))

set.seed(3019L)
gene <- paste0("gene", seq_len(48L))
simulated_axis <- function(n) {
    latent <- matrix(rnorm(2L * n), 2L, n)
    groups <- rep(seq_len(2L), each = 24L)
    x <- latent[groups, , drop = FALSE] + matrix(rnorm(48L * n, sd = 0.1), 48L, n)
    rownames(x) <- gene
    list(x = x, meta = rbind(compound1 = latent[1L, ], compound2 = latent[2L, ]))
}
reference <- simulated_axis(60L)
query_rna <- simulated_axis(20L)$x
fit <- corto(rbind(reference$meta, reference$x), centroids = rownames(reference$meta),
             nbootstraps = 8L, nthreads = 1L)
result <- mra(query_rna, regulon = fit, minsize = 10L, nthreads = 1L)$nes
stopifnot(identical(dim(result), c(2L, 20L)), all(is.finite(result)))
receipt <- sprintf(paste0('{"source":"corto R %s", "scope":"synthetic software compatibility",',
    '"reference_profiles":60, "query_rna_profiles":20, "predicted_metabolites":2,',
    '"protected_labels_read":0, "scored_outcomes":0}'), packageVersion("corto"))
writeLines(receipt, args[[1L]])
