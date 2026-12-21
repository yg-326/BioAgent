suppressPackageStartupMessages({
  library(DESeq2)
  library(SummarizedExperiment)
  library(apeglm)
  library(ggplot2)
  library(AnnotationDbi)
  library(org.Hs.eg.db)
  library(jsonlite)
})

cat("==== Step: differential_expression (complete artifact production) ====\n")
cat("-- R:", R.version.string, "\n")
cat("-- names(inputs):", paste(names(inputs), collapse = ", "), "\n")

outdir <- "/workspace"
dir.create(outdir, recursive = TRUE, showWarnings = FALSE)
cat("-- output directory:", outdir, "\n")

resolve1 <- function(x) {
  if (is.null(x)) return(NULL)
  if (is.list(x)) x <- unlist(x, use.names = FALSE)
  x <- as.character(x)
  x <- x[!is.na(x) & nzchar(x)]
  if (!length(x)) return(NULL)
  hit <- x[file.exists(x)]
  if (length(hit)) return(hit[1])
  x[1]
}

cnt_path  <- resolve1(inputs$LUSC_counts)
meta_path <- resolve1(inputs$LUSC_metadata)
ss_path   <- resolve1(inputs$data_qc_plan[["analysis_sample_sheet.csv"]])
gm_path   <- resolve1(inputs$data_qc_plan[["gene_id_map.csv"]])

cat("-- LUSC_counts:", cnt_path, "\n")
cat("-- LUSC_metadata:", meta_path, "\n")
cat("-- analysis_sample_sheet:", ss_path, "\n")
cat("-- gene_id_map:", gm_path, "\n")

for (nm in c("LUSC_counts", "LUSC_metadata", "analysis_sample_sheet.csv", "gene_id_map.csv")) {
  p <- switch(nm,
              "LUSC_counts" = cnt_path,
              "LUSC_metadata" = meta_path,
              "analysis_sample_sheet.csv" = ss_path,
              "gene_id_map.csv" = gm_path)
  if (is.null(p) || !file.exists(p)) stop(sprintf("MISSING INPUT HANDLE: %s", nm))
}

## approved parameters
p_design   <- "~group"
p_ref      <- "Normal"
p_contrast <- c("group", "Tumor", "Normal")
p_mincount <- 10L
p_alpha    <- 0.05
p_shrink   <- "apeglm"
p_sigpadj  <- 0.05
p_siglfc   <- 1.0

## ---------- read inputs ----------
ss <- read.csv(ss_path, stringsAsFactors = FALSE, check.names = FALSE)
ss <- ss[ss$included %in% c(TRUE, "True", "TRUE", "true", 1), , drop = FALSE]
ss$group <- factor(ss$group, levels = c(p_ref, "Tumor"))
ss <- ss[!is.na(ss$group), , drop = FALSE]
sel <- as.character(ss$sample_id)
cat("-- selected samples:", length(sel), "\n"); print(table(ss$group))

gm <- read.csv(gm_path, stringsAsFactors = FALSE, check.names = FALSE)
meta <- read.csv(meta_path, stringsAsFactors = FALSE, check.names = FALSE)
cnt <- read.csv(cnt_path, stringsAsFactors = FALSE, check.names = FALSE)

stopifnot(colnames(cnt)[1] == "gene_id")
missing <- setdiff(sel, colnames(cnt))
if (length(missing)) stop("selected samples absent from count matrix: ", paste(missing, collapse = ", "))

cnt_mat <- as.matrix(cnt[, sel, drop = FALSE])
rownames(cnt_mat) <- cnt$gene_id
if (anyNA(cnt_mat)) stop("NA values in selected count submatrix")
if (any(cnt_mat < 0)) stop("negative counts present")
if (any(cnt_mat != round(cnt_mat))) stop("non-integer counts present")
storage.mode(cnt_mat) <- "integer"
stopifnot(identical(colnames(cnt_mat), sel))
cat("-- counts submatrix:", nrow(cnt_mat), "genes x", ncol(cnt_mat), "samples\n")

## ---------- collapse to gene level ----------
if (all(c("gene_id", "ensembl_id") %in% colnames(gm))) {
  idx <- match(rownames(cnt_mat), gm$gene_id)
  ens <- gm$ensembl_id[idx]
  n_unmapped <- sum(is.na(ens))
  ens[is.na(ens)] <- sub("\\..*$", "", rownames(cnt_mat)[is.na(ens)])
  cat("-- gene_id_map rows used:", sum(!is.na(idx)),
      "| gene_ids without map entry:", n_unmapped, "\n")
} else {
  ens <- sub("\\..*$", "", rownames(cnt_mat))
}
n_before <- nrow(cnt_mat)
n_unique <- length(unique(ens))
cnt_mat <- rowsum(cnt_mat, group = ens, reorder = FALSE)
cat("-- genes before collapse:", n_before,
    "| unique stripped Ensembl IDs:", n_unique,
    "| collapsed matrix:", nrow(cnt_mat), "x", ncol(cnt_mat), "\n")

## save all collapsed Ensembl IDs for full mapping table
ens_all <- rownames(cnt_mat)

## ---------- colData and metadata consistency ----------
coldata <- data.frame(
  group = factor(as.character(ss$group), levels = c(p_ref, "Tumor")),
  row.names = sel
)
meta_grp <- meta$group[match(sel, meta$sample_id)]
meta_st  <- meta$sample_type[match(sel, meta$sample_id)]
map_st <- c("Primary Tumor" = "Tumor", "Solid Tissue Normal" = "Normal")
st_as_grp <- unname(map_st[meta_st])
cat("-- metadata group == sample sheet group:", all(meta_grp == as.character(coldata$group)), "\n")
cat("-- metadata sample_type-derived group == sample sheet group:",
    all(st_as_grp == as.character(coldata$group)), "\n")
if (!all(meta_grp == as.character(coldata$group)))
  stop("group mismatch between LUSC_metadata and analysis_sample_sheet; aborting")

## ---------- prefilter ----------
min_group_size <- min(table(coldata$group))
keep <- rowSums(cnt_mat >= p_mincount) >= min_group_size
cat("-- prefilter: count >=", p_mincount, "in >=", min_group_size, "samples ->",
    sum(keep), "of", length(keep), "genes kept\n")
cnt_mat <- cnt_mat[keep, , drop = FALSE]

## ---------- DESeq2 ----------
dds <- DESeqDataSetFromMatrix(countData = cnt_mat, colData = coldata,
                              design = as.formula(p_design))
dds <- DESeq(dds, quiet = TRUE)
cat("-- resultsNames:", paste(resultsNames(dds), collapse = ", "), "\n")

res <- results(dds, contrast = p_contrast, alpha = p_alpha, independentFiltering = TRUE)
shr <- tryCatch(
  lfcShrink(dds, coef = "group_Tumor_vs_Normal", type = p_shrink, quiet = TRUE),
  error = function(e) {
    cat("-- lfcShrink(coef) failed, retry with contrast:", conditionMessage(e), "\n")
    lfcShrink(dds, contrast = p_contrast, type = p_shrink, quiet = TRUE)
  })

full_df <- data.frame(gene_id = rownames(cnt_mat), as.data.frame(res), check.names = FALSE)
shr_df  <- data.frame(gene_id = rownames(cnt_mat), as.data.frame(shr), check.names = FALSE)

write.csv(full_df, file.path(outdir, "deseq2_all_genes_results.csv"), row.names = FALSE)
write.csv(shr_df,  file.path(outdir, "deseq2_lfcshrunk_results.csv"), row.names = FALSE)
cat("-- wrote full and shrunken result tables\n")

sig <- full_df[!is.na(full_df$padj) & full_df$padj < p_sigpadj &
               abs(full_df$log2FoldChange) >= p_siglfc, , drop = FALSE]
sig$lfc_shrunk <- shr_df$log2FoldChange[match(sig$gene_id, shr_df$gene_id)]
sig <- sig[order(sig$padj), , drop = FALSE]
write.csv(sig, file.path(outdir, "DE_significant_padj0.05_lfc1.csv"), row.names = FALSE)
cat("-- significant genes (padj <", p_sigpadj, "& |log2FC| >=", p_siglfc, "):", nrow(sig), "\n")

## ---------- VST and PCA ----------
vsd <- vst(dds, blind = FALSE)
vst_mat <- assay(vsd)
write.csv(data.frame(gene_id = rownames(vst_mat), vst_mat, check.names = FALSE),
          file.path(outdir, "vst_expression_matrix.csv"), row.names = FALSE)
cat("-- wrote vst matrix:", nrow(vst_mat), "x", ncol(vst_mat), "\n")

pdf(file.path(outdir, "PCA_group_vst.pdf"), width = 7, height = 5)
pca_data <- plotPCA(vsd, intgroup = "group", returnData = TRUE)
percentVar <- round(100 * attr(pca_data, "percentVar"))
print(ggplot(pca_data, aes(PC1, PC2, color = group)) +
        geom_point(size = 3) +
        xlab(paste0("PC1: ", percentVar[1], "% variance")) +
        ylab(paste0("PC2: ", percentVar[2], "% variance")) +
        ggtitle("PCA of VST expression (blind=FALSE)") +
        theme_bw())
dev.off()
cat("-- wrote PCA plot\n")

## ---------- diagnostic plots ----------
pdf(file.path(outdir, "MA_plot_shrunken.pdf"), width = 10, height = 4.5)
par(mfrow = c(1, 2))
plotMA(res, ylim = c(-2, 2), main = "MA: unshrunken LFC")
plotMA(shr, ylim = c(-2, 2), main = "MA: shrunken LFC (apeglm)")
dev.off()
cat("-- wrote MA plot\n")

pdf(file.path(outdir, "dispersion_estimates.pdf"), width = 7, height = 5)
plotDispEsts(dds, main = "Dispersion estimates")
dev.off()
cat("-- wrote dispersion plot\n")

pdf(file.path(outdir, "pvalue_histogram.pdf"), width = 7, height = 5)
hist(res$pvalue[!is.na(res$pvalue)], breaks = 50, col = "grey70",
     main = "P-value distribution (Tumor vs Normal)", xlab = "p-value")
dev.off()
cat("-- wrote p-value histogram\n")

## ---------- gene ID mapping ----------
cat("-- mapping", length(ens_all), "Ensembl IDs to ENTREZID and SYMBOL\n")
ens2ent <- mapIds(org.Hs.eg.db, keys = ens_all, column = "ENTREZID",
                  keytype = "ENSEMBL", multiVals = "first")
ens2sym <- mapIds(org.Hs.eg.db, keys = ens_all, column = "SYMBOL",
                  keytype = "ENSEMBL", multiVals = "first")
map_df <- data.frame(gene_id = ens_all,
                     ENTREZID = unname(ens2ent),
                     SYMBOL = unname(ens2sym),
                     check.names = FALSE)
write.csv(map_df, file.path(outdir, "ensembl_to_entrez_symbol.csv"), row.names = FALSE)
n_entrez <- sum(!is.na(map_df$ENTREZID))
n_symbol <- sum(!is.na(map_df$SYMBOL))
cat("-- mapped ENTREZID:", n_entrez, "/", nrow(map_df),
    "| SYMBOL:", n_symbol, "/", nrow(map_df), "\n")

## ---------- Entrez up/down lists and universe ----------
sig_ent <- map_df$ENTREZID[match(sig$gene_id, map_df$gene_id)]
sig_ent <- unique(sig_ent[!is.na(sig_ent)])
up_genes <- sig$gene_id[sig$log2FoldChange > 0]
dn_genes <- sig$gene_id[sig$log2FoldChange < 0]
up_ent <- unique(map_df$ENTREZID[match(up_genes, map_df$gene_id)])
dn_ent <- unique(map_df$ENTREZID[match(dn_genes, map_df$gene_id)])
up_ent <- up_ent[!is.na(up_ent)]
dn_ent <- dn_ent[!is.na(dn_ent)]

universe_ent <- unique(map_df$ENTREZID[match(rownames(cnt_mat), map_df$gene_id)])
universe_ent <- universe_ent[!is.na(universe_ent)]

entrez_list <- list(
  contrast = "Tumor_vs_Normal",
  direction = "positive log2FoldChange = higher in Tumor",
  thresholds = list(padj = p_sigpadj, abs_log2FC = p_siglfc),
  sig_lfc_source = "unshrunken Wald log2FoldChange for threshold; shrunken LFC also reported",
  n_significant = nrow(sig),
  n_up = length(up_ent),
  n_down = length(dn_ent),
  n_significant_with_entrez = length(sig_ent),
  n_universe_prefilter_genes = length(rownames(cnt_mat)),
  n_universe_entrez = length(universe_ent),
  up_entrez = as.list(up_ent),
  down_entrez = as.list(dn_ent),
  universe_entrez = as.list(universe_ent)
)
write(toJSON(entrez_list, auto_unbox = TRUE, pretty = TRUE),
      file.path(outdir, "DE_entrez_up_down_and_universe.json"))
cat("-- wrote Entrez lists: up =", length(up_ent), "| down =", length(dn_ent),
    "| universe =", length(universe_ent), "\n")

## ---------- summary JSON ----------
summary_counts <- list(
  design = p_design,
  reference_level = p_ref,
  contrast = p_contrast,
  alpha = p_alpha,
  lfc_shrink = p_shrink,
  independent_filtering = TRUE,
  sig_thresholds = list(padj = p_sigpadj, abs_log2FC = p_siglfc),
  n_samples = length(sel),
  n_tumor = sum(coldata$group == "Tumor"),
  n_normal = sum(coldata$group == "Normal"),
  min_group_size = min_group_size,
  prefilter = list(min_count = p_mincount, rule = "at least min_group_size samples with count >= min_count"),
  n_genes_input = n_before,
  n_genes_after_collapse = length(ens_all),
  n_genes_after_prefilter = nrow(cnt_mat),
  n_tested_pvalue_nonNA = sum(!is.na(full_df$pvalue)),
  n_tested_padj_nonNA = sum(!is.na(full_df$padj)),
  n_significant_total = nrow(sig),
  n_significant_up = length(up_ent),
  n_significant_down = length(dn_ent),
  n_significant_with_entrez = length(sig_ent),
  n_entrez_mapped = n_entrez,
  n_symbol_mapped = n_symbol,
  n_entrez_unmapped = nrow(map_df) - n_entrez,
  n_symbol_unmapped = nrow(map_df) - n_symbol,
  sample_ids = as.list(sel)
)
write(toJSON(summary_counts, auto_unbox = TRUE, pretty = TRUE),
      file.path(outdir, "DE_summary_counts.json"))
cat("-- wrote DE_summary_counts.json\n")

cat("==== DONE ====\n")
cat("Output files:\n")
print(basename(list.files(outdir, pattern = "\\.(csv|json|pdf)$", full.names = FALSE)))