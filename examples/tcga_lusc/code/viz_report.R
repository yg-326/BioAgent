suppressPackageStartupMessages({library(pheatmap); library(ggplot2)})

cat("==== Step: viz_report (part 1: inspect inputs, heatmap, volcano) ====\n")
cat("-- R:", R.version.string, "\n")
cat("-- names(inputs):", paste(names(inputs), collapse=", "), "\n")
for (s in names(inputs)) cat("   *", s, ":", paste(names(inputs[[s]]), collapse=", "), "\n")

ss   <- read.csv(inputs$data_qc_plan[["analysis_sample_sheet.csv"]], stringsAsFactors=FALSE)
vst  <- read.csv(inputs$differential_expression[["vst_expression_matrix.csv"]], stringsAsFactors=FALSE, check.names=FALSE)
shr  <- read.csv(inputs$differential_expression[["deseq2_lfcshrunk_results.csv"]], stringsAsFactors=FALSE, check.names=FALSE)
sig  <- read.csv(inputs$differential_expression[["DE_significant_padj0.05_lfc1.csv"]], stringsAsFactors=FALSE, check.names=FALSE)

cat("\n-- sample sheet dim:", paste(dim(ss), collapse=" x "), "| cols:", paste(colnames(ss), collapse=","), "\n")
cat("-- vst dim:", paste(dim(vst), collapse=" x "), "| first cols:", paste(head(colnames(vst),3), collapse=","), "\n")
cat("-- shrunk dim:", paste(dim(shr), collapse=" x "), "| cols:", paste(colnames(shr), collapse=","), "\n")
cat("-- significant dim:", paste(dim(sig), collapse=" x "), "\n")
cat("-- group table (sample sheet):\n"); print(table(ss$group))

## ---- align samples
vst_genes <- vst[[1]]
mat <- as.matrix(vst[, -1, drop=FALSE])
rownames(mat) <- vst_genes
cat("-- vst matrix:", paste(dim(mat), collapse=" x "), "| any NA:", anyNA(mat), "\n")
samples <- intersect(colnames(mat), ss$sample_id)
cat("-- matched samples:", length(samples), "of", ncol(mat), "\n")
mat <- mat[, samples, drop=FALSE]
ann <- data.frame(group=ss$group[match(samples, ss$sample_id)], row.names=samples)

## ---- top genes by |shrunken log2FC| among significant
id_col <- colnames(shr)[1]
lfc_col <- grep("^log2FoldChange", colnames(shr), value=TRUE)[1]
padj_col <- grep("^padj", colnames(shr), value=TRUE)[1]
cat("-- id col:", id_col, "| lfc col:", lfc_col, "| padj col:", padj_col, "\n")

sig_ids <- shr[[id_col]][ !is.na(shr[[padj_col]]) & shr[[padj_col]] < 0.05 & abs(shr[[lfc_col]]) >= 1 ]
sig_ids <- sig_ids[ !is.na(sig_ids) & sig_ids %in% rownames(mat) ]
ord <- order(abs(shr[[lfc_col]][match(sig_ids, shr[[id_col]])]), decreasing=TRUE)
top_n <- min(parameters$heatmap_top_n, length(sig_ids))
top_ids <- sig_ids[ord][1:top_n]
cat("-- heatmap: significant genes in vst:", length(sig_ids), "| top_n used:", top_n, "\n")
cat("-- top 5 ids:", paste(head(top_ids,5), collapse=", "), "\n")

hm <- mat[top_ids, , drop=FALSE]
z  <- t(scale(t(hm)))
z[is.na(z)] <- 0
z  <- zpmax <- pmax(pmin(z, 2.5), -2.5)   # cap z-score for display
colnames(z) <- samples

pdf("topDE_heatmap.pdf", width=8.5, height=11)
pheatmap(z, cluster_rows=TRUE, cluster_cols=TRUE, annotation_col=ann,
         show_rownames=TRUE, show_colnames=TRUE, fontsize_row=6.5, fontsize_col=8,
         color=colorRampPalette(c("#2166AC","white","#B2182B"))(100),
         breaks=seq(-2.5,2.5,length.out=101),
         main=paste0("Top ", top_n, " DE genes (|log2FC|>=1, padj<0.05), VST z-score"),
         border_color=NA)
dev.off()
cat("-- wrote topDE_heatmap.pdf | size:", file.size("topDE_heatmap.pdf"), "bytes\n")

## ---- volcano
vp <- data.frame(gene=shr[[id_col]], lfc=shr[[lfc_col]], padj=shr[[padj_col]], stringsAsFactors=FALSE)
vp <- vp[!is.na(vp$padj) & !is.na(vp$lfc), ]
vp$neglog10p <- -log10(vp$padj)
vp$status <- "Not significant"
vp$status[ vp$padj < 0.05 & vp$lfc >=  1 ] <- "Up in Tumor"
vp$status[ vp$padj < 0.05 & vp$lfc <= -1 ] <- "Down in Tumor"
vp$status <- factor(vp$status, levels=c("Up in Tumor","Down in Tumor","Not significant"))
cat("\n-- volcano classes:\n"); print(table(vp$status))

lab_n <- min(parameters$volcano_label_top_n, sum(vp$status!="Not significant"))
sigv <- vp[vp$status!="Not significant", ]
sigv <- sigv[order(sigv$padj, -abs(sigv$lfc)), ]
labs <- head(sigv, lab_n)
cat("-- volcano labelled genes:", lab_n, "\n")

ymax <- max(vp$neglog10p)
p <- ggplot(vp, aes(x=lfc, y=neglog10p, colour=status)) +
  geom_point(size=0.7, alpha=0.55) +
  scale_colour_manual(values=c("Up in Tumor"="#B2182B","Down in Tumor"="#2166AC","Not significant"="#BDBDBD")) +
  geom_vline(xintercept=c(-1,1), linetype="dashed", colour="grey35", linewidth=0.4) +
  geom_hline(yintercept=-log10(0.05), linetype="dashed", colour="grey35", linewidth=0.4) +
  geom_text(data=labs, aes(label=gene), size=2.1, vjust=-0.6, colour="black", check_overlap=TRUE, show.legend=FALSE) +
  labs(title="Tumor vs Normal (DESeq2, apeglm-shrunken LFC)",
       subtitle="thresholds: padj < 0.05 and |log2FC| >= 1",
       x="shrunken log2 fold change (Tumor / Normal)", y="-log10 adjusted p-value", colour=NULL) +
  theme_bw(base_size=10) + theme(legend.position="top")
ggsave("volcano_plot.pdf", p, width=8, height=6)
cat("-- wrote volcano_plot.pdf | size:", file.size("volcano_plot.pdf"), "bytes\n")

saveRDS(list(top_ids=top_ids, samples=samples), "viz_state.rds")
cat("==== part 1 DONE ====\n")