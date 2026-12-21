# Reviewed local pilot, not a general evaluator of model-generated R code.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Expected stage and operator-generated request JSON")
stage <- args[[1]]
if (!stage %in% c("qc", "cluster", "markers")) stop("Unknown pilot stage")
suppressPackageStartupMessages(library(jsonlite))
cfg <- fromJSON(args[[2]], simplifyVector = TRUE)
p <- cfg$parameters
suppressPackageStartupMessages(library(Seurat))
suppressPackageStartupMessages(library(dplyr))
suppressPackageStartupMessages(library(patchwork))
future::plan(future::sequential)
set.seed(p$seed)
writeLines(capture.output(sessionInfo()), "session-info.txt")
write_json(list(stage = stage, parameters = p, dataset = cfg$dataset),
           "parameters.json", auto_unbox = TRUE, pretty = TRUE)
plot_save <- function(name, plot, width = 10, height = 6) {
  if (is.null(plot) || !inherits(plot, c("ggplot", "patchwork"))) {
    stop(paste("Expected a ggplot/patchwork object for", name))
  }
  ggplot2::ggsave(name, plot = plot, width = width, height = height, dpi = 140,
                 limitsize = TRUE, bg = "white")
}
write_metrics <- function(value) {
  write_json(value, "metrics.json", auto_unbox = TRUE, pretty = TRUE)
  cat(toJSON(value, auto_unbox = TRUE), "\n")
}

if (stage == "qc") {
  counts <- Read10X(cfg$dataset_dir)
  if (is.list(counts)) stop("Expected one RNA count matrix")
  meta <- read.csv(file.path(cfg$dataset_dir, "metadata.csv"), row.names = 1,
                   check.names = FALSE, stringsAsFactors = FALSE)
  if (!setequal(colnames(counts), rownames(meta))) stop("Cell metadata mismatch")
  meta <- meta[colnames(counts), , drop = FALSE]
  obj <- CreateSeuratObject(counts = counts, project = "GSE200997-pilot",
                            meta.data = meta, min.cells = p$min_cells,
                            min.features = p$min_features)
  rm(counts)
  invisible(gc())
  mitochondrial <- grep("^MT-", rownames(obj), value = TRUE)
  if (length(mitochondrial) == 0L) stop("No MT- gene symbols; verify feature identifiers")
  obj[["percent.mt"]] <- PercentageFeatureSet(obj, features = mitochondrial)
  before <- ncol(obj)
  write.csv(obj[[]], "qc-before.csv", row.names = TRUE)
  plot_save("qc-before.png", VlnPlot(obj, features = c("nFeature_RNA", "nCount_RNA", "percent.mt"),
                                      ncol = 3, pt.size = 0))
  plot_save("qc-scatter.png", FeatureScatter(obj, feature1 = "nCount_RNA", feature2 = "percent.mt") +
              FeatureScatter(obj, feature1 = "nCount_RNA", feature2 = "nFeature_RNA"))
  keep <- colnames(obj)[obj$nFeature_RNA >= p$min_features &
                         obj$nFeature_RNA <= p$max_features &
                         obj$percent.mt <= p$max_mito_percent]
  if (length(keep) < 100L) stop("QC retained fewer than 100 cells; inspect thresholds")
  obj <- subset(obj, cells = keep)
  write.csv(obj[[]], "qc-after.csv", row.names = TRUE)
  plot_save("qc-after.png", VlnPlot(obj, features = c("nFeature_RNA", "nCount_RNA", "percent.mt"),
                                     ncol = 3, pt.size = 0))
  saveRDS(obj, "qc.rds", compress = "gzip")
  write_metrics(list(stage = stage, input_cells = cfg$dataset$cells,
                     cells_before_qc = before, cells_after_qc = ncol(obj),
                     genes_after_qc = nrow(obj), mitochondrial_genes = length(mitochondrial),
                     samples_after_qc = length(unique(obj$samples)),
                     note = "Processed UMI counts may have been filtered by the original authors"))
}

if (stage == "cluster") {
  obj <- readRDS("input/qc.rds")
  obj <- NormalizeData(obj, normalization.method = "LogNormalize", scale.factor = 10000,
                        verbose = FALSE)
  obj <- FindVariableFeatures(obj, selection.method = "vst", nfeatures = p$nfeatures,
                               verbose = FALSE)
  variable <- VariableFeatures(obj)
  write.csv(data.frame(gene = variable), "variable-genes.csv", row.names = FALSE)
  plot_save("variable-genes.png", LabelPoints(VariableFeaturePlot(obj),
                                               points = head(variable, 10), repel = TRUE))
  # The local pilot scales variable genes only; no full dense gene-by-cell matrix.
  obj <- ScaleData(obj, features = variable, verbose = FALSE)
  npcs <- min(p$npcs, length(variable) - 1L, ncol(obj) - 1L)
  if (npcs < p$dims) stop("Requested PCs exceed the available dimensions")
  obj <- RunPCA(obj, features = variable, npcs = npcs, seed.use = p$seed, verbose = FALSE)
  plot_save("pca.png", DimPlot(obj, reduction = "pca", group.by = "Condition"))
  plot_save("pca-elbow.png", ElbowPlot(obj, ndims = npcs))
  obj <- FindNeighbors(obj, dims = seq_len(p$dims), verbose = FALSE)
  obj <- FindClusters(obj, resolution = p$resolution, random.seed = p$seed, verbose = FALSE)
  obj <- RunUMAP(obj, dims = seq_len(p$dims), seed.use = p$seed, verbose = FALSE)
  obj <- RunTSNE(obj, dims = seq_len(p$dims), seed.use = p$seed, verbose = FALSE)
  plot_save("umap-clusters.png", DimPlot(obj, reduction = "umap", label = TRUE))
  plot_save("umap-condition.png", DimPlot(obj, reduction = "umap", group.by = "Condition"))
  plot_save("umap-samples.png", DimPlot(obj, reduction = "umap", group.by = "samples"), 12, 8)
  plot_save("tsne-clusters.png", DimPlot(obj, reduction = "tsne", label = TRUE))
  plot_save("pca-heatmap.png", DimHeatmap(obj, dims = seq_len(min(4L, p$dims)),
                                         cells = min(200L, ncol(obj)), balanced = TRUE,
                                         fast = FALSE, combine = TRUE, ncol = 2), 12, 8)
  write.csv(obj[[]], "cell-clusters.csv", row.names = TRUE)
  saveRDS(obj, "cluster.rds", compress = "gzip")
  write_metrics(list(stage = stage, cells = ncol(obj), variable_genes = length(variable),
                     principal_components = npcs, clustering_dimensions = p$dims,
                     resolution = p$resolution, clusters = length(levels(obj)),
                     scaled_features = "variable genes only",
                     note = "Sample/condition separation may reflect batch effects; no cohort integration performed"))
}

if (stage == "markers") {
  obj <- readRDS("input/cluster.rds")
  markers <- FindAllMarkers(obj, only.pos = TRUE, test.use = "wilcox",
                             min.pct = p$min_pct, logfc.threshold = p$logfc_threshold,
                             max.cells.per.ident = p$max_cells_marker,
                             random.seed = p$seed, verbose = FALSE)
  write.csv(markers, "markers.csv", row.names = FALSE)
  if (!nrow(markers) || !all(c("cluster", "gene", "avg_log2FC", "p_val_adj") %in% names(markers))) {
    stop("No usable marker table; inspect clustering and marker thresholds")
  }
  significant <- markers[is.finite(markers$p_val_adj) & markers$p_val_adj < 0.05, , drop = FALSE]
  top <- significant %>% group_by(cluster) %>% slice_max(order_by = avg_log2FC, n = 10, with_ties = FALSE)
  write.csv(top, "top-markers.csv", row.names = FALSE)
  panel <- list(Epithelial_like = c("EPCAM", "KRT8", "KRT18", "KRT19"),
                T_like = c("CD3D", "CD3E", "TRAC"),
                B_like = c("MS4A1", "CD79A", "CD79B"),
                NK_like = c("NKG7", "GNLY", "KLRD1"),
                Myeloid_like = c("LYZ", "LST1", "FCER1G", "TYROBP"),
                Fibroblast_like = c("COL1A1", "COL1A2", "DCN"),
                Endothelial_like = c("PECAM1", "VWF", "KDR"),
                Plasma_like = c("MZB1", "JCHAIN", "SDC1"))
  present <- intersect(unique(unlist(panel)), rownames(obj))
  plot_save("marker-dotplot.png", DotPlot(obj, features = present) + RotatedAxis(), 13, 8)
  plot_save("marker-features.png", FeaturePlot(obj, features = head(present, 12), ncol = 4), 14, 10)
  if (length(present) >= 2L) {
    plot_save("marker-violin.png", VlnPlot(obj, features = head(present, 2), pt.size = 0))
  }
  # Heatmaps use scaled variable genes, preserving the pilot's bounded memory.
  heat_genes <- intersect(unique(top$gene), rownames(GetAssayData(obj, layer = "scale.data")))
  if (length(heat_genes) >= 2L) {
    plot_save("marker-heatmap.png", DoHeatmap(obj, features = head(heat_genes, 80),
                                            size = 3) + NoLegend(), 14, 10)
  }
  # Suggestions are based on marker overlap and remain explicitly provisional.
  suggestions <- lapply(levels(obj), function(cluster) {
    genes <- significant$gene[as.character(significant$cluster) == cluster]
    overlaps <- lapply(panel, function(g) intersect(g, genes))
    scores <- vapply(overlaps, length, integer(1))
    best <- names(scores)[scores == max(scores) & scores >= 2L]
    candidate <- if (length(best) == 1L) best else "Unresolved_or_mixed"
    evidence <- if (length(best) == 1L) paste(overlaps[[best]], collapse = ";") else ""
    data.frame(cluster = cluster, candidate = candidate, marker_evidence = evidence,
               status = "requires_human_review", stringsAsFactors = FALSE)
  })
  suggestions <- bind_rows(suggestions)
  write.csv(suggestions, "annotation-candidates.csv", row.names = FALSE)
  labels <- setNames(paste0(suggestions$cluster, ":", suggestions$candidate), suggestions$cluster)
  obj$provisional_annotation <- unname(labels[as.character(Idents(obj))])
  plot_save("umap-provisional-annotation.png", DimPlot(obj, reduction = "umap",
              group.by = "provisional_annotation", label = TRUE, repel = TRUE), 13, 8)
  cluster_sizes <- as.data.frame(table(obj$seurat_clusters, obj$Condition))
  names(cluster_sizes) <- c("cluster", "condition", "cells")
  write.csv(cluster_sizes, "cluster-condition-counts.csv", row.names = FALSE)
  write_metrics(list(stage = stage, cells = ncol(obj), clusters = length(levels(obj)),
                     marker_rows = nrow(markers), significant_marker_rows = nrow(significant),
                     annotation_status = "provisional; requires marker review",
                     marker_max_cells_per_ident = p$max_cells_marker))
  report <- c("# GSE200997 Seurat local pilot", "",
              sprintf("Input: %d selected cells from %d original cells; %d sample groups.",
                      cfg$dataset$cells, cfg$dataset$original_cells, length(cfg$dataset$sample_counts)),
              sprintf("After QC: %d cells. Clusters: %d. Reported marker rows: %d.",
                      ncol(obj), length(levels(obj)), nrow(markers)), "",
              "## Methods", "",
              "Seurat: QC -> LogNormalize (10000) -> variable genes -> variable-gene scaling -> PCA -> Louvain -> UMAP/t-SNE -> cluster markers.",
              "Exact stage parameters, random seeds and package versions accompany the output.", "",
              "## Interpretation and limitations", "",
              "- This is a balanced-sample execution pilot, not the full assignment or full-cohort reproduction.",
              "- Input is the deposited UMI matrix; the original authors may already have filtered cells.",
              "- QC thresholds require review using qc-before.png, qc-after.png and the corresponding CSV tables.",
              "- No batch correction or patient-level differential analysis was performed.",
              "- CMS1-CMS4 columns were preserved as metadata, never used as cell-type labels.",
              "- Annotation candidates reflect limited marker overlap and require human review. Epithelial-like does not imply malignancy.",
              "- Cluster marker p-values are exploratory; cells are not independent patient replicates.",
              "- UMAP/t-SNE layout and numeric cluster IDs are not biological conclusions or acceptance targets.", "",
              "## Annotation candidates", "",
              capture.output(print(suggestions, row.names = FALSE)), "",
              "Review marker-dotplot.png, marker-features.png, top-markers.csv and annotation-candidates.csv before accepting labels.")
  writeLines(report, "analysis.md", useBytes = TRUE)
}
