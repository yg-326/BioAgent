suppressPackageStartupMessages({library(jsonlite); library(ggplot2)})

outdir <- "/workspace"
cat("==== Step: go_kegg_enrichment (part 2: figures + summary) ====\n")
cat("-- R:", R.version.string, "\n")

## ---------- 1. read same-attempt GO/KEGG tables ----------
go_files <- c("GO_BP_up.csv","GO_CC_up.csv","GO_MF_up.csv",
              "GO_BP_down.csv","GO_CC_down.csv","GO_MF_down.csv")
kegg_files <- c("KEGG_up.csv","KEGG_down.csv")

tab <- list()
for (f in c(go_files, kegg_files)) {
  df <- read.csv(inputs$previous[[f]], stringsAsFactors = FALSE, check.names = FALSE)
  tab[[f]] <- df
  cat(sprintf("-- %-14s rows=%4d  cols=%s\n", f, nrow(df), paste(names(df), collapse = ",")))
}

## ---------- 2. plotting helpers ----------
ratio_num <- function(x) {
  vapply(strsplit(as.character(x), "/", fixed = TRUE),
         function(v) as.numeric(v[1]) / as.numeric(v[2]), numeric(1))
}

top_n <- as.integer(parameters$plot_show_category)

mk_dotplot <- function(df, ttl) {
  d <- df[order(df$p.adjust, df$pvalue), , drop = FALSE]
  d <- head(d, top_n)
  if (nrow(d) == 0) return(NULL)
  d$gr <- ratio_num(d$GeneRatio)
  d$Description <- factor(d$Description, levels = rev(unique(d$Description)))
  ggplot(d, aes(x = gr, y = Description, size = Count, colour = p.adjust)) +
    geom_point() +
    scale_colour_gradient(low = "red", high = "blue") +
    scale_size_continuous(range = c(1.5, 6)) +
    labs(title = ttl, x = "GeneRatio", y = NULL, colour = "p.adjust", size = "Count") +
    theme_bw(base_size = 8) +
    theme(plot.title = element_text(size = 9, face = "bold"))
}

mk_barplot <- function(df, ttl) {
  d <- df[order(df$p.adjust, df$pvalue), , drop = FALSE]
  d <- head(d, top_n)
  if (nrow(d) == 0) return(NULL)
  d$Description <- factor(d$Description, levels = rev(unique(d$Description)))
  ggplot(d, aes(x = Count, y = Description, fill = p.adjust)) +
    geom_col() +
    scale_fill_gradient(low = "red", high = "blue") +
    labs(title = ttl, x = "Gene Count", y = NULL, fill = "p.adjust") +
    theme_bw(base_size = 8) +
    theme(plot.title = element_text(size = 9, face = "bold"))
}

note_page <- function(msg) {
  plot.new()
  text(0.5, 0.55, msg, cex = 0.95)
}

## ---------- 3. multi-page PDF ----------
pdf_path <- file.path(outdir, "enrichment_dotplots.pdf")
pdf(pdf_path, width = 9, height = 7, onefile = TRUE)

for (dirn in c("up", "down")) {
  for (ont in c("BP", "CC", "MF")) {
    key <- paste0("GO_", ont, "_", dirn)
    df  <- tab[[paste0(key, ".csv")]]
    lab <- paste0("GO ", ont, " - ", ifelse(dirn == "up", "up-regulated (Tumor>Normal)",
                                             "down-regulated (Tumor<Normal)"))
    p1 <- mk_dotplot(df, paste0(lab, " : top ", top_n, " terms (dotplot)"))
    if (is.null(p1)) note_page(paste0(lab, "\nno significant term")) else print(p1)
    p2 <- mk_barplot(df, paste0(lab, " : top ", top_n, " terms (barplot)"))
    if (is.null(p2)) note_page(paste0(lab, "\nno significant term")) else print(p2)
  }
}

## KEGG pages (annotation unavailable in this environment -> explicitly documented)
for (dirn in c("up", "down")) {
  df <- tab[[paste0("KEGG_", dirn, ".csv")]]
  if (nrow(df) == 0) {
    note_page(paste0("KEGG over-representation - ", dirn, "-regulated genes\n",
                     "0 significant term (empty table with header)\n",
                     "online KEGG REST API unreachable (network disabled);\n",
                     "offline fallback use_internal_data=TRUE unavailable\n",
                     "because package 'KEGG.db' is not installed.\n",
                     "Status: kegg_annotation_unavailable (not an analysis failure)"))
  } else {
    print(mk_dotplot(df, paste0("KEGG - ", dirn, " : top ", top_n, " pathways")))
  }
}
invisible(dev.off())
cat("-- wrote:", pdf_path, "| size bytes:", file.info(pdf_path)$size, "\n")

## ---------- 4. summary JSON ----------
de <- fromJSON(inputs$differential_expression[["DE_entrez_up_down_and_universe.json"]],
               simplifyVector = TRUE)

go_counts <- list()
for (dirn in c("up", "down")) {
  go_counts[[dirn]] <- list()
  for (ont in c("BP", "CC", "MF")) {
    df <- tab[[paste0("GO_", ont, "_", dirn, ".csv")]]
    go_counts[[dirn]][[ont]] <- list(
      n_terms = nrow(df),
      top_term = if (nrow(df) > 0) df$Description[order(df$p.adjust, df$pvalue)][1] else NA_character_,
      top_p_adjust = if (nrow(df) > 0) signif(df$p.adjust[order(df$p.adjust, df$pvalue)][1], 6) else NA_real_,
      top_count = if (nrow(df) > 0) as.integer(df$Count[order(df$p.adjust, df$pvalue)][1]) else NA_integer_
    )
  }
}

kegg_status <- list(
  mode = "unavailable",
  online_attempted = TRUE,
  online_error = "Failed to download KEGG data (rest.kegg.jp unreachable; network disabled in this run environment)",
  internal_fallback_attempted = TRUE,
  internal_fallback_error = "there is no package called 'KEGG.db'",
  annotation_available = FALSE,
  kegg_up_terms = nrow(tab[["KEGG_up.csv"]]),
  kegg_down_terms = nrow(tab[["KEGG_down.csv"]]),
  empty_tables_with_header = TRUE,
  interpretation = "KEGG ORA could not be evaluated; empty headered tables are reported, not a pipeline failure."
)

summary_list <- list(
  step = "go_kegg_enrichment",
  contrast = de$contrast,
  direction_definition = de$direction,
  parameters = list(
    orgdb = "org.Hs.eg.db", keytype = "ENTREZID",
    go_ontologies = as.character(parameters$go_ontologies),
    p_adjust_method = as.character(parameters$p_adjust_method),
    pvalue_cutoff = as.numeric(parameters$pvalue_cutoff),
    qvalue_cutoff = as.numeric(parameters$qvalue_cutoff),
    kegg_organism = as.character(parameters$kegg_organism),
    kegg_fallback_internal_data = isTRUE(parameters$kegg_fallback_internal_data),
    plot_show_category = top_n,
    universe = "all prefiltered genes mapped to ENTREZID (union with up/down sets)"
  ),
  input_gene_sets = list(
    n_up_entrez = length(de$up_entrez),
    n_down_entrez = length(de$down_entrez),
    n_universe_entrez = length(de$universe_entrez)
  ),
  id_mapping_loss = list(
    n_significant_total = de$n_significant,
    n_significant_with_entrez = de$n_significant_with_entrez,
    n_significant_lost = de$n_significant - de$n_significant_with_entrez,
    n_universe_prefilter_genes = de$n_universe_prefilter_genes,
    n_universe_entrez = de$n_universe_entrez,
    n_universe_lost = de$n_universe_prefilter_genes - de$n_universe_entrez
  ),
  go_enrichment = go_counts,
  kegg_enrichment = kegg_status,
  output_files = list(
    go_up_bp = "GO_BP_up.csv", go_down_bp = "GO_BP_down.csv",
    go_up_cc = "GO_CC_up.csv", go_down_cc = "GO_CC_down.csv",
    go_up_mf = "GO_MF_up.csv", go_down_mf = "GO_MF_down.csv",
    kegg_up = "KEGG_up.csv", kegg_down = "KEGG_down.csv",
    plots = "enrichment_dotplots.pdf", summary = "enrichment_summary.json"
  ),
  notes = c(
    "enrichGO used readable=TRUE; geneID column therefore contains SYMBOLs.",
    "Universe = prefiltered genes mapped to ENTREZID, unioned with the up/down study sets (population set must contain the study set).",
    "KEGG online annotation unreachable and package KEGG.db absent -> KEGG results documented as unavailable.",
    "ORA only; no GSEA/GSVA, no batch correction."
  ),
  generated_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%S%z")
)

json_path <- file.path(outdir, "enrichment_summary.json")
writeLines(toJSON(summary_list, auto_unbox = TRUE, pretty = TRUE, na = "null"), json_path)
cat("-- wrote:", json_path, "| size bytes:", file.info(json_path)$size, "\n")

cat("\n==== GO term counts ====\n")
for (dirn in c("up", "down")) {
  cat(sprintf("-- %-4s : BP=%3d  CC=%3d  MF=%3d\n", dirn,
              go_counts[[dirn]]$BP$n_terms, go_counts[[dirn]]$CC$n_terms, go_counts[[dirn]]$MF$n_terms))
}
cat("-- KEGG: up terms =", kegg_status$kegg_up_terms, "| down terms =", kegg_status$kegg_down_terms,
    "| annotation_available =", kegg_status$annotation_available, "\n")

cat("\n==== DONE ====\nFiles:\n")
print(list.files(outdir, pattern = "^(GO_|KEGG_|enrichment_)"))