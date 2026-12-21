cat("=== STEP: input_qc_alignment (retry #1: fix boolean parsing of 'included') ===\n")
t_start <- Sys.time()

counts_path <- bioagent_data[["5e4e8b70-7274-4afc-aad2-3d21a941e49e"]]
meta_path   <- bioagent_data[["f2e2fb0b-4d0b-46ed-82f9-2a0afc4805fc"]]
plan_path   <- bioagent_data[["b1e968b3-17d7-4144-a61c-45b2d29a04f8"]]

plan_id_target <- bioagent_parameters[["plan_id"]]
ref_level      <- bioagent_parameters[["reference_level"]]
strip_ver      <- isTRUE(bioagent_parameters[["strip_ensembl_version"]])
cat("approved plan_id =", plan_id_target, "| reference_level =", ref_level,
    "| strip_ensembl_version =", strip_ver, "\n\n")

counts_df <- read.csv(counts_path, check.names = FALSE, stringsAsFactors = FALSE)
meta_df   <- read.csv(meta_path,   check.names = FALSE, stringsAsFactors = FALSE)
plan_df   <- read.csv(plan_path,   check.names = FALSE, stringsAsFactors = FALSE)
cat("[1] read: counts", nrow(counts_df), "x", ncol(counts_df),
    "| metadata", nrow(meta_df), "x", ncol(meta_df),
    "| plan", nrow(plan_df), "x", ncol(plan_df), "\n")

## ---- FIX: robust logical parsing ----
as_bool <- function(x) {
  if (is.logical(x)) return(x)
  s <- toupper(trimws(as.character(x)))
  out <- s %in% c("TRUE","T","1","YES","Y")
  out[is.na(s)] <- FALSE
  out
}

cat("\n[2] select plan rows\n")
cat("    plan_ids:", paste(unique(plan_df$plan_id), collapse = ", "), "\n")
plan_sel <- plan_df[plan_df$plan_id == plan_id_target, , drop = FALSE]
cat("    rows in plan '", plan_id_target, "': ", nrow(plan_sel), "\n", sep = "")
cat("    class(included) =", class(plan_sel$included),
    "| raw unique values:", paste(sprintf("'%s'", unique(plan_sel$included)), collapse = ", "), "\n")
plan_sel$included_bool <- as_bool(plan_sel$included)
cat("    parsed TRUE/FALSE:", sum(plan_sel$included_bool), "/", sum(!plan_sel$included_bool), "\n")

inc <- plan_sel[plan_sel$included_bool, , drop = FALSE]
exc <- plan_sel[!plan_sel$included_bool, , drop = FALSE]
cat("    included rows =", nrow(inc), "| excluded rows =", nrow(exc), "\n")
cat("    included group counts:",
    paste(names(table(inc$group)), table(inc$group), sep = "=", collapse = ", "), "\n")
cat("    EXCLUDED samples and reasons:\n")
if (nrow(exc) > 0) for (i in seq_len(nrow(exc)))
  cat("      -", exc$sample_id[i], "| group =", exc$group[i], "|", exc$reason[i], "\n")
stopifnot(nrow(inc) > 0, all(table(inc$group) > 0))

## ---- alignment checks ----
cat("\n[3] alignment checks\n")
count_cols <- colnames(counts_df)[-1]
chk_a <- setequal(count_cols, meta_df$sample_id) && length(count_cols) == nrow(meta_df)
chk_b <- all(inc$sample_id %in% count_cols)
chk_c <- all(inc$sample_id %in% meta_df$sample_id)
chk_d <- !anyDuplicated(inc$sample_id)
cat("    (a) counts cols == metadata sample_id set :", chk_a, "(", length(count_cols), "/", nrow(meta_df), ")\n")
cat("    (b) included samples all in counts cols   :", chk_b, "\n")
cat("    (c) included samples all in metadata      :", chk_c, "\n")
cat("    (d) included sample_id unique             :", chk_d, "\n")
stopifnot(chk_a, chk_b, chk_c, chk_d)

## ---- colData ----
meta_idx <- match(inc$sample_id, meta_df$sample_id)
colData <- data.frame(
  sample_id            = inc$sample_id,
  patient_id           = meta_df$patient_id[meta_idx],
  group                = meta_df$group[meta_idx],
  sample_type          = meta_df$sample_type[meta_idx],
  qc_risk              = as_bool(meta_df$qc_risk[meta_idx]),
  average_read_length  = meta_df$average_read_length[meta_idx],
  read_length_category = meta_df$read_length_category[meta_idx],
  workflow_version     = meta_df$workflow_version[meta_idx],
  pair_id              = meta_df$pair_id[meta_idx],
  stringsAsFactors     = FALSE
)
colData$group <- factor(colData$group, levels = c(ref_level, setdiff(unique(colData$group), ref_level)))
cat("\n[4] colData:", nrow(colData), "samples; group levels:",
    paste(levels(colData$group), collapse = " < "), "\n")
print(colData[, c("sample_id","patient_id","group","sample_type","qc_risk",
                  "average_read_length","workflow_version")], row.names = FALSE)
print(table(colData$group))
stopifnot(levels(colData$group)[1] == ref_level)

cat("\n[5] design facts\n")
cat("    duplicated patient_id in final set:", anyDuplicated(colData$patient_id), "\n")
cat("    pair_id non-empty values          :", sum(!is.na(colData$pair_id) & nzchar(as.character(colData$pair_id))), "\n")
cat("    pairing possible                  :", FALSE, "\n")
cat("    group x qc_risk crosstab:\n"); print(table(colData$group, colData$qc_risk))

## ---- counts ----
cnt <- counts_df[, c("gene_id", colData$sample_id), drop = FALSE]
lib <- colSums(cnt[, -1, drop = FALSE])
cat("\n[6] library sizes (M reads):\n"); print(round(lib/1e6, 2))
cat("    genes total:", nrow(cnt), "\n")
cat("    genes all-zero across selected samples:", sum(rowSums(cnt[, -1, drop = FALSE]) == 0), "\n")
cnt$gene_id_noversion <- if (strip_ver) sub("\\..*$", "", cnt$gene_id) else cnt$gene_id
dup_ids <- unique(cnt$gene_id_noversion[duplicated(cnt$gene_id_noversion)])
cat("    gene_id example:", cnt$gene_id[1], "-> stripped:", cnt$gene_id_noversion[1], "\n")
cat("    duplicated gene_id_noversion:", sum(duplicated(cnt$gene_id_noversion)),
    "involving", length(dup_ids), "distinct IDs\n")
if (length(dup_ids)) cat("    examples:", paste(head(dup_ids, 5), collapse = ", "), "\n")
par_rows <- cnt[grepl("_PAR_Y$", cnt$gene_id), , drop = FALSE]
cat("    PAR_Y style rows detected:", nrow(par_rows), "\n")
cnt_tidy <- cnt[, c("gene_id","gene_id_noversion", colData$sample_id), drop = FALSE]

## ---- write outputs ----
write.csv(cnt_tidy, "counts_tidy.csv", row.names = FALSE)
write.csv(colData,  "colData_aligned.csv", row.names = FALSE)
cat("\n[7] wrote outputs; counts_tidy dims:", nrow(cnt_tidy), "x", ncol(cnt_tidy), "\n")

jesc <- function(s){ s <- gsub("\\\\","\\\\\\\\",s); gsub('"','\\\\"',s) }
jstr <- function(v) paste0('"', vapply(as.character(v), jesc, character(1)), '"', collapse = ", ")
jn   <- function(v) paste(format(v, scientific = FALSE, trim = TRUE), collapse = ", ")
jb   <- function(v) paste(ifelse(v, "true", "false"), collapse = ", ")

align_tbl <- data.frame(sample_id = count_cols, stringsAsFactors = FALSE)
align_tbl$in_counts     <- TRUE
align_tbl$in_metadata   <- count_cols %in% meta_df$sample_id
align_tbl$in_plan_included <- count_cols %in% inc$sample_id
align_tbl$group   <- meta_df$group[match(count_cols, meta_df$sample_id)]
align_tbl$qc_risk <- as_bool(meta_df$qc_risk[match(count_cols, meta_df$sample_id)])

rows <- sprintf('    {"sample_id": "%s", "in_counts": %s, "in_metadata": %s, "in_plan_included": %s, "group": "%s", "qc_risk": %s}',
  align_tbl$sample_id, tolower(align_tbl$in_counts), tolower(align_tbl$in_metadata),
  tolower(align_tbl$in_plan_included), align_tbl$group, tolower(align_tbl$qc_risk))

exc_rows <- sprintf('    {"sample_id": "%s", "group": "%s", "reason": "%s"}',
  exc$sample_id, exc$group, vapply(exc$reason, jesc, character(1)))

json_lines <- c(
'{',
'  "step": "input_qc_alignment",',
sprintf('  "plan_id": "%s",', plan_id_target),
sprintf('  "reference_level": "%s",', ref_level),
sprintf('  "timestamp": "%s",', format(Sys.time(), "%Y-%m-%dT%H:%M:%S")),
'  "retry_note": "Attempt 1 selected 0 samples because the boolean column included was parsed as text (\\"True\\"/\\"False\\") and tested with %in% TRUE. Fixed with a case-insensitive parser; no parameters changed.",',
'  "inputs": {',
sprintf('    "counts_resource": "5e4e8b70-7274-4afc-aad2-3d21a941e49e", "file": "LUSC_counts.csv", "rows": %d, "cols": %d,', nrow(counts_df), ncol(counts_df)),
sprintf('    "metadata_resource": "f2e2fb0b-4d0b-46ed-82f9-2a0afc4805fc", "file": "LUSC_metadata.csv", "rows": %d, "cols": %d,', nrow(meta_df), ncol(meta_df)),
sprintf('    "sample_plan_resource": "b1e968b3-17d7-4144-a61c-45b2d29a04f8", "file": "LUSC_analysis_samples.csv", "rows": %d, "cols": %d, "plan_ids": [%s]', nrow(plan_df), ncol(plan_df), jstr(unique(plan_df$plan_id))),
'  },',
'  "checks": {',
sprintf('    "counts_columns_equal_metadata_sample_ids": %s,', tolower(as.character(chk_a))),
sprintf('    "included_plan_samples_all_in_counts": %s,', tolower(as.character(chk_b))),
sprintf('    "included_plan_samples_all_in_metadata": %s,', tolower(as.character(chk_c))),
sprintf('    "included_sample_id_unique": %s,', tolower(as.character(chk_d))),
sprintf('    "duplicated_patient_id_in_final_set": %d,', anyDuplicated(colData$patient_id)),
sprintf('    "pair_id_nonempty_in_final_set": %d,', sum(!is.na(colData$pair_id) & nzchar(as.character(colData$pair_id)))),
'    "paired_design_applicable": false',
'  },',
'  "final_sample_set": {',
sprintf('    "n_samples": %d,', nrow(colData)),
sprintf('    "group_counts": {"Tumor": %d, "Normal": %d},', sum(colData$group=="Tumor"), sum(colData$group=="Normal")),
sprintf('    "n_patients_unique": %d,', length(unique(colData$patient_id))),
sprintf('    "sample_ids": [%s],', jstr(colData$sample_id)),
sprintf('    "library_sizes_millions": {%s}', paste(sprintf('"%s": %.2f', names(lib), as.numeric(lib)/1e6), collapse = ", ")),
'  },',
'  "counts_matrix": {',
sprintf('    "n_genes_total": %d,', nrow(cnt_tidy)),
sprintf('    "n_genes_all_zero_in_selected": %d,', sum(rowSums(cnt_tidy[, colData$sample_id, drop = FALSE]) == 0)),
sprintf('    "ensembl_version_stripped": %s,', tolower(as.character(strip_ver))),
sprintf('    "duplicated_gene_id_noversion": %d,', sum(duplicated(cnt_tidy$gene_id_noversion))),
sprintf('    "n_distinct_gene_id_noversion": %d', length(unique(cnt_tidy$gene_id_noversion))),
'  },',
'  "excluded_samples": [',
paste(exc_rows, collapse = ",\n"),
'  ],',
'  "discrepancies": [',
sprintf('    {"item": "task_goal_text_vs_approved_plan", "detail": "Goal text mentions 8 Tumor / 8 Normal; approved plan_id=primary with included=TRUE yields %d Tumor / %d Normal out of %d samples (%d excluded). Executed strictly per approved parameters; difference flagged for human confirmation.", "status": "requires_human_confirmation"}', sum(colData$group=="Tumor"), sum(colData$group=="Normal"), nrow(colData), nrow(exc)),
'    {"item": "multi_plan_table", "detail": "LUSC_analysis_samples.csv contains 4 alternative sample plans; only plan_id=primary was used. Sensitivity analyses (sensitivity_workflow, sensitivity_qc_risk, sensitivity_read_length) were not executed.", "status": "limited"}',
sprintf('    {"item": "duplicate_gene_ids_after_version_strip", "detail": "%d rows share a version-stripped Ensembl ID (PAR_Y-style duplicates possible: %d PAR_Y rows). Aggregation/deduplication rule is deferred to the DE step and will be reported.", "status": "pending_decision"}', sum(duplicated(cnt_tidy$gene_id_noversion)), nrow(par_rows)),
'  ],',
'  "sample_alignment_table": [',
paste(rows, collapse = ",\n"),
'  ]',
'}')
writeLines(json_lines, "sample_alignment_check.json")
cat("[8] wrote sample_alignment_check.json\n")

cat("\n[9] step elapsed:", round(as.numeric(difftime(Sys.time(), t_start, units="secs")), 2), "sec\n")
cat("files in wd:", paste(list.files("."), collapse = ", "), "\n")
cat("=== input_qc_alignment DONE ===\n")