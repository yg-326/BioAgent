#!/usr/bin/env python3
"""TCGA-LUSC 案例复现入口。

一次性完成：读取历史分析产物 → 结果核验 → 绘图 → 生成 HTML 报告。

不重新运行 DESeq2 / GO 富集（这些真实结果已保存在 results/ 中），
也不调用任何 LLM / Agent。火山图与 GO 富集图直接来自真实结果表；
热图与 PCA 使用 log2(counts+1) 归一化重新计算（仅用于可视化，
历史报告使用的是 DESeq2 VST），已在报告中明确标注。

依赖：pandas, numpy, matplotlib（`pip install pandas numpy matplotlib`）。
运行：`python code/reproduce.py`（工作目录为 examples/tcga_lusc）。
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
REPORTS = ROOT / "reports"
PROVENANCE = ROOT / "provenance"

# 与历史运行一致的判显著阈值（见 code/differential_expression.R）
SIG_PADJ = 0.05
SIG_LFC = 1.0
HEATMAP_TOP_N = 50
DOTPLOT_TOP_N = 15

metrics: dict = {}


def log(msg: str) -> None:
    print(msg)


def verify(condition: bool, what: str, expected: object, got: object) -> None:
    ok = bool(condition)
    log(f"  [{'PASS' if ok else 'FAIL'}] {what}: 期望 {expected}，实际 {got}")
    if not ok:
        raise SystemExit(f"核验失败：{what}")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    counts = pd.read_csv(DATA / "LUSC_counts.csv")
    meta = pd.read_csv(DATA / "LUSC_metadata.csv")
    samples = pd.read_csv(DATA / "LUSC_analysis_samples.csv")
    return counts, meta, samples


def load_results() -> dict[str, pd.DataFrame]:
    shr = pd.read_csv(RESULTS / "deseq2_lfcshrunk_results.csv")
    full = pd.read_csv(RESULTS / "deseq2_all_genes_results.csv")
    go = {
        f"{ont}_{d}": pd.read_csv(RESULTS / f"GO_{ont}_{d}.csv")
        for ont in ("BP", "CC", "MF") for d in ("up", "down")
    }
    kegg = {d: pd.read_csv(RESULTS / f"KEGG_{d}.csv") for d in ("up", "down")}
    summary = json.loads((RESULTS / "enrichment_summary.json").read_text(encoding="utf-8"))
    return {"shr": shr, "full": full, "go": go, "kegg": kegg, "summary": summary}


def final_samples(counts, meta) -> tuple[list[str], dict[str, str]]:
    """规范样本集 = count 矩阵列（16），分组取自 metadata。"""
    sel_ids = [c for c in counts.columns if c != "gene_id"]
    group = dict(zip(meta["sample_id"], meta["group"]))
    return sel_ids, group


def verify_results(counts, meta, samples, res) -> None:
    log("== 结果核验 ==")
    sel_ids, group = final_samples(counts, meta)
    n_tumor = sum(1 for s in sel_ids if group.get(s) == "Tumor")
    n_normal = sum(1 for s in sel_ids if group.get(s) == "Normal")
    verify(len(sel_ids) == 16 and set(sel_ids) == set(meta["sample_id"]),
           "样本数(16)与 metadata 一致", 16, len(sel_ids))
    verify(n_tumor == 8 and n_normal == 8, "Tumor/Normal 各 8", "8/8", f"{n_tumor}/{n_normal}")
    n_pre_qc = len(samples)
    verify(n_pre_qc == 64, "QC 前候选样本数(64)", 64, n_pre_qc)

    full = res["full"]
    shr = res["shr"]
    verify(len(full) == 22146, "预过滤后基因数", 22146, len(full))
    sig = full[(full["padj"] < SIG_PADJ) & (full["log2FoldChange"].abs() >= SIG_LFC)]
    verify(len(sig) == 6990, "显著差异基因数 (padj<0.05 & |log2FC|>=1)", 6990, len(sig))
    up = sig[sig["log2FoldChange"] > 0]
    dn = sig[sig["log2FoldChange"] < 0]
    metrics["n_samples"] = len(sel_ids)
    metrics["n_tumor"] = n_tumor
    metrics["n_normal"] = n_normal
    metrics["n_genes_tested"] = len(full)
    metrics["n_significant"] = len(sig)
    metrics["n_up"] = len(up)
    metrics["n_down"] = len(dn)

    s = res["summary"]
    go_exp = s["go_enrichment"]
    go_n = 0
    for d in ("up", "down"):
        for ont in ("BP", "CC", "MF"):
            n = len(res["go"][f"{ont}_{d}"])
            exp = go_exp[d][ont]["n_terms"]
            verify(n == exp, f"GO_{ont}_{d} term 数", exp, n)
            go_n += n
    metrics["n_go_terms"] = go_n
    kegg_up = len(res["kegg"]["up"])
    kegg_down = len(res["kegg"]["down"])
    verify(kegg_up == 0 and kegg_down == 0, "KEGG term 数（历史运行不可用）", "0/0", f"{kegg_up}/{kegg_down}")
    metrics["n_kegg_terms"] = kegg_up + kegg_down
    metrics["kegg_status"] = s["kegg_enrichment"]["mode"]
    log("  核验全部通过 ✓")


def plot_volcano(shr: pd.DataFrame) -> None:
    df = shr[["gene_id", "log2FoldChange", "padj"]].dropna()
    df = df[df["padj"] > 0].copy()
    df["neglog10p"] = -np.log10(df["padj"])
    df["status"] = "Not significant"
    df.loc[(df["padj"] < SIG_PADJ) & (df["log2FoldChange"] >= SIG_LFC), "status"] = "Up in Tumor"
    df.loc[(df["padj"] < SIG_PADJ) & (df["log2FoldChange"] <= -SIG_LFC), "status"] = "Down in Tumor"
    colors = {"Up in Tumor": "#B2182B", "Down in Tumor": "#2166AC", "Not significant": "#BDBDBD"}
    fig, ax = plt.subplots(figsize=(8, 6))
    for status, c in colors.items():
        sub = df[df["status"] == status]
        ax.scatter(sub["log2FoldChange"], sub["neglog10p"], s=6, alpha=0.5, c=c, label=status, linewidths=0)
    ax.axvline(-SIG_LFC, ls="--", c="grey", lw=0.8)
    ax.axvline(SIG_LFC, ls="--", c="grey", lw=0.8)
    ax.axhline(-math.log10(SIG_PADJ), ls="--", c="grey", lw=0.8)
    ax.set_xlabel("shrunken log2 fold change (Tumor / Normal)")
    ax.set_ylabel("-log10 adjusted p-value")
    ax.set_title("Tumor vs Normal (DESeq2, apeglm-shrunken LFC)")
    ax.legend(loc="upper right", fontsize=8, markerscale=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "repro_volcano.png", dpi=120)
    plt.close(fig)


def plot_heatmap(counts, meta, shr) -> None:
    sel_ids, group = final_samples(counts, meta)
    sig = shr[(shr["padj"] < SIG_PADJ) & (shr["log2FoldChange"].abs() >= SIG_LFC)]
    top = sig.reindex(sig["log2FoldChange"].abs().sort_values(ascending=False).index).head(HEATMAP_TOP_N)
    top_ids = top["gene_id"].tolist()
    cnt = counts.copy()
    cnt["gene_id"] = cnt["gene_id"].str.replace(r"\..*$", "", regex=True)
    cnt = cnt.groupby("gene_id").sum()
    sub = cnt.reindex([g for g in top_ids if g in cnt.index])
    sub = sub[[c for c in sel_ids if c in sub.columns]]
    mat = np.log2(sub.values + 1.0)
    z = (mat - mat.mean(axis=1, keepdims=True)) / (mat.std(axis=1, keepdims=True) + 1e-12)
    z = np.clip(z, -2.5, 2.5)
    groups = [group.get(c, "?") for c in sub.columns]
    fig, ax = plt.subplots(figsize=(9, 11))
    im = ax.imshow(z, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5)
    ax.set_xticks(range(len(sub.columns)))
    ax.set_xticklabels(sub.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(sub.index)))
    ax.set_yticklabels(sub.index, fontsize=5.5)
    for i, g in enumerate(groups):
        ax.text(i, -1.4, "T" if g == "Tumor" else "N", ha="center", fontsize=7,
                color="#B2182B" if g == "Tumor" else "#2166AC")
    ax.set_title(f"Top {len(sub.index)} DE genes (log2(counts+1) z-score; historical used DESeq2 VST)")
    fig.colorbar(im, ax=ax, shrink=0.4, label="z-score")
    fig.tight_layout()
    fig.savefig(FIGURES / "repro_heatmap.png", dpi=120)
    plt.close(fig)


def plot_pca(counts, meta) -> None:
    sel_ids, group = final_samples(counts, meta)
    cnt = counts.copy()
    cnt["gene_id"] = cnt["gene_id"].str.replace(r"\..*$", "", regex=True)
    cnt = cnt.groupby("gene_id").sum()
    mat = cnt[sel_ids]
    # 取方差较大的基因做 PCA，避免全矩阵过慢
    var = mat.var(axis=1)
    keep = var.nlargest(5000).index
    m = np.log2(mat.loc[keep].values.T + 1.0)
    m = m - m.mean(axis=0)
    u, s, vt = np.linalg.svd(m, full_matrices=False)
    pc = u[:, :2] * s[:2]
    pct = s[:2] ** 2 / (s ** 2).sum() * 100
    groups = [group.get(sid, "?") for sid in sel_ids]
    colors = np.where(np.array(groups) == "Tumor", "#B2182B", "#2166AC")
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(pc[:, 0], pc[:, 1], c=colors, s=60)
    for i, sid in enumerate(sel_ids):
        ax.annotate(sid, (pc[i, 0], pc[i, 1]), fontsize=6, alpha=0.8)
    ax.set_xlabel(f"PC1 ({pct[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({pct[1]:.1f}%)")
    ax.set_title("PCA (log2(counts+1); historical used DESeq2 VST)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#B2182B", label="Tumor"), Patch(color="#2166AC", label="Normal")])
    fig.tight_layout()
    fig.savefig(FIGURES / "repro_pca.png", dpi=120)
    plt.close(fig)


def plot_go_dotplot(go_df: pd.DataFrame, title: str, out: Path) -> None:
    df = go_df.sort_values(["p.adjust", "pvalue"]).head(DOTPLOT_TOP_N).copy()
    if df.empty:
        return
    df["GeneRatio"] = df["GeneRatio"].apply(
        lambda x: int(x.split("/")[0]) / int(x.split("/")[1]) if "/" in str(x) else np.nan)
    df = df.sort_values("GeneRatio")
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(df["GeneRatio"], df["Description"], s=df["Count"] * 4,
                    c=df["p.adjust"], cmap="RdYlBu_r", norm=matplotlib.colors.LogNorm())
    fig.colorbar(sc, ax=ax, label="p.adjust")
    ax.set_xlabel("GeneRatio")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def generate_report(figures: list[tuple[str, str]]) -> None:
    """figures: (标题, 相对 figures/ 的文件名)"""
    fig_blocks = "\n".join(
        f'<h3>{t}</h3><img src="../figures/{f}" style="max-width:800px;width:100%;border:1px solid #ddd;"/>'
        for t, f in figures
    )
    html = f"""<!DOCTYPE html>
<html lang="zh"><head><meta charset="utf-8"/>
<title>TCGA-LUSC 差异表达与富集分析（复现报告）</title>
<style>
body{{font-family:-apple-system,'Segoe UI',Roboto,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#222;line-height:1.6}}
h1,h2{{border-bottom:1px solid #eee;padding-bottom:.3rem}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ddd;padding:6px 10px;text-align:left}}
th{{background:#f5f5f5}}code{{background:#f5f5f5;padding:1px 5px;border-radius:3px}}
.note{{color:#666;font-size:.9em}}
</style></head><body>
<h1>TCGA-LUSC 肿瘤 vs 正常组织差异表达与功能富集分析</h1>
<p class="note">本报告由 <code>code/reproduce.py</code> 从历史分析产物（<code>results/</code>）读取并核验后生成，
不重新运行 DESeq2 / GO 富集，不调用任何 LLM。科学结果为真实历史运行产物。</p>

<h2>结果核验</h2>
<table>
<tr><th>指标</th><th>数值</th></tr>
<tr><td>样本数（Tumor / Normal）</td><td>{metrics['n_samples']}（{metrics['n_tumor']} / {metrics['n_normal']}）</td></tr>
<tr><td>预过滤后基因数</td><td>{metrics['n_genes_tested']}</td></tr>
<tr><td>显著差异基因（padj&lt;0.05 且 |log2FC|≥1）</td><td>{metrics['n_significant']}</td></tr>
<tr><td>上调 / 下调</td><td>{metrics['n_up']} / {metrics['n_down']}</td></tr>
<tr><td>GO 富集 term 数（BP/CC/MF × up/down）</td><td>{metrics['n_go_terms']}</td></tr>
<tr><td>KEGG 富集</td><td>{metrics['n_kegg_terms']}（状态：{metrics['kegg_status']}）</td></tr>
</table>

<h2>图表</h2>
{fig_blocks}
</body></html>"""
    (REPORTS / "reproduced_report.html").write_text(html, encoding="utf-8")
    log(f"  报告已生成：reports/reproduced_report.html")


def main() -> None:
    for d in (FIGURES, REPORTS, PROVENANCE):
        d.mkdir(parents=True, exist_ok=True)
    log("== 读取数据 ==")
    counts, meta, samples = load_data()
    log(f"  counts: {counts.shape[0]} 基因 × {counts.shape[1]-1} 样本")
    res = load_results()
    log("== 读取结果产物 ==")
    verify_results(counts, meta, samples, res)

    log("== 绘图 ==")
    plot_volcano(res["shr"])
    log("  figures/repro_volcano.png")
    plot_heatmap(counts, meta, res["shr"])
    log("  figures/repro_heatmap.png")
    plot_pca(counts, meta)
    log("  figures/repro_pca.png")
    plot_go_dotplot(res["go"]["BP_up"], "GO BP up-regulated (top 15)", FIGURES / "repro_go_bp_up_dotplot.png")
    log("  figures/repro_go_bp_up_dotplot.png")
    plot_go_dotplot(res["go"]["BP_down"], "GO BP down-regulated (top 15)", FIGURES / "repro_go_bp_down_dotplot.png")
    log("  figures/repro_go_bp_down_dotplot.png")

    log("== 生成报告 ==")
    generate_report([
        ("火山图（DESeq2 apeglm-shrunken LFC）", "repro_volcano.png"),
        ("Top DE 基因热图", "repro_heatmap.png"),
        ("PCA（log2(counts+1)）", "repro_pca.png"),
        ("GO BP up 富集点图", "repro_go_bp_up_dotplot.png"),
        ("GO BP down 富集点图", "repro_go_bp_down_dotplot.png"),
    ])

    (PROVENANCE / "reproduction_metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"  复现指标已写入 provenance/reproduction_metrics.json")
    log("== 全部完成 ✓ ==")


if __name__ == "__main__":
    main()
