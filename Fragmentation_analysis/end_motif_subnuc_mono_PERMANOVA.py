"""Subnucleosomal vs all non-subnucleosomal 4-mer end-motif comparison.

Re-uses the statistics/plotting functions of cfDNA_BRCA2_PERMANOVA.py. Deltas are
signed as subnucleosomal - non-subnucleosomal. Tests are unpaired label-shuffling
permutation tests (PERMANOVA, PERMDISP and per-motif mean difference).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

GROUP_A, GROUP_B = "sub", "non_sub"  # delta = GROUP_A - GROUP_B


def load_reference_module(path: Path):
    spec = importlib.util.spec_from_file_location("brca2_permanova", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Subnucleosomal vs all non-subnucleosomal PERMANOVA")
    p.add_argument("--sub-dir", default=r"D:\coronary_cfDNA\fragmentomics_coronary_corprefix_q40_120_4mer")
    p.add_argument(
        "--non-sub-dir",
        "--mono-dir",
        dest="non_sub_dir",
        default=r"D:\coronary_cfDNA\coronary_cfDNA\non_subnucleosomal_bam\results2_non_sub",
        help="Non-subnucleosomal motif directory (--mono-dir is retained as a legacy alias)",
    )
    p.add_argument("--outdir", default=r"D:\coronary_cfDNA\subnuc_non_sub_permanova_output")
    p.add_argument("--prefix", default="cor", help="Only samples whose name starts with this prefix are used")
    p.add_argument("--reference-script", default=r"D:\BRCA2-misc-files\cfDNA_BRCA2_PERMANOVA.py")
    p.add_argument(
        "--expected-freqs",
        default=r"D:\coronary_cfDNA\fragmentomics_coronary_fixed\permanova_output\hg38_expected_4mer_frequencies.csv",
    )
    p.add_argument("--reference", default=r"C:\Users\gissu\Documents\hg38\hg38.fa",
                   help="hg38 fasta, only used if the expected-frequency cache is missing")
    p.add_argument("--pca-script", default=r"D:\BRCA2-misc-files\cfDNA_BRCA2_4-mer_PCA.py")
    p.add_argument("--top-motifs", type=int, default=25, help="Number of most abundant motifs used for the PCA")
    p.add_argument("--permutations", type=int, default=100000)
    p.add_argument("--random-seed", type=int, default=42)
    return p.parse_args()


def read_counts(path: Path, motifs: list[str]) -> pd.Series:
    t = pd.read_csv(path)
    t.columns = [c.strip().lower() for c in t.columns]
    t["motif"] = t["motif"].str.upper()
    return t.groupby("motif")["count"].sum().reindex(motifs).fillna(0.0)


def canonical_sample_name(name: str) -> str:
    """Return a shared cor_barcodeNN identifier for the supported sub-fraction names."""
    name = re.sub(r"^(?:sub|non_sub)_", "", name)
    barcode_match = re.search(r"barcode[_-]?(\d+)", name, flags=re.IGNORECASE)
    if barcode_match:
        return f"cor_barcode{int(barcode_match.group(1)):02d}"
    stem_match = re.search(r"STEMI[_-](\d+)", name, flags=re.IGNORECASE)
    if stem_match:
        return f"cor_barcode{int(stem_match.group(1)):02d}"
    return name


def collect(
    directory: Path,
    suffix: str,
    file_prefix: str,
    group: str,
    motifs: list[str],
) -> dict[str, pd.Series]:
    out = {}
    for f in sorted(directory.glob(f"{file_prefix}*{suffix}")):
        source_name = f.name[: -len(suffix)]
        if "." in source_name:
            continue
        barcode = canonical_sample_name(source_name)
        out[barcode] = read_counts(f, motifs)
    if not out:
        raise FileNotFoundError(f"No {file_prefix}*{suffix} files in {directory}")
    return out


def motif_results(mod, normalized, sample_a, sample_b, permutations, seed) -> pd.DataFrame:
    values = normalized.loc[sample_a + sample_b].to_numpy(dtype=float)
    groups = np.array([GROUP_A] * len(sample_a) + [GROUP_B] * len(sample_b), dtype=object)
    deltas, pvals = mod.permutation_pvalues_two_sample(
        values, groups, GROUP_A, GROUP_B, permutations, np.random.default_rng(seed + 1300)
    )
    q = mod.bh_fdr(pvals)
    df = pd.DataFrame(
        {
            "comparison": f"{GROUP_A} vs {GROUP_B}",
            "group_a": GROUP_A,
            "group_b": GROUP_B,
            "motif": normalized.columns,
            "mean_group_a_pct": normalized.loc[sample_a].mean().to_numpy(),
            "mean_group_b_pct": normalized.loc[sample_b].mean().to_numpy(),
            "delta_pct": deltas,
            "abs_delta_pct": np.abs(deltas),
            "p_value": pvals,
            "q_value": q,
        }
    )
    df["higher_in"] = np.where(df["delta_pct"] > 0, GROUP_A, np.where(df["delta_pct"] < 0, GROUP_B, "tie"))
    return df.sort_values(["q_value", "p_value", "abs_delta_pct"], ascending=[True, True, False]).reset_index(drop=True)


def run_pca(counts: pd.DataFrame, metadata: pd.DataFrame, outdir: Path, top_motifs_n: int, pca_mod) -> None:
    """PCA on the most abundant motifs (StandardScaler on raw frequencies), as in cfDNA_BRCA2_4-mer_PCA.py."""
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
    import matplotlib.pyplot as plt

    labels = {GROUP_A: "Subnucleosomal", GROUP_B: "Non-subnucleosomal"}
    colors = {GROUP_A: "#9467bd", GROUP_B: "#1f77b4"}
    top = counts.sum(axis=0).sort_values(ascending=False).head(top_motifs_n).index.tolist()
    freq = counts.div(counts.sum(axis=1), axis=0).mul(100.0)[top]
    info = metadata.set_index("sample").loc[freq.index]
    group_arr = info["group"].to_numpy()

    pca = PCA()
    scores = pca.fit_transform(StandardScaler().fit_transform(freq.to_numpy(dtype=float)))
    var = pca.explained_variance_ratio_
    cum = np.cumsum(var)
    n_pc = scores.shape[1]
    motif_names = freq.columns.to_numpy()
    print(f"[pca] {freq.shape[0]} samples x {freq.shape[1]} motifs; PC1 {var[0]:.1%}, PC2 {var[1]:.1%}")

    def scatter(ax, x, y, size=100, annotate=False):
        for g in (GROUP_A, GROUP_B):
            m = group_arr == g
            ax.scatter(scores[m, x], scores[m, y], c=[colors[g]], s=size, alpha=0.8, edgecolors="black",
                       linewidth=0.8, label=f"{labels[g]} (n={int(m.sum())})", zorder=3)
        # thin grey lines join the two fractions of the same patient
        for b in info["barcode"].unique():
            idx = np.where(info["barcode"].to_numpy() == b)[0]
            ax.plot(scores[idx, x], scores[idx, y], color="grey", lw=0.8, alpha=0.6, zorder=2)
        for g in (GROUP_A, GROUP_B):
            m = group_arr == g
            pca_mod.draw_group_circle(ax, scores[m, x], scores[m, y], colors[g])
        if annotate:
            for i, b in enumerate(info["barcode"]):
                ax.annotate(b.replace("cor_barcode", "P"), (scores[i, x], scores[i, y]), xytext=(5, 5),
                            textcoords="offset points", fontsize=8, alpha=0.7)
        ax.set_xlabel(f"PC{x + 1} ({var[x]:.1%} variance)", fontweight="bold")
        ax.set_ylabel(f"PC{y + 1} ({var[y]:.1%} variance)", fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig, axs = plt.subplots(2, 4, figsize=(20, 12))
    k = min(10, len(var))
    axs[0, 0].plot(range(1, k + 1), var[:k], "bo-", lw=2, ms=8)
    axs[0, 0].set(xlabel="Principal Component", ylabel="Explained Variance Ratio", title="Scree Plot")
    axs[0, 1].plot(range(1, k + 1), cum[:k], "ro-", lw=2, ms=8)
    axs[0, 1].axhline(0.8, color="gray", ls="--", alpha=0.7, label="80% variance")
    axs[0, 1].set(xlabel="Principal Component", ylabel="Cumulative Variance Ratio", title="Cumulative Variance Explained")
    axs[0, 1].legend()
    for a in (axs[0, 0], axs[0, 1]):
        a.grid(True, alpha=0.3)
    panels = [(axs[0, 2], 0, 1), (axs[0, 3], 0, 2), (axs[1, 0], 1, 2)]
    for ax, x, y in panels:
        if y < n_pc:
            scatter(ax, x, y)
            ax.set_title(f"PCA: PC{x + 1} vs PC{y + 1}", fontweight="bold")
        else:
            ax.text(0.5, 0.5, "PC3 unavailable", ha="center", va="center")
            ax.axis("off")
    for ax, pc, color in ((axs[1, 1], 0, "steelblue"), (axs[1, 2], 1, "darkgreen")):
        load = pca.components_[pc]
        idx = np.argsort(np.abs(load))[-10:]
        ax.barh(range(len(idx)), load[idx], color=color)
        ax.set_yticks(range(len(idx)))
        ax.set_yticklabels([motif_names[i] for i in idx])
        ax.set(xlabel=f"PC{pc + 1} Loading", title=f"Top 10 Motifs for PC{pc + 1}")
        ax.grid(True, alpha=0.3)
    ax = axs[1, 3]
    scatter(ax, 0, 1, size=80)
    l1, l2 = pca.components_[0], pca.components_[1]
    arrow = 0.8 * np.abs(scores[:, :2]).max() / max(np.abs(l1).max(), np.abs(l2).max())
    for i in np.argsort(np.abs(l1) + np.abs(l2))[-8:]:
        ax.arrow(0, 0, l1[i] * arrow, l2[i] * arrow, head_width=0.2, head_length=0.3, fc="black", ec="black", alpha=0.7, zorder=4)
        ax.text(l1[i] * arrow * 1.1, l2[i] * arrow * 1.1, motif_names[i], fontsize=9, ha="center", va="center")
    ax.set_title("PCA Biplot", fontweight="bold")
    fig.tight_layout()
    fig.savefig(outdir / "4mer_PCA_comprehensive_analysis.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 8))
    scatter(ax, 0, 1, size=150, annotate=True)
    ax.set_title("PCA of 4-mer Motif Frequencies (subnucleosomal vs non-subnucleosomal)",
                 fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(outdir / "4mer_PCA_detailed_scatter.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    plot_all_motif_loadings(counts, outdir)

    sil = silhouette_score(scores[:, :2], (group_arr == GROUP_B).astype(int))
    print(f"[pca] Silhouette score (PC1+PC2): {sil:.3f}")

    n_save = min(5, n_pc)
    cols = [f"PC{i + 1}" for i in range(n_save)]
    out = pd.DataFrame(scores[:, :n_save], columns=cols, index=freq.index)
    out["group"] = group_arr
    out["barcode"] = info["barcode"].to_numpy()
    out.to_csv(outdir / "4mer_PCA_scores.csv")
    pd.DataFrame(pca.components_[:n_save].T, columns=cols, index=freq.columns).to_csv(outdir / "4mer_PCA_loadings.csv")
    pd.DataFrame({"PC": range(1, len(var) + 1), "explained_variance_ratio": var, "cumulative": cum}).to_csv(
        outdir / "4mer_PCA_explained_variance.csv", index=False)


def plot_all_motif_loadings(counts: pd.DataFrame, outdir: Path) -> None:
    """Plot PC1/PC2 motif loadings for an all-motif, two-fraction PCA."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    import matplotlib.pyplot as plt

    frequencies = counts.div(counts.sum(axis=1), axis=0).mul(100.0)
    scaled = StandardScaler().fit_transform(frequencies.to_numpy(dtype=float))
    pca = PCA(n_components=min(2, scaled.shape[0], scaled.shape[1])).fit(scaled)
    if pca.n_components_ < 2:
        raise ValueError("At least two PCA components are required to plot PC loadings")

    loadings = pca.components_[:2].T
    motifs = frequencies.columns.astype(str)
    first_bases = motifs.str[0]
    base_colors = {"A": "#4C78A8", "C": "#F58518", "G": "#54A24B", "T": "#E45756"}

    fig, ax = plt.subplots(figsize=(5.8, 5.2), facecolor="white")
    for base in ("A", "C", "G", "T"):
        mask = first_bases == base
        ax.scatter(
            loadings[mask, 0],
            loadings[mask, 1],
            s=28,
            color=base_colors[base],
            alpha=0.78,
            edgecolors="white",
            linewidths=0.4,
            label=base,
        )

    ax.axhline(0, color="#9a9a9a", linewidth=0.8, zorder=0)
    ax.axvline(0, color="#9a9a9a", linewidth=0.8, zorder=0)
    ax.grid(True, color="#d9d9d9", linewidth=0.55, alpha=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("PC1 Loading", fontsize=10, fontweight="bold")
    ax.set_ylabel("PC2 Loading", fontsize=10, fontweight="bold")
    ax.tick_params(labelsize=8)
    ax.set_title(
        "PC loadings: Subnucleosomal vs Non-subnucleosomal\n(colored by first base)",
        loc="left",
        fontsize=11,
        fontweight="bold",
        pad=8,
    )
    ax.legend(
        title="First base",
        loc="upper left",
        frameon=False,
        fontsize=8,
        title_fontsize=8,
        borderaxespad=0.7,
    )
    for spine in ax.spines.values():
        spine.set_color("#777777")
        spine.set_linewidth(0.8)
    fig.tight_layout()
    fig.savefig(outdir / "4mer_PCA_all_motif_loadings.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    loadings_df = pd.DataFrame(
        loadings,
        index=motifs,
        columns=["PC1_loading", "PC2_loading"],
    )
    loadings_df["first_base"] = first_bases.to_numpy()
    loadings_df.to_csv(outdir / "4mer_PCA_all_motif_loadings.csv")
    pd.DataFrame(
        {
            "PC": (1, 2),
            "explained_variance_ratio": pca.explained_variance_ratio_[:2],
        }
    ).to_csv(outdir / "4mer_PCA_all_motif_explained_variance.csv", index=False)


def main() -> None:
    args = parse_args()
    mod = load_reference_module(Path(args.reference_script))
    mod.GROUP_DISPLAY_LABELS.update({GROUP_A: "Subnucleosomal", GROUP_B: "Non-subnucleosomal"})

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    motifs = mod.canonical_motifs()
    prefix = args.prefix.lower()

    sub = collect(Path(args.sub_dir), ".motif.csv", "sub_" if prefix == "cor" else "", GROUP_A, motifs)
    non_sub = collect(
        Path(args.non_sub_dir),
        ".motif.csv",
        f"non_sub_{prefix}",
        GROUP_B,
        motifs,
    )
    sub = {name: values for name, values in sub.items() if name.startswith(f"{prefix}_")}
    if not sub:
        raise FileNotFoundError(f"No {prefix}* subnucleosomal samples could be identified in {args.sub_dir}")
    if set(sub) != set(non_sub):
        raise ValueError(
            "Sample mismatch. "
            f"sub-only: {sorted(set(sub) - set(non_sub))}, "
            f"non-sub-only: {sorted(set(non_sub) - set(sub))}"
        )
    barcodes = sorted(sub)
    print(f"[main] {len(barcodes)} {prefix}* samples in both datasets: {barcodes}")

    sample_a = [f"{GROUP_A}_{b}" for b in barcodes]
    sample_b = [f"{GROUP_B}_{b}" for b in barcodes]
    counts = pd.DataFrame(
        {
            **{f"{GROUP_A}_{b}": sub[b] for b in barcodes},
            **{f"{GROUP_B}_{b}": non_sub[b] for b in barcodes},
        }
    ).T
    counts = counts.loc[sample_a + sample_b, motifs]
    metadata = pd.DataFrame(
        {"sample": sample_a + sample_b, "group": [GROUP_A] * len(sample_a) + [GROUP_B] * len(sample_b),
         "barcode": barcodes + barcodes}
    )

    cache = Path(args.expected_freqs)
    expected = mod.build_expected_frequencies(Path(args.reference), cache if cache.exists() else outdir / "hg38_expected_4mer_frequencies.csv")

    normalized = mod.normalize_by_expected(counts, expected)
    clr = mod.clr_transform(normalized)
    group_order = [GROUP_A, GROUP_B]
    title_suffix = "Subnucleosomal, Non-subnucleosomal"

    print(f"[main] PERMANOVA + PERMDISP ({args.permutations:,} permutations) ...")
    pairwise = mod.pairwise_permanova_and_motif_counts(
        normalized=normalized, clr_matrix=clr, metadata=metadata, group_order=group_order,
        permutations=args.permutations, seed=args.random_seed,
    )
    base_cols = ["comparison", "group_a", "group_b", "n_group_a", "n_group_b", "pseudo_f", "p_value",
                 "p_value_adjusted", "permdisp_f", "permdisp_p_value", "r2", "motifs_fdr_lt_0_05",
                 "motifs_fdr_lt_0_10", "motifs_fdr_lt_0_20", "motifs_fdr_lt_0_50", "total_motifs",
                 "df_between", "df_within"]
    dist_cols = sorted(c for c in pairwise.columns if c.startswith("permdisp_mean_dist_"))
    pairwise = pairwise[base_cols[:10] + dist_cols + base_cols[10:]].copy()
    pairwise_summary = mod.build_pairwise_permanova_permdisp_summary(pairwise)

    print("[main] Motif-level permutation tests ...")
    results = motif_results(mod, normalized, sample_a, sample_b, args.permutations, args.random_seed)
    top_motifs = results.head(25)

    # Per-patient signed deltas (sub - non-sub), descriptive
    per_sample = pd.DataFrame(
        normalized.loc[sample_a].to_numpy() - normalized.loc[sample_b].to_numpy(),
        index=barcodes, columns=motifs,
    ).T
    per_sample.index.name = "motif"
    per_sample["mean_delta_pct"] = per_sample.mean(axis=1)

    heatmap = mod.build_driver_heatmap_table(results, focus_group=GROUP_A, top_n=40)
    q_table = mod.build_signed_qvalue_table(heatmap, results, max_motifs=24)
    p_table = mod.build_signed_pvalue_table(heatmap, results, max_motifs=24)

    metadata.to_csv(outdir / "sample_group_mapping.csv", index=False)
    normalized.to_csv(outdir / "normalized_motif_matrix_pct.csv")
    pairwise.to_csv(outdir / "pairwise_permanova_results.csv", index=False)
    pairwise_summary.to_csv(outdir / "pairwise_permanova_permdisp_summary.csv", index=False)
    results.to_csv(outdir / "pairwise_motif_results.csv", index=False)
    top_motifs.to_csv(outdir / "pairwise_motif_top25.csv", index=False)
    per_sample.to_csv(outdir / "per_sample_signed_deltas_sub_minus_non_sub.csv")
    heatmap.to_csv(outdir / "pairwise_motif_driver_heatmap_table.csv", index=False)
    q_table.to_csv(outdir / "pairwise_motif_top24_signed_qvalues.csv", index=False)
    p_table.to_csv(outdir / "pairwise_motif_top24_signed_pvalues.csv", index=False)

    mod.plot_table(pairwise, outdir / "pairwise_permanova_results.png", title_suffix=title_suffix)
    mod.write_table_html(pairwise, outdir / "pairwise_permanova_results.html", title_suffix=title_suffix)
    mod.plot_pairwise_permanova_permdisp_summary(pairwise_summary, outdir / "pairwise_permanova_permdisp_summary.png", title_suffix=title_suffix)
    mod.write_pairwise_permanova_permdisp_summary_html(pairwise_summary, outdir / "pairwise_permanova_permdisp_summary.html", title_suffix=title_suffix)
    mod.plot_driver_heatmap(heatmap, outdir / "pairwise_motif_driver_heatmap.png")
    mod.plot_driver_heatmap_horizontal(heatmap, outdir / "pairwise_motif_driver_heatmap_horizontal_top24.png", max_motifs=24)
    mod.plot_table_and_driver_heatmap(pairwise, heatmap, outdir / "pairwise_permanova_results_with_driver_heatmap.png",
                                      title_suffix=title_suffix, max_motifs=24)
    mod.plot_signed_qvalue_table(q_table, outdir / "pairwise_motif_top24_signed_qvalues.png", title_suffix=title_suffix)
    mod.plot_signed_pvalue_table(p_table, outdir / "pairwise_motif_top24_signed_pvalues.png", title_suffix=title_suffix)

    print("[main] PCA on the most abundant motifs ...")
    run_pca(counts, metadata, outdir, args.top_motifs, load_reference_module(Path(args.pca_script)))

    payload = {
        "samples": barcodes,
        "delta_definition": "subnucleosomal - non-subnucleosomal (percentage points)",
        "pairwise_permanova_results": pairwise.to_dict(orient="records"),
        "pairwise_motif_top25": top_motifs.to_dict(orient="records"),
    }
    (outdir / "pairwise_permanova_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(pairwise[["comparison", "n_group_a", "n_group_b", "pseudo_f", "p_value", "r2", "permdisp_p_value"]].to_string(index=False))
    print(f"[main] Done. Results in {outdir}")


if __name__ == "__main__":
    main()
