import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

D = r"C:\Users\gissu\meth_atlas"
df = pd.read_csv(rf"{D}\seperate_methatlas_combined_450k_deconv_output.csv", index_col=0) * 100
cor = sorted(c for c in df if c.startswith("cor"))
rec = sorted(c for c in df if c.startswith("rec"))
con = [c for c in df if c.startswith("con")]
assert len(cor) == len(rec) == 5
pairs = list(zip(cor, rec))  # cor01<->rec06, ...

order = df.mean(axis=1).sort_values(ascending=False).index.tolist()
colors = list(plt.cm.tab20.colors) + list(plt.cm.Set3.colors) + list(plt.cm.Dark2.colors)
cmap = {c: colors[i] for i, c in enumerate(order)}
ctrl_mean = df[con].mean(axis=1)
top6 = df.mean(axis=1).sort_values(ascending=False).index[:6].tolist()
combined_cells = [
    "Neutrophils EPIC",
    "Monocytes EPIC",
    "Adipocytes",
    "Left atrium",
    "Erythrocyte progenitors",
    "Hepatocytes",
]


def stack(ax, x, s, w=0.7):
    bottom = 0
    for c in order:
        v = s[c]
        if v > 0:
            ax.bar(x, v, w, bottom=bottom, color=cmap[c], edgecolor="white", linewidth=0.3)
            bottom += v


def style_bar(ax, first):
    ax.set_ylim(0, 100)
    ax.spines[["top", "right"]].set_visible(False)
    if first:
        ax.set_ylabel("cfDNA cell-of-origin (%)")
    else:
        ax.set_yticklabels([])
        ax.tick_params(left=False)


def bar_panel(ax, i, first):
    if i < 5:
        c, r = pairs[i]
        stack(ax, 0, df[c]); stack(ax, 1, df[r])
        ax.set_xticks([0, 1]); ax.set_xticklabels(["STEMI", "Recov."], fontsize=8)
        ax.set_xlim(-0.6, 1.6)
        ax.set_xlabel(f"Patient {i + 1}", fontsize=11, labelpad=8)
    else:
        stack(ax, 0, ctrl_mean, 0.5)
        ax.set_xticks([0]); ax.set_xticklabels(["Control\n(mean)"], fontsize=8)
        ax.set_xlim(-0.6, 0.6)
        ax.set_xlabel(f"Controls (n={len(con)})", fontsize=11, labelpad=8)
    style_bar(ax, first)


def legend(fig, y=0.9):
    present = [c for c in order if df.loc[c].max() > 0]
    hs = [plt.Rectangle((0, 0), 1, 1, color=cmap[c]) for c in present]
    fig.legend(hs, present, loc="lower center", ncol=7, fontsize=10, frameon=False, bbox_to_anchor=(0.5, y))


N_PERM = 100_000


def perm_p(a, b, paired, seed=0):
    """Two-sided permutation test on the difference of means."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    if paired:  # random sign flips of within-pair differences
        diff = a - b
        obs = abs(diff.mean())
        signs = rng.choice([-1.0, 1.0], size=(N_PERM, len(diff)))
        perm = np.abs((signs * diff).mean(axis=1))
    else:  # random reassignment of group labels
        pooled = np.concatenate([a, b])
        obs = abs(a.mean() - b.mean())
        idx = np.argsort(rng.random((N_PERM, len(pooled))), axis=1)
        sh = pooled[idx]
        perm = np.abs(sh[:, :len(a)].mean(axis=1) - sh[:, len(a):].mean(axis=1))
    return (np.sum(perm >= obs - 1e-12) + 1) / (N_PERM + 1)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def add_stats(ax, groups):
    """Brackets above the dots; all comparisons use unpaired label-shuffling permutation tests."""
    #the original paired tests were [(0, 1, True), (1, 2, False), (0, 2, False)]
    tests = [(0, 1, True), (1, 2, False), (0, 2, False)]
    top = max(np.max(g) for g in groups)
    step = (top if top > 0 else 1) * 0.1
    y = top + step * 0.6
    for x1, x2, paired in tests:
        p = perm_p(groups[x1], groups[x2], paired)
        ax.plot([x1, x1, x2, x2], [y, y + step * 0.3, y + step * 0.3, y], color="black", lw=1, clip_on=False)
        ax.text((x1 + x2) / 2, y + step * 0.3, f"{stars(p)}\np={p:.3f}", ha="center", va="bottom",
                fontsize=7, clip_on=False, linespacing=1.0)
        y += step * 2.0
    ax.set_ylim(0, y)
    ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= top + step])


def dot_panel(ax, cell, first, d=None, unit="cfDNA (%)"):
    d = df if d is None else d
    rng = np.random.default_rng(0)
    for i, (c, r) in enumerate(pairs):
        ax.plot([0, 1], [d.loc[cell, c], d.loc[cell, r]], "-", color="grey", lw=1, zorder=1)
    ax.scatter(np.zeros(5), [d.loc[cell, c] for c, _ in pairs], color="#d62728", s=30, zorder=2, label="STEMI")
    ax.scatter(np.ones(5), [d.loc[cell, r] for _, r in pairs], color="#1f77b4", s=30, zorder=2, label="Recovery")
    ax.scatter(2 + rng.uniform(-.12, .12, len(con)), d.loc[cell, con], color="#2ca02c", s=30, zorder=2, label="Control")
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["STEMI", "Recov.", "Control"], fontsize=8)
    ax.set_xlim(-0.5, 2.5)
    ax.set_title(cell, fontsize=10)
    ax.set_ylim(bottom=0)
    add_stats(ax, [d.loc[cell, [c for c, _ in pairs]], d.loc[cell, [r for _, r in pairs]], d.loc[cell, con]])
    ax.set_ylabel(unit if first else "")
    ax.spines[["top", "right"]].set_visible(False)


def label_combined_panels(axs):
    for ax, label in [(axs[0, 0], "A")] + list(zip(axs[1], "BCDEFG")):
        ax.text(-0.16, 1.06, label, transform=ax.transAxes,
                fontsize=20, ha="left", va="bottom", clip_on=False)


# Individual patient plots + control
for i in range(6):
    fig, ax = plt.subplots(figsize=(2.6, 5))
    bar_panel(ax, i, True)
    name = f"patient{i + 1}" if i < 5 else "control_mean"
    legend(fig, 0.9)
    fig.savefig(rf"{D}\stacked_{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

# Grouped stacked-bar row
fig, axs = plt.subplots(1, 6, figsize=(15, 5.5))
for i, ax in enumerate(axs):
    bar_panel(ax, i, i == 0)
legend(fig, 0.9)
fig.savefig(rf"{D}\stacked_grouped.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# Dot plots (top 6)
fig, axs = plt.subplots(2, 3, figsize=(11, 8))
for i, (ax, cell) in enumerate(zip(axs.flat, top6)):
    dot_panel(ax, cell, i % 3 == 0)
h, l = axs.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=13, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
fig.savefig(rf"{D}\dotplots_top6.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# Combined: row 1 stacked bars, row 2 top-6 dot plots
fig, axs = plt.subplots(2, 6, figsize=(19, 9.5), gridspec_kw={"hspace": 0.45})
for i in range(6):
    bar_panel(axs[0, i], i, i == 0)
    dot_panel(axs[1, i], combined_cells[i], i == 0)
label_combined_panels(axs)
legend(fig, 0.9)
fig.savefig(rf"{D}\combined_figure.png", dpi=200, bbox_inches="tight")
# Concentration (ng/ml) = fraction * total cfDNA concentration
q = pd.read_csv(r"D:\coronary_cfDNA\cfDNA_detailed_size_analysis\qubit_cfDNA_concentrations.csv", index_col=0)["concentration_ng_ml"]
conc = df / 100 * q.reindex(df.columns)
assert not conc.isna().any().any()
conc.to_csv(rf"{D}\estimated_cfDNA_conc_ng_ml.csv")


def conc_label(cell):
    return f"Estimated {cell} derived cfDNA (ng/ml)"


fig, axs = plt.subplots(2, 3, figsize=(11, 8))
for i, (ax, cell) in enumerate(zip(axs.flat, top6)):
    dot_panel(ax, cell, True, conc, conc_label(cell))
    ax.set_ylabel(conc_label(cell), fontsize=8)
h, l = axs.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=3, fontsize=13, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
fig.savefig(rf"{D}\dotplots_top6_conc.png", dpi=200, bbox_inches="tight")
plt.close(fig)

fig, axs = plt.subplots(2, 6, figsize=(19, 9.5), gridspec_kw={"hspace": 0.45, "wspace": 0.5})
for i in range(6):
    bar_panel(axs[0, i], i, i == 0)
    dot_panel(axs[1, i], combined_cells[i], True, conc, conc_label(combined_cells[i]))
    axs[1, i].set_ylabel(conc_label(combined_cells[i]), fontsize=7)
label_combined_panels(axs)
legend(fig, 0.9)
fig.savefig(rf"{D}\combined_figure_conc.png", dpi=200, bbox_inches="tight")
print("top6:", top6)
