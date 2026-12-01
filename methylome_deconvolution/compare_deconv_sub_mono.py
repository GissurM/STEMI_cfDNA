import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = r"C:\Users\gissu\meth_atlas"


def load(path, prefix):
    d = pd.read_csv(path, index_col=0) * 100
    cols = sorted(c for c in d if c.startswith(prefix + "cor_"))
    d = d[cols]
    d.columns = [c[-2:] for c in cols]  # barcode number
    return d


sub = load(rf"{D}\sub_methatlas_combined_450k_deconv_output.csv", "sub_")
non = load(rf"{D}\non_subnucleosomal_methatlas_combined_450k_deconv_output.csv", "non_sub_")
assert list(sub.columns) == list(non.columns) and len(sub.columns) == 5
samples = list(sub.columns)
non = non.loc[sub.index]

mean_all = pd.concat([sub, non], axis=1).mean(axis=1).sort_values(ascending=False)
order = mean_all.index.tolist()
top6 = [
    "Monocytes EPIC",
    "Erythrocyte progenitors",
    "Left atrium",
    "Neutrophils EPIC",
    "Adipocytes",
    "Hepatocytes",
]
assert all(cell in sub.index for cell in top6)
colors = list(plt.cm.tab20.colors) + list(plt.cm.Set3.colors) + list(plt.cm.Dark2.colors)
cmap = {c: colors[i] for i, c in enumerate(order)}
SUB_C, NON_C = "#9467bd", "#ff7f0e"


def stack(ax, x, s, w=0.7):
    bottom = 0
    for c in order:
        if s[c] > 0:
            ax.bar(x, s[c], w, bottom=bottom, color=cmap[c], edgecolor="white", linewidth=0.3)
            bottom += s[c]


def bar_panel(ax, i, first):
    s = samples[i]
    stack(ax, 0, sub[s]); stack(ax, 1, non[s])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Subnuc.", "Non-subnuc."], fontsize=8)
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 100)
    ax.set_xlabel(f"Patient {i + 1}", fontsize=11, labelpad=8)
    ax.spines[["top", "right"]].set_visible(False)
    if first:
        ax.set_ylabel("STEMI cfDNA cell-of-origin (%)")
    else:
        ax.set_yticklabels([]); ax.tick_params(left=False)


def legend(fig, y=0.9):
    present = [c for c in order if max(sub.loc[c].max(), non.loc[c].max()) > 0]
    hs = [plt.Rectangle((0, 0), 1, 1, color=cmap[c]) for c in present]
    fig.legend(hs, present, loc="lower center", ncol=7, fontsize=10, frameon=False, bbox_to_anchor=(0.5, y))


N_PERM = 100_000


def perm_p(a, b, seed=0):
    """Two-sided unpaired permutation test on the difference of means (label shuffling)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    pooled = np.concatenate([a, b])
    obs = abs(a.mean() - b.mean())
    sh = pooled[np.argsort(rng.random((N_PERM, len(pooled))), axis=1)]
    perm = np.abs(sh[:, :len(a)].mean(axis=1) - sh[:, len(a):].mean(axis=1))
    return (np.sum(perm >= obs - 1e-12) + 1) / (N_PERM + 1)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def add_stats(ax, a, b):
    top = max(np.max(a), np.max(b))
    step = (top if top > 0 else 1) * 0.1
    y = top + step * 0.6
    p = perm_p(a, b)
    ax.plot([0, 0, 1, 1], [y, y + step * 0.3, y + step * 0.3, y], color="black", lw=1, clip_on=False)
    ax.text(0.5, y + step * 0.3, f"{stars(p)}\np={p:.3f}", ha="center", va="bottom",
            fontsize=7, clip_on=False, linespacing=1.0)
    ax.set_ylim(0, y + step * 2.0)
    ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= top + step])


def dot_panel(ax, cell, first):
    for s in samples:
        ax.plot([0, 1], [sub.loc[cell, s], non.loc[cell, s]], "-", color="grey", lw=1, zorder=1)
    ax.scatter(np.zeros(5), sub.loc[cell], color=SUB_C, s=30, zorder=2, label="Subnucleosomal")
    ax.scatter(np.ones(5), non.loc[cell], color=NON_C, s=30, zorder=2, label="Non-subnucleosomal")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Subnuc.", "Non-subnuc."], fontsize=8)
    ax.set_xlim(-0.5, 1.5); ax.set_ylim(bottom=0)
    add_stats(ax, sub.loc[cell].to_numpy(), non.loc[cell].to_numpy())
    ax.set_title(cell, fontsize=10)
    ax.set_ylabel("cfDNA (%)" if first else "")
    ax.spines[["top", "right"]].set_visible(False)


def label_combined_panels(axs):
    for ax, label in [(axs[0, 0], "A")] + list(zip(axs[1], "BCDEFG")):
        ax.text(-0.16, 1.06, label, transform=ax.transAxes,
                fontsize=20, ha="left", va="bottom", clip_on=False)


for i in range(5):
    fig, ax = plt.subplots(figsize=(2.6, 5))
    bar_panel(ax, i, True)
    legend(fig, 0.9)
    fig.savefig(rf"{D}\subnuc_stacked_patient{i + 1}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

fig, axs = plt.subplots(1, 5, figsize=(12.5, 5.5))
for i, ax in enumerate(axs):
    bar_panel(ax, i, i == 0)
legend(fig, 0.9)
fig.savefig(rf"{D}\subnuc_stacked_grouped.png", dpi=200, bbox_inches="tight")
plt.close(fig)

fig, axs = plt.subplots(2, 3, figsize=(11, 8))
for i, (ax, cell) in enumerate(zip(axs.flat, top6)):
    dot_panel(ax, cell, i % 3 == 0)
h, l = axs.flat[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, fontsize=13, frameon=False, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout()
fig.savefig(rf"{D}\subnuc_dotplots_top6.png", dpi=200, bbox_inches="tight")
plt.close(fig)

fig, axs = plt.subplots(2, 6, figsize=(19, 9.5), gridspec_kw={"hspace": 0.45})
for i in range(6):
    if i < 5:
        bar_panel(axs[0, i], i, i == 0)
    else:
        axs[0, i].axis("off")
    dot_panel(axs[1, i], top6[i], i == 0)
label_combined_panels(axs)
legend(fig, 0.9)
fig.savefig(rf"{D}\subnuc_combined_figure.png", dpi=200, bbox_inches="tight")
print("top6:", top6)
