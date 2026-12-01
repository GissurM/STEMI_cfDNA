#!/usr/bin/env python3
"""
Universal group-wise cfDNA size analysis from detailed 5 bp bin files.

This script restores the original cfDNA_group_ks_mwu_analysis-style outputs while
keeping universal group assignment (metadata/group-column/inference):
1) KS-based line plot of group-average size distributions.
2) Boxplots for percent cfDNA and mean fragment size by fragment class.
3) BH-adjusted q-value variants of the KS and fragment-class comparison plots.
4) CSV summaries for KS and pairwise MWU tests and a PNG table of percent-cfDNA p-values.
5) Group-level fragment-size summaries overall and by fragment class.

The fragment-size summary uses all bins in the selected count tables, not the
KS plot's size limits. Sample-mean statistics weight samples equally; pooled
statistics weight fragments equally and use the recorded bin labels as sizes.
Pooled standard deviation is population SD; sample-mean SD uses n - 1.
Pooled quartiles use linear interpolation between ordered fragment bin labels.
Overall rows combine the available input classes for each sample; the
incomplete-input count identifies samples missing one or more input tables.
"""

import argparse
import glob
import os
import re
import shutil
import tempfile
import time
import warnings
from itertools import combinations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp, mannwhitneyu

# ============================================================================
# USER SETTINGS
# ============================================================================
DATA_DIRECTORY = "/mnt/d/coronary_cfDNA/cfDNA_detailed_size_analysis"
OUTPUT_DIRECTORY = "/mnt/d/coronary_cfDNA/coronary_cfDNA/Fragment_size_graphs"
INPUT_FRAGMENT_TYPES = ["mononucleosomal", "dinucleosomal", "trinucleosomal", "hmw"]
ANALYSIS_FRAGMENT_TYPES = ["subnucleosomal", "mononucleosomal", "dinucleosomal", "trinucleosomal", "hmw"]
FILE_SEARCH_PATTERNS = ["**/{fragment_type}_{suffix}", "**/*{fragment_type}*{suffix}"]

DEFAULT_SAMPLE_METADATA_CSV = None
DEFAULT_METADATA_SAMPLE_COL = "sample"
DEFAULT_METADATA_GROUP_COL = "group"

GROUP_COLUMN_CANDIDATES = ["group", "condition", "cohort", "class", "label"]
SAMPLE_NAME_COLUMN_CANDIDATES = ["bam_file", "sample", "sample_name", "filename", "file", "id"]
GROUP_RULES = [
    # {"label": "brca2", "pattern": r"^brca2[-_]"},
    # {"label": "control", "pattern": r"^(ctrl|control)[-_]"},
    {"label": "stemi", "pattern": r"^cor_.*barcode[_-]?(0[1-5])\b"},
    {"label": "recovery", "pattern": r"^rec_.*barcode[_-]?(0[6-9]|10)\b"},
    {"label": "control", "pattern": r"^con_.*barcode[_-]?(1[1-5])\b"},
]
GROUP_ORDER = ["brca2", "ctrl", "stemi", "recovery", "control", "unknown"]
GROUP_COLOR_MAP = {
    # "brca2": "#d62728",
    # "ctrl": "#1f77b4",
    "stemi": "#d62728",
    "recovery": "#1f77b4",
    "control": "#0C9B30",
    "unknown": "#7f7f7f",
}
DROP_UNKNOWN_GROUP = False
SIZE_MIN = 25
SIZE_MAX = 1000
SUBNUC_CUTOFF_BP = 120
# Distinct colors cycled per KS peak label/arrow, independent of group colors.
PEAK_LABEL_COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]
# ============================================================================


def normalize_runtime_path(path_str: str) -> str:
    path_str = str(path_str)
    if os.name == "nt" and path_str.startswith("/mnt/"):
        parts = path_str.split("/")
        if len(parts) >= 4 and len(parts[2]) == 1:
            drive = parts[2].upper() + ":"
            tail = parts[3:]
            return os.path.join(drive + os.sep, *tail)
    if os.name != "nt" and re.match(r"^[A-Za-z]:[\\/]", path_str):
        drive = path_str[0].lower()
        rest = path_str[2:].replace("\\", "/").lstrip("/")
        return f"/mnt/{drive}/{rest}"
    return path_str


def parse_args():
    parser = argparse.ArgumentParser(
        description="Universal KS + MWU cfDNA group comparison from size-bin tables"
    )
    parser.add_argument("--data-dir", default=DATA_DIRECTORY)
    parser.add_argument("--output-dir", default=OUTPUT_DIRECTORY)
    parser.add_argument("--fragments", default=",".join(INPUT_FRAGMENT_TYPES))
    parser.add_argument("--drop-unknown", action="store_true", default=DROP_UNKNOWN_GROUP)
    parser.add_argument("--size-min", type=int, default=SIZE_MIN)
    parser.add_argument("--size-max", type=int, default=SIZE_MAX)
    parser.add_argument("--subnuc-cutoff-bp", type=int, default=SUBNUC_CUTOFF_BP)
    parser.add_argument("--sample-metadata-csv", default=DEFAULT_SAMPLE_METADATA_CSV)
    parser.add_argument("--metadata-sample-col", default=DEFAULT_METADATA_SAMPLE_COL)
    parser.add_argument("--metadata-group-col", default=DEFAULT_METADATA_GROUP_COL)
    return parser.parse_args()


def ensure_output_directory(path):
    os.makedirs(path, exist_ok=True)


def save_figure(fig, out_path, retries=3):
    # Render to local disk first: direct writes to /mnt/<drive> can fail with EIO on large PNGs.
    ext = os.path.splitext(out_path)[1] or ".png"
    fd, tmp_path = tempfile.mkstemp(suffix=ext)
    os.close(fd)
    try:
        fig.savefig(tmp_path, dpi=300, bbox_inches="tight")
        for attempt in range(retries):
            try:
                shutil.copyfile(tmp_path, out_path)
                return
            except OSError:
                if attempt == retries - 1:
                    raise
                time.sleep(2)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def find_matching_file(data_dir, fragment_type, suffix):
    matches = []
    for pattern_template in FILE_SEARCH_PATTERNS:
        pattern = pattern_template.format(fragment_type=fragment_type, suffix=suffix)
        matches.extend(glob.glob(os.path.join(data_dir, pattern), recursive=True))
    matches = sorted(set(matches))
    return matches[0] if matches else None


def get_sample_names(df):
    for col in SAMPLE_NAME_COLUMN_CANDIDATES:
        if col in df.columns:
            return df[col].astype(str).values, col
    return df.index.astype(str).values, "index"


def get_ordered_groups(groups):
    observed = {g for g in groups if pd.notna(g)}
    ordered = [group for group in GROUP_ORDER if group in observed]
    remaining = sorted([group for group in observed if group not in GROUP_ORDER])
    return ordered + remaining


def build_group_color_map(groups):
    color_map = dict(GROUP_COLOR_MAP)
    extras = [g for g in get_ordered_groups(groups) if g not in color_map]
    if extras:
        palette = plt.cm.tab20(np.linspace(0, 1, max(3, len(extras))))
        for idx, group in enumerate(extras):
            rgb = palette[idx % len(palette)][:3]
            color_map[group] = "#%02x%02x%02x" % tuple(int(255 * c) for c in rgb)
    return color_map


def infer_group_from_sample_name(sample_name):
    normalized = os.path.splitext(os.path.basename(str(sample_name)))[0].lower()

    # Handle BRCA2/ctrl cohorts by prefix + barcode/sample-number ranges.
    # brca2: 1-6 and 13-18
    # ctrl: 7-12 and 19-24
    if normalized.startswith(("brca2-", "brca2_")):
        matches = re.findall(r"(?:barcode[_-]?)?(\d{1,2})", normalized)
        if matches:
            num = int(matches[-1])
            if (1 <= num <= 6) or (13 <= num <= 18):
                return "brca2"
        return "brca2"

    if normalized.startswith(("ctrl-", "ctrl_", "control-", "control_")):
        matches = re.findall(r"(?:barcode[_-]?)?(\d{1,2})", normalized)
        if matches:
            num = int(matches[-1])
            if (7 <= num <= 12) or (19 <= num <= 24):
                return "ctrl"
        return "ctrl"

    for rule in GROUP_RULES:
        if re.search(rule["pattern"], normalized):
            return rule["label"]
    return "unknown"


def format_group_label(group: str) -> str:
    if group.lower() == "brca2":
        return "BRCA2-999del5"
    if group.lower() in {"ctrl", "control"}:
        return "control"
    if group.lower() == "stemi":
        return "STEMI"
    return group.capitalize()


def load_group_map(metadata_csv, sample_col, group_col):
    if metadata_csv is None:
        return None
    if not os.path.exists(metadata_csv):
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_csv}")
    meta_df = pd.read_csv(metadata_csv)
    if sample_col not in meta_df.columns or group_col not in meta_df.columns:
        raise ValueError(f"Metadata CSV must contain '{sample_col}' and '{group_col}'")
    out = {}
    for _, row in meta_df[[sample_col, group_col]].dropna().iterrows():
        out[str(row[sample_col]).strip()] = str(row[group_col]).strip().lower()
    return out


def assign_groups(df, sample_names, group_map=None):
    if group_map is not None:
        groups = np.array([group_map.get(str(s).strip(), "unknown") for s in sample_names])
        if len(pd.unique(groups)) > 1:
            return groups, "metadata"

    for col in GROUP_COLUMN_CANDIDATES:
        if col in df.columns:
            groups = df[col].astype(str).str.strip().str.lower().values
            if len(pd.unique(groups)) > 1:
                return groups, f"column:{col}"

    groups = np.array([infer_group_from_sample_name(name) for name in sample_names])
    return groups, "inferred"


def benjamini_hochberg(p_values):
    p = np.asarray(p_values, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order]
    adjusted = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        prev = min(prev, val)
        adjusted[i] = prev
    q = np.empty(n, dtype=float)
    q[order] = np.clip(adjusted, 0.0, 1.0)
    return q


def parse_size_columns(df: pd.DataFrame, fragment_type: str, size_min=None, size_max=None):
    pattern = re.compile(rf"^{re.escape(fragment_type)}_(\d+)bp$")
    col_to_size = {}

    for col in df.columns:
        m = pattern.match(col)
        if not m:
            continue
        size_bp = int(m.group(1))
        if size_min is not None and size_bp < size_min:
            continue
        if size_max is not None and size_bp > size_max:
            continue
        col_to_size[col] = size_bp

    if not col_to_size:
        raise ValueError(f"No size columns found for {fragment_type}")

    ordered_cols = sorted(col_to_size, key=lambda c: col_to_size[c])
    ordered_sizes = np.array([col_to_size[c] for c in ordered_cols], dtype=float)
    return ordered_cols, ordered_sizes


def assign_groups_from_df(df, group_map=None, drop_unknown=False):
    sample_names, sample_source = get_sample_names(df)
    groups, group_source = assign_groups(df, sample_names, group_map=group_map)

    work_df = df.copy()
    work_df["_sample"] = sample_names
    work_df["_group"] = groups

    if drop_unknown:
        work_df = work_df[work_df["_group"] != "unknown"].copy()
        if work_df.empty:
            return None, None, None, None

    unique_groups = [g for g in get_ordered_groups(work_df["_group"].unique()) if pd.notna(g)]
    if len(unique_groups) < 2:
        return None, None, None, None

    return work_df, unique_groups, group_source, sample_source


def load_fragment_tables(data_dir, fragments, suffix, group_map=None, drop_unknown=False):
    tables = {}
    group_source_any = None
    sample_source_any = None

    for fragment_type in fragments:
        file_path = find_matching_file(data_dir, fragment_type, f"size_{suffix}.csv")
        if not file_path:
            raise FileNotFoundError(f"Missing file for {fragment_type}: *size_{suffix}.csv")

        df = pd.read_csv(file_path)
        if df.empty:
            raise ValueError(f"Empty table for {fragment_type}: {file_path}")

        work_df, groups, group_source, sample_source = assign_groups_from_df(
            df,
            group_map=group_map,
            drop_unknown=drop_unknown,
        )
        if work_df is None:
            raise ValueError(f"No usable groups for {fragment_type}: {file_path}")

        work_df = work_df.copy()
        work_df["bam_file"] = work_df["_sample"].astype(str)
        work_df["group"] = work_df["_group"].astype(str)
        tables[fragment_type] = work_df.drop(columns=["_sample", "_group"])
        if group_source_any is None:
            group_source_any = group_source
        if sample_source_any is None:
            sample_source_any = sample_source

    return tables, group_source_any, sample_source_any


def build_distribution_long_for_ks(dist_tables, size_min, size_max):
    parts = []
    for fragment_type, df in dist_tables.items():
        size_cols, size_vals = parse_size_columns(df, fragment_type, size_min=size_min, size_max=size_max)
        sub = df[["bam_file", "group"] + size_cols].copy()
        map_col_size = {col: int(bp) for col, bp in zip(size_cols, size_vals)}
        long_df = sub.melt(
            id_vars=["bam_file", "group"],
            value_vars=size_cols,
            var_name="size_col",
            value_name="percent_cfDNA",
        )
        long_df["size_bp"] = long_df["size_col"].map(map_col_size).astype(int)
        parts.append(long_df.drop(columns=["size_col"]))

    combined = pd.concat(parts, ignore_index=True)
    combined = (
        combined.groupby(["bam_file", "group", "size_bp"], as_index=False)["percent_cfDNA"]
        .sum()
        .sort_values(["group", "bam_file", "size_bp"])
    )
    return combined


def run_ks_test(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ks_stat, p_value = ks_2samp(x, y, alternative="two-sided", mode="exact")

    if any("Exact calculation unsuccessful" in str(w.message) for w in caught):
        ks_stat, p_value = ks_2samp(x, y, alternative="two-sided", mode="asymp")

    if p_value == 0.0:
        p_value = np.finfo(float).tiny
    return ks_stat, p_value


def compute_peak_ks_tests(dist_long, group_order):
    peak_rows = []
    for (bam_file, group), sub in dist_long.groupby(["bam_file", "group"]):
        idx = sub["percent_cfDNA"].idxmax()
        peak_rows.append(
            {
                "bam_file": bam_file,
                "group": group,
                "peak_size_bp": int(sub.loc[idx, "size_bp"]),
                "peak_percent_cfDNA": float(sub.loc[idx, "percent_cfDNA"]),
            }
        )
    peak_df = pd.DataFrame(peak_rows)

    ks_records = []
    for g1, g2 in combinations(group_order, 2):
        x = peak_df.loc[peak_df["group"] == g1, "peak_size_bp"].dropna()
        y = peak_df.loc[peak_df["group"] == g2, "peak_size_bp"].dropna()
        stat, p = run_ks_test(x, y)
        ks_records.append(
            {
                "test": "KS_on_peak_size_distribution",
                "group1": g1,
                "group2": g2,
                "n1": int(len(x)),
                "n2": int(len(y)),
                "statistic": stat,
                "p_value": p,
            }
        )
    return peak_df, pd.DataFrame(ks_records)


def _pick_local_maxima(size_vals, pct_vals, min_peak_bp, top_n, min_sep_bp, min_height_ratio=0.02):
    global_max = float(np.nanmax(pct_vals)) if len(pct_vals) > 0 else 0.0
    height_floor = global_max * min_height_ratio

    candidates = []
    for i in range(1, len(pct_vals) - 1):
        if (
            size_vals[i] >= min_peak_bp
            and pct_vals[i] > pct_vals[i - 1]
            and pct_vals[i] >= pct_vals[i + 1]
            and pct_vals[i] >= height_floor
        ):
            candidates.append((int(size_vals[i]), float(pct_vals[i])))

    if not candidates and len(pct_vals) > 0:
        valid_idx = [i for i in range(len(pct_vals)) if size_vals[i] >= min_peak_bp]
        if not valid_idx:
            valid_idx = list(range(len(pct_vals)))
        top_idx = [valid_idx[i] for i in np.argsort(pct_vals[valid_idx])[-max(1, top_n):]]
        candidates = [(int(size_vals[i]), float(pct_vals[i])) for i in top_idx]

    candidates = sorted(candidates, key=lambda t: t[1], reverse=True)
    selected = []
    for size_bp, pct in candidates:
        if all(abs(size_bp - s) >= min_sep_bp for s, _ in selected):
            selected.append((size_bp, pct))
        if len(selected) >= top_n:
            break
    return selected


def compute_major_peaks(
    dist_long,
    group_order,
    peaks_per_group=5,
    max_total_peaks=5,
    min_sep_bp=70,
    min_peak_bp=25,
    merge_tol_bp=25,
    source_prominence_ratio=0.25,
):
    mean_curve = (
        dist_long.groupby(["group", "size_bp"], as_index=False)["percent_cfDNA"]
        .mean()
        .sort_values(["group", "size_bp"])
    )

    candidates = []
    for group in group_order:
        sub = mean_curve[mean_curve["group"] == group]
        if sub.empty:
            continue

        sizes = sub["size_bp"].to_numpy(dtype=float)
        pcts = sub["percent_cfDNA"].to_numpy(dtype=float)
        global_max = float(np.nanmax(pcts)) if pcts.size else 0.0
        peaks = _pick_local_maxima(
            sizes,
            pcts,
            min_peak_bp=min_peak_bp,
            top_n=peaks_per_group,
            min_sep_bp=min_sep_bp,
        )
        for size_bp, pct in peaks:
            candidates.append(
                {
                    "group": group,
                    "peak_size_bp": int(size_bp),
                    "peak_percent_cfDNA": float(pct),
                }
            )

        # Force-check canonical broad regions so lower-amplitude di/tri humps
        # are preserved when mononucleosomal peaks dominate absolute height.
        window_specs = [
            ("dinuc", 250, 420, max(0.10, 0.015 * global_max)),
            ("trinuc", 430, 650, max(0.06, 0.0075 * global_max)),
        ]
        for _, low_bp, high_bp, min_height in window_specs:
            mask = (sizes >= low_bp) & (sizes <= high_bp)
            if not np.any(mask):
                continue

            window_idx = np.where(mask)[0]
            local_idx = window_idx[int(np.argmax(pcts[window_idx]))]
            local_height = float(pcts[local_idx])
            if local_height < min_height:
                continue

            if 0 < local_idx < (len(pcts) - 1):
                if not (pcts[local_idx] >= pcts[local_idx - 1] and pcts[local_idx] >= pcts[local_idx + 1]):
                    continue

            candidates.append(
                {
                    "group": group,
                    "peak_size_bp": int(sizes[local_idx]),
                    "peak_percent_cfDNA": local_height,
                }
            )

    if not candidates:
        return pd.DataFrame(columns=["peak_id", "peak_size_bp", "peak_percent_cfDNA", "source_groups"])

    clusters = []
    for cand in sorted(candidates, key=lambda r: r["peak_size_bp"]):
        placed = False
        for cluster in clusters:
            if abs(cand["peak_size_bp"] - cluster["center_bp"]) <= merge_tol_bp:
                cluster["members"].append(cand)
                sizes = np.array([m["peak_size_bp"] for m in cluster["members"]], dtype=float)
                weights = np.array([m["peak_percent_cfDNA"] for m in cluster["members"]], dtype=float)
                cluster["center_bp"] = float(np.average(sizes, weights=weights))
                cluster["max_pct"] = max(cluster["max_pct"], cand["peak_percent_cfDNA"])
                cluster["groups"].add(cand["group"])
                cluster["group_max_pct"][cand["group"]] = max(
                    cluster["group_max_pct"].get(cand["group"], 0.0),
                    cand["peak_percent_cfDNA"],
                )
                placed = True
                break
        if not placed:
            clusters.append(
                {
                    "center_bp": float(cand["peak_size_bp"]),
                    "max_pct": float(cand["peak_percent_cfDNA"]),
                    "groups": {cand["group"]},
                    "group_max_pct": {cand["group"]: float(cand["peak_percent_cfDNA"])},
                    "members": [cand],
                }
            )

    def _region(center_bp: float) -> str:
        if center_bp < 240:
            return "mono"
        if center_bp < 430:
            return "dinuc"
        if center_bp < 650:
            return "trinuc"
        return "other"

    clusters = sorted(clusters, key=lambda c: c["max_pct"], reverse=True)
    selected = []

    def add_top_from_region(region_name: str, max_from_region: int):
        region_items = [c for c in clusters if _region(c["center_bp"]) == region_name]
        for cluster in region_items[:max_from_region]:
            if cluster not in selected:
                selected.append(cluster)

    # Preserve dominant mono structure while guaranteeing representation of
    # secondary nucleosomal periodicity when signal exists.
    add_top_from_region("mono", 2)
    add_top_from_region("dinuc", 1)
    add_top_from_region("trinuc", 1)

    for cluster in clusters:
        if len(selected) >= max_total_peaks:
            break
        if cluster not in selected:
            selected.append(cluster)

    clusters = sorted(selected[:max_total_peaks], key=lambda c: c["center_bp"])

    rows = []
    for i, cluster in enumerate(clusters, start=1):
        dominant_groups = sorted(
            [
                g
                for g, g_peak in cluster["group_max_pct"].items()
                if g_peak >= source_prominence_ratio * cluster["max_pct"]
            ]
        )
        if not dominant_groups:
            dominant_groups = sorted(cluster["groups"])

        rows.append(
            {
                "peak_id": f"peak_{i}",
                "peak_size_bp": int(round(cluster["center_bp"])),
                "peak_percent_cfDNA": float(cluster["max_pct"]),
                "source_groups": "/".join(dominant_groups),
            }
        )

    return pd.DataFrame(rows)


def compute_peak_window_ks_tests(dist_long, peak_df, group_order, window_bp=25):
    local_peak_rows = []
    ks_rows = []

    for _, peak_row in peak_df.iterrows():
        peak_id = peak_row["peak_id"]
        center = int(peak_row["peak_size_bp"])

        window = dist_long[
            (dist_long["size_bp"] >= center - window_bp)
            & (dist_long["size_bp"] <= center + window_bp)
        ]

        for (bam_file, group), sub in window.groupby(["bam_file", "group"]):
            idx = sub["percent_cfDNA"].idxmax()
            local_area = float(sub["percent_cfDNA"].sum())
            local_peak_rows.append(
                {
                    "peak_id": peak_id,
                    "window_center_bp": center,
                    "window_bp": int(window_bp),
                    "bam_file": bam_file,
                    "group": group,
                    "local_peak_size_bp": int(sub.loc[idx, "size_bp"]),
                    "local_peak_percent_cfDNA": float(sub.loc[idx, "percent_cfDNA"]),
                    "local_peak_area_percent_cfDNA": local_area,
                }
            )

        local_peak_df = pd.DataFrame(
            [
                row
                for row in local_peak_rows
                if row["peak_id"] == peak_id and row["window_center_bp"] == center
            ]
        )

        metrics = {
            "local_peak_height_percent": "local_peak_percent_cfDNA",
            "local_peak_position_bp": "local_peak_size_bp",
            "local_peak_area_percent": "local_peak_area_percent_cfDNA",
        }

        for metric_name, metric_col in metrics.items():
            for g1, g2 in combinations(group_order, 2):
                x = local_peak_df.loc[local_peak_df["group"] == g1, metric_col].dropna()
                y = local_peak_df.loc[local_peak_df["group"] == g2, metric_col].dropna()
                ks_stat, p_value = run_ks_test(x, y)
                ks_rows.append(
                    {
                        "test": "KS_on_local_peak_feature_distribution",
                        "metric": metric_name,
                        "peak_id": peak_id,
                        "window_center_bp": center,
                        "window_bp": int(window_bp),
                        "group1": g1,
                        "group2": g2,
                        "n1": int(len(x)),
                        "n2": int(len(y)),
                        "statistic": ks_stat,
                        "p_value": p_value,
                    }
                )

    return pd.DataFrame(local_peak_rows), pd.DataFrame(ks_rows)


def build_percent_by_class(dist_tables, subnuc_cutoff_bp):
    rows = []
    for fragment_type, df in dist_tables.items():
        size_cols, size_vals = parse_size_columns(df, fragment_type)
        values = df[size_cols].to_numpy(dtype=float)

        if fragment_type == "mononucleosomal":
            sub_mask = size_vals < subnuc_cutoff_bp
            mono_mask = size_vals >= subnuc_cutoff_bp

            sub_percent = values[:, sub_mask].sum(axis=1) if np.any(sub_mask) else np.zeros(len(df), dtype=float)
            mono_percent = values[:, mono_mask].sum(axis=1) if np.any(mono_mask) else np.zeros(len(df), dtype=float)

            rows.append(
                pd.DataFrame(
                    {
                        "bam_file": df["bam_file"].values,
                        "group": df["group"].values,
                        "fragment_type": "subnucleosomal",
                        "percent_cfDNA": sub_percent,
                    }
                )
            )
            rows.append(
                pd.DataFrame(
                    {
                        "bam_file": df["bam_file"].values,
                        "group": df["group"].values,
                        "fragment_type": "mononucleosomal",
                        "percent_cfDNA": mono_percent,
                    }
                )
            )
        else:
            percent_in_class = values.sum(axis=1)
            rows.append(
                pd.DataFrame(
                    {
                        "bam_file": df["bam_file"].values,
                        "group": df["group"].values,
                        "fragment_type": fragment_type,
                        "percent_cfDNA": percent_in_class,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def build_mean_size_by_class(count_tables, subnuc_cutoff_bp):
    def weighted_mean_for_mask(values: np.ndarray, sizes: np.ndarray, mask: np.ndarray) -> np.ndarray:
        if not np.any(mask):
            return np.full(values.shape[0], np.nan, dtype=float)
        sub_values = values[:, mask]
        sub_sizes = sizes[mask]
        totals = sub_values.sum(axis=1)
        weighted = sub_values @ sub_sizes
        return np.divide(
            weighted,
            totals,
            out=np.full(weighted.shape, np.nan, dtype=float),
            where=totals > 0,
        )

    rows = []
    for fragment_type, df in count_tables.items():
        size_cols, size_vals = parse_size_columns(df, fragment_type)
        counts = df[size_cols].to_numpy(dtype=float)

        if fragment_type == "mononucleosomal":
            sub_mask = size_vals < subnuc_cutoff_bp
            mono_mask = size_vals >= subnuc_cutoff_bp

            sub_mean = weighted_mean_for_mask(counts, size_vals, sub_mask)
            mono_mean = weighted_mean_for_mask(counts, size_vals, mono_mask)

            rows.append(
                pd.DataFrame(
                    {
                        "bam_file": df["bam_file"].values,
                        "group": df["group"].values,
                        "fragment_type": "subnucleosomal",
                        "mean_size_bp": sub_mean,
                    }
                )
            )
            rows.append(
                pd.DataFrame(
                    {
                        "bam_file": df["bam_file"].values,
                        "group": df["group"].values,
                        "fragment_type": "mononucleosomal",
                        "mean_size_bp": mono_mean,
                    }
                )
            )
        else:
            totals = counts.sum(axis=1)
            weighted = counts @ size_vals
            mean_size = np.divide(
                weighted,
                totals,
                out=np.full(weighted.shape, np.nan, dtype=float),
                where=totals > 0,
            )
            rows.append(
                pd.DataFrame(
                    {
                        "bam_file": df["bam_file"].values,
                        "group": df["group"].values,
                        "fragment_type": fragment_type,
                        "mean_size_bp": mean_size,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def build_group_fragment_size_summary(count_tables, subnuc_cutoff_bp):
    """Summarize sample means and pooled fragment sizes by group and class."""
    sample_parts = []
    histogram_parts = []
    coverage_parts = []
    fragment_types = []

    for input_type, df in count_tables.items():
        size_cols, sizes = parse_size_columns(df, input_type)
        counts = df[size_cols].to_numpy(dtype=float)
        if not np.all(np.isfinite(counts)) or np.any(counts < 0) or np.any(counts != np.floor(counts)):
            raise ValueError(f"Fragment counts must be finite nonnegative integers for {input_type}")

        coverage_parts.append(df[["bam_file", "group"]].assign(input_type=input_type))
        if input_type == "mononucleosomal":
            classes = [
                ("subnucleosomal", sizes < subnuc_cutoff_bp),
                ("mononucleosomal", sizes >= subnuc_cutoff_bp),
            ]
        else:
            classes = [(input_type, np.ones(len(sizes), dtype=bool))]

        for fragment_type, mask in classes:
            fragment_types.append(fragment_type)
            class_sizes = sizes[mask]
            class_counts = counts[:, mask]
            sample_parts.append(pd.DataFrame({
                "bam_file": df["bam_file"].to_numpy(),
                "group": df["group"].to_numpy(),
                "fragment_type": fragment_type,
                "fragment_count": class_counts.sum(axis=1),
                "size_sum": class_counts @ class_sizes,
            }))
            for group in get_ordered_groups(df["group"].unique()):
                group_counts = class_counts[df["group"].to_numpy() == group].sum(axis=0)
                nonzero = group_counts > 0
                histogram_parts.append(pd.DataFrame({
                    "group": group,
                    "fragment_type": fragment_type,
                    "size_bp": class_sizes[nonzero],
                    "fragment_count": group_counts[nonzero],
                }))

    samples = pd.concat(sample_parts, ignore_index=True)
    samples = samples.groupby(
        ["group", "bam_file", "fragment_type"], as_index=False
    )[["fragment_count", "size_sum"]].sum()
    overall_samples = samples.groupby(
        ["group", "bam_file"], as_index=False
    )[["fragment_count", "size_sum"]].sum().assign(fragment_type="overall")
    samples = pd.concat([overall_samples, samples], ignore_index=True)
    samples["mean_size_bp"] = np.divide(
        samples["size_sum"], samples["fragment_count"],
        out=np.full(len(samples), np.nan), where=samples["fragment_count"] > 0,
    )

    histogram = pd.concat(histogram_parts, ignore_index=True)
    overall_histogram = histogram.groupby(
        ["group", "size_bp"], as_index=False
    )["fragment_count"].sum().assign(fragment_type="overall")
    histogram = pd.concat([overall_histogram, histogram], ignore_index=True)
    coverage = pd.concat(coverage_parts, ignore_index=True).groupby(
        ["group", "bam_file"]
    )["input_type"].nunique()

    records = []
    for group in get_ordered_groups(samples["group"].unique()):
        for fragment_type in ["overall"] + fragment_types:
            subset = samples[(samples["group"] == group) & (samples["fragment_type"] == fragment_type)]
            if subset.empty:
                continue
            means = subset["mean_size_bp"].dropna()
            bins = histogram[
                (histogram["group"] == group) & (histogram["fragment_type"] == fragment_type)
            ].groupby("size_bp", as_index=False)["fragment_count"].sum().sort_values("size_bp")
            total = float(bins["fragment_count"].sum())
            pooled_mean = pooled_sd = pooled_q1 = pooled_median = pooled_q3 = pooled_min = pooled_max = np.nan
            if total > 0:
                bin_sizes = bins["size_bp"].to_numpy(dtype=float)
                bin_counts = bins["fragment_count"].to_numpy(dtype=float)
                pooled_mean = float(np.dot(bin_sizes, bin_counts) / total)
                pooled_sd = float(np.sqrt(np.dot((bin_sizes - pooled_mean) ** 2, bin_counts) / total))
                cumulative = np.cumsum(bin_counts)

                def pooled_quantile(q):
                    position = (total - 1) * q
                    lower = int(np.searchsorted(cumulative, np.floor(position), side="right"))
                    upper = int(np.searchsorted(cumulative, np.ceil(position), side="right"))
                    fraction = position - np.floor(position)
                    return float(bin_sizes[lower] * (1 - fraction) + bin_sizes[upper] * fraction)

                pooled_q1, pooled_median, pooled_q3 = (pooled_quantile(q) for q in (0.25, 0.5, 0.75))
                pooled_min, pooled_max = float(bin_sizes[0]), float(bin_sizes[-1])

            records.append({
                "group": group,
                "fragment_type": fragment_type,
                "n_samples_present": len(subset),
                "n_samples_with_fragments": len(means),
                "n_samples_missing_input_classes": (
                    int((coverage.loc[group] < len(count_tables)).sum()) if fragment_type == "overall" else np.nan
                ),
                "total_fragments": int(total),
                "mean_of_sample_means_bp": means.mean(),
                "median_of_sample_means_bp": means.median(),
                "sd_of_sample_means_bp": means.std(ddof=1),
                "q1_of_sample_means_bp": means.quantile(0.25),
                "q3_of_sample_means_bp": means.quantile(0.75),
                "min_of_sample_means_bp": means.min(),
                "max_of_sample_means_bp": means.max(),
                "pooled_mean_size_bp": pooled_mean,
                "pooled_median_size_bp": pooled_median,
                "pooled_sd_size_bp": pooled_sd,
                "pooled_q1_size_bp": pooled_q1,
                "pooled_q3_size_bp": pooled_q3,
                "pooled_min_size_bp": pooled_min,
                "pooled_max_size_bp": pooled_max,
            })
    return pd.DataFrame(records)


def compute_mwu_by_fragment(metric_df, value_col, metric_name, group_order, fragment_types):
    records = []
    for fragment_type in fragment_types:
        sub = metric_df[metric_df["fragment_type"] == fragment_type]
        for g1, g2 in combinations(group_order, 2):
            x = sub.loc[sub["group"] == g1, value_col].dropna()
            y = sub.loc[sub["group"] == g2, value_col].dropna()
            if len(x) == 0 or len(y) == 0:
                stat, p_val = np.nan, np.nan
            else:
                stat, p_val = mannwhitneyu(x, y, alternative="two-sided")
            records.append(
                {
                    "test": f"MWU_{metric_name}",
                    "metric": metric_name,
                    "fragment_type": fragment_type,
                    "group1": g1,
                    "group2": g2,
                    "n1": int(len(x)),
                    "n2": int(len(y)),
                    "statistic": stat,
                    "p_value": p_val,
                }
            )
    out = pd.DataFrame(records)
    if not out.empty:
        out["q_value_bh"] = benjamini_hochberg(out["p_value"].fillna(1.0).values)
    return out


def add_ks_bh_q_values(ks_df, peakwise_ks_df):
    """BH-adjust peak-size and local peak-window KS p-values as one family."""
    ks_df = ks_df.copy()
    peakwise_ks_df = peakwise_ks_df.copy()
    p_all = np.concatenate(
        [
            ks_df["p_value"].fillna(1.0).to_numpy(dtype=float),
            peakwise_ks_df["p_value"].fillna(1.0).to_numpy(dtype=float),
        ]
    )
    q_all = benjamini_hochberg(p_all)
    ks_df["q_value_bh"] = q_all[: len(ks_df)]
    peakwise_ks_df["q_value_bh"] = q_all[len(ks_df):]
    return ks_df, peakwise_ks_df


def _format_pvalue_text(p, sci_threshold: float = 1e-5):
    if pd.isna(p):
        return "nan"

    p = float(p)
    if p < sci_threshold:
        return f"{p:.2e}"

    return f"{p:.5f}".rstrip("0").rstrip(".")


def _pvalue_to_stars(p_value: float) -> str:
    if pd.isna(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def add_significance_bars(
    ax, comparisons, x_positions, data_max, data_min, statistic_label="p"
):
    """Draw significance brackets with p-values or adjusted q-values."""
    if not comparisons:
        return

    # Each bracket level gets a fixed fraction of the final axis height; grow the top to fit all levels.
    base_frac, step_frac, top_frac = 0.04, 0.13, 0.10
    y0, y1 = ax.get_ylim()
    needed_frac = base_frac + step_frac * len(comparisons) + top_frac
    headroom = float(data_max) - y0
    if headroom > 0:
        y1 = max(y1, y0 + headroom / (1 - needed_frac))
    ax.set_ylim(y0, y1)
    span = y1 - y0

    for level, (g1, g2, p_value) in enumerate(comparisons):
        x1, x2 = x_positions[g1], x_positions[g2]
        if x1 > x2:
            x1, x2 = x2, x1

        bar_y = float(data_max) + span * (base_frac + step_frac * level)
        ax.plot([x1, x2], [bar_y, bar_y], lw=1.4, color="black", clip_on=False)

        p_y = bar_y + span * 0.01
        ax.text(
            (x1 + x2) / 2, p_y, f"({statistic_label}={_format_pvalue_text(p_value)})",
            ha="center", va="bottom", fontsize=16, fontweight="bold", color="black",
        )
        stars = _pvalue_to_stars(p_value) if not pd.isna(p_value) else ""
        ax.text(
            (x1 + x2) / 2, p_y + span * 0.045, stars or "ns",
            ha="center", va="bottom", fontsize=21, fontweight="bold", color="black",
        )


def add_pairwise_text_box(ax, stats_df):
    lines = []
    for _, row in stats_df.iterrows():
        lines.append(
            f"{format_group_label(row['group1'])} vs {format_group_label(row['group2'])}: p={_format_pvalue_text(row['p_value'])}"
        )

    if not lines:
        return

    text = "MWU p-values\n" + "\n".join(lines)
    ax.text(
        0.02,
        0.98,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8, "edgecolor": "gray"},
    )


def plot_ks_distribution(
    dist_long,
    major_peak_df,
    peakwise_ks_df,
    out_path,
    size_min,
    size_max,
    group_order,
    palette,
    stats_value_col="p_value",
):
    stat_symbol = "q" if stats_value_col == "q_value_bh" else "p"
    sns.set_theme(style="white")

    mean_curve = (
        dist_long.groupby(["group", "size_bp"], as_index=False)["percent_cfDNA"]
        .mean()
        .sort_values(["group", "size_bp"])
    )
    sample_counts = (
        dist_long[["bam_file", "group"]]
        .drop_duplicates()
        .groupby("group")
        .size()
        .to_dict()
    )

    fig, ax = plt.subplots(figsize=(13, 7))
    for group in group_order:
        sub = mean_curve[mean_curve["group"] == group]
        if sub.empty:
            continue
        ax.plot(
            sub["size_bp"],
            sub["percent_cfDNA"],
            color=palette.get(group, "#555555"),
            linewidth=3.0,
            label=f"{format_group_label(group)} (n={sample_counts.get(group, 0)})",
        )

    y_max = float(mean_curve["percent_cfDNA"].max()) if not mean_curve.empty else 1.0
    y_top = max(y_max * 1.35, y_max + 1.0)
    ax.set_ylim(bottom=0, top=y_top)

    placed_label_positions = []
    peak_entries = []

    for i, peak_row in major_peak_df.reset_index(drop=True).iterrows():
        peak_id = peak_row["peak_id"]
        center = int(peak_row["peak_size_bp"])
        peak_val = float(peak_row["peak_percent_cfDNA"])
        peak_color = PEAK_LABEL_COLORS[i % len(PEAK_LABEL_COLORS)]

        sub_stats = peakwise_ks_df[
            (peakwise_ks_df["peak_id"] == peak_id)
            & (peakwise_ks_df["window_center_bp"] == center)
            & (peakwise_ks_df["metric"] == "local_peak_height_percent")
        ]
        p_text = ", ".join(_format_pvalue_text(p) for p in sub_stats[stats_value_col]) or "NA"
        label_id = peak_id.capitalize()

        # Box stays centered on the dashed line; only y shifts to avoid overlaps.
        x_text = float(center)
        y_text = float(peak_val + 0.3 + 0.12 * i)
        min_dx = 230.0
        min_dy = max(0.60, 0.07 * y_top)

        attempts = 0
        while attempts < 40 and any(
            abs(x_text - px) < min_dx and abs(y_text - py) < min_dy
            for px, py in placed_label_positions
        ):
            y_text += 0.45
            attempts += 1

        placed_label_positions.append((x_text, y_text))
        peak_entries.append(
            {
                "label": f"{label_id} ({center} bp), {stat_symbol}={p_text}",
                "center": center,
                "peak_val": peak_val,
                "peak_color": peak_color,
                "x_text": x_text,
                "y_text": y_text,
            }
        )

    peak_annotations = []
    for entry in peak_entries:
        ax.axvline(entry["center"], color=entry["peak_color"], linestyle="--", linewidth=2.6, alpha=0.9)
        ax.plot(entry["center"], entry["peak_val"], marker="o", markersize=6, color=entry["peak_color"], zorder=5)
        # Arrow ties each label to its own peak once labels get nudged apart.
        annotation = ax.annotate(
            entry["label"],
            xy=(entry["center"], entry["peak_val"]),
            xytext=(entry["x_text"], entry["y_text"]),
            fontsize=17,
            fontweight="bold",
            ha="center",
            va="bottom",
            linespacing=1.25,
            bbox={
                "boxstyle": "round",
                "facecolor": "white",
                "alpha": 0.92,
                "edgecolor": entry["peak_color"],
                "linewidth": 1.6,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": entry["peak_color"],
                "lw": 1.3,
                "alpha": 0.85,
                "shrinkA": 0,
                "shrinkB": 4,
            },
        )
        peak_annotations.append(annotation)

    ax.set_xlim(size_min, size_max)
    ax.set_xlabel("Fragment size (bp)", fontsize=21, fontweight="bold")
    ax.set_ylabel("% of cfDNA at each size bin", fontsize=21, fontweight="bold")
    ax.tick_params(axis="x", labelsize=19)
    ax.tick_params(axis="y", labelsize=19)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")

    legend = ax.legend(loc="upper right", fontsize=19, title="Group")
    legend.get_title().set_fontweight("bold")
    legend.get_title().set_fontsize(20)
    for text in legend.get_texts():
        txt = text.get_text()
        text.set_fontweight("bold")
        if txt.startswith("BRCA2-999del5"):
            text.set_fontstyle("italic")

    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_bbox = ax.get_window_extent(renderer)
    for annotation in peak_annotations:
        label_bbox = annotation.get_bbox_patch().get_window_extent(renderer)
        shift = max(0, axes_bbox.x0 + 4 - label_bbox.x0)
        shift -= max(0, label_bbox.x1 + shift - axes_bbox.x1 + 4)
        if shift:
            x, y = ax.transData.transform(annotation.get_position())
            annotation.set_position(ax.transData.inverted().transform((x + shift, y)))
    save_figure(fig, out_path)
    plt.close(fig)


def style_grid_yaxis(ax, values, pad_frac=0.38, nbins=4):
    """Pad y-limits beyond the data range and space out ticks."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return
    data_min = float(values.min())
    data_max = float(values.max())
    data_range = (data_max - data_min) or max(abs(data_max), 1.0)
    pad = pad_frac * data_range
    ax.set_ylim(data_min - pad, data_max + pad)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=nbins))


def draw_box_panel(
    ax,
    metric_df,
    stats_df,
    fragment_type,
    value_col,
    ylabel,
    group_order,
    palette,
    title_size=22,
    label_size=22,
    xtick_size=20,
    ytick_size=21,
    pad_axis=True,
    stats_value_col="p_value",
    statistic_label="p",
):
    sub = metric_df[metric_df["fragment_type"] == fragment_type]
    frag_stats = stats_df[stats_df["fragment_type"] == fragment_type]

    sns.boxplot(
        data=sub,
        x="group",
        y=value_col,
        hue="group",
        order=group_order,
        hue_order=group_order,
        palette=palette,
        width=0.62,
        ax=ax,
        legend=False,
    )
    sns.stripplot(
        data=sub,
        x="group",
        y=value_col,
        order=group_order,
        color="black",
        alpha=1.0,
        jitter=0.15,
        size=6,
        ax=ax,
    )

    ax.set_title(fragment_type, fontsize=title_size, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel(ylabel, fontsize=label_size, fontweight="bold")
    ax.set_xticks(np.arange(len(group_order)))
    ax.set_xticklabels([format_group_label(g) for g in group_order])
    ax.tick_params(axis="x", labelrotation=0, labelsize=xtick_size)
    ax.tick_params(axis="y", labelsize=ytick_size)
    for tick in ax.get_xticklabels():
        tick.set_fontweight("bold")
        if tick.get_text() == "BRCA2-999del5":
            tick.set_fontstyle("italic")
    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")

    comparisons = [
        (row["group1"], row["group2"], row[stats_value_col])
        for _, row in frag_stats.iterrows()
    ]
    sub_values = sub[value_col].dropna()
    if not sub_values.empty:
        if pad_axis:
            style_grid_yaxis(ax, sub_values.to_numpy(dtype=float))
        add_significance_bars(
            ax,
            comparisons,
            {group: idx for idx, group in enumerate(group_order)},
            float(sub_values.max()),
            float(sub_values.min()),
            statistic_label=statistic_label,
        )


def plot_metric_grid(
    metric_df,
    value_col,
    ylabel,
    title,
    out_path,
    stats_df,
    group_order,
    palette,
    fragment_types,
    max_cols=2,
    stats_value_col="p_value",
    statistic_label="p",
):
    sns.set_theme(style="white")
    n_panels = len(fragment_types)
    n_cols = min(n_panels, max_cols) if n_panels > 1 else 1
    n_rows = int(np.ceil(n_panels / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(8 * n_cols, 8.2 * n_rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, fragment_type in zip(axes, fragment_types):
        draw_box_panel(
            ax,
            metric_df,
            stats_df,
            fragment_type,
            value_col,
            ylabel,
            group_order,
            palette,
            stats_value_col=stats_value_col,
            statistic_label=statistic_label,
        )

    for ax in axes[n_panels:]:
        ax.axis("off")

    fig.tight_layout()
    save_figure(fig, out_path)
    plt.close(fig)


def plot_metric_individual(
    metric_df,
    value_col,
    ylabel,
    out_dir,
    stats_df,
    group_order,
    palette,
    fragment_types,
    stats_value_col="p_value",
    statistic_label="p",
):
    """Save one standalone boxplot per fragment class."""
    ensure_output_directory(out_dir)
    for fragment_type in fragment_types:
        fig, ax = plt.subplots(figsize=(8, 6))
        draw_box_panel(
            ax,
            metric_df,
            stats_df,
            fragment_type,
            value_col,
            ylabel,
            group_order,
            palette,
            title_size=18,
            label_size=19,
            xtick_size=17,
            ytick_size=18,
            stats_value_col=stats_value_col,
            statistic_label=statistic_label,
        )
        safe_name = re.sub(r"[^A-Za-z0-9]+", "_", fragment_type).strip("_").lower()
        fig.tight_layout()
        save_figure(fig, os.path.join(out_dir, f"{safe_name}.png"))
        plt.close(fig)


def plot_paired_figure(
    percent_df,
    size_df,
    pct_stats_df,
    size_stats_df,
    fragment_types,
    out_path,
    group_order,
    palette,
):
    """One row per fragment class: mean size (left) and % cfDNA (right)."""
    sns.set_theme(style="white")
    n_rows = len(fragment_types)
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 8.2 * n_rows), squeeze=False)

    for row_axes, fragment_type in zip(axes, fragment_types):
        draw_box_panel(
            row_axes[0], size_df, size_stats_df, fragment_type,
            "mean_size_bp", "Mean fragment size (bp)", group_order, palette,
        )
        draw_box_panel(
            row_axes[1], percent_df, pct_stats_df, fragment_type,
            "percent_cfDNA", "% of total cfDNA", group_order, palette,
        )

    fig.tight_layout()
    save_figure(fig, out_path)
    plt.close(fig)


def plot_metric_combined(
    metric_df,
    value_col,
    ylabel,
    title,
    out_path,
    stats_df,
    group_order,
    palette,
    fragment_types,
):
    sns.set_theme(style="white")
    is_percent = value_col == "percent_cfDNA"
    fig, ax = plt.subplots(figsize=(21, 9) if is_percent else (14, 7))

    sns.boxplot(
        data=metric_df,
        x="fragment_type",
        y=value_col,
        hue="group",
        order=fragment_types,
        hue_order=group_order,
        palette=palette,
        saturation=1,
        ax=ax,
    )
    sns.stripplot(
        data=metric_df,
        x="fragment_type",
        y=value_col,
        hue="group",
        order=fragment_types,
        hue_order=group_order,
        dodge=True,
        alpha=0.3,
        size=4.2,
        palette={group: "black" for group in group_order},
        ax=ax,
        legend=False,
    )

    handles, labels = ax.get_legend_handles_labels()
    if len(handles) >= len(group_order):
        legend = ax.legend(
            handles[: len(group_order)],
            [format_group_label(x) for x in labels[: len(group_order)]],
            title="Group",
            fontsize=15 if is_percent else 16,
            title_fontsize=16 if is_percent else 17,
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            borderaxespad=0.0,
        )
        legend.get_title().set_fontweight("bold")
        for text in legend.get_texts():
            text.set_fontweight("bold")
            if text.get_text() == "BRCA2-999del5":
                text.set_fontstyle("italic")

    ax.set_xlabel("Fragment class", fontsize=19 if is_percent else 20, fontweight="bold")
    ax.set_ylabel(ylabel, fontsize=19 if is_percent else 20, fontweight="bold")
    ax.set_title(title, fontsize=20 if is_percent else 21, fontweight="bold")
    ax.tick_params(axis="x", labelrotation=0, labelsize=16 if is_percent else 17)
    ax.tick_params(axis="y", labelsize=17 if is_percent else 18)
    for tick in ax.get_xticklabels() + ax.get_yticklabels():
        tick.set_fontweight("bold")

    if is_percent:
        ax.set_ylim(top=100)
        highest_bar = 100.0
        for frag_index, fragment_type in enumerate(fragment_types):
            sub = metric_df[metric_df["fragment_type"] == fragment_type]
            frag_stats = stats_df[stats_df["fragment_type"] == fragment_type]
            if sub[value_col].dropna().empty:
                continue
            data_max = float(sub[value_col].max())
            comparisons = [
                (row["group1"], row["group2"], row["p_value"])
                for _, row in frag_stats.iterrows()
                if pd.notna(row["p_value"])
                and _pvalue_to_stars(row["p_value"])
                and row["group1"] in group_order
                and row["group2"] in group_order
            ]
            positions = {
                group: frag_index + (index + 0.5) * 0.8 / len(group_order) - 0.4
                for index, group in enumerate(group_order)
            }
            for level, (g1, g2, p_value) in enumerate(comparisons):
                x1, x2 = sorted((positions[g1], positions[g2]))
                bar_y = data_max + 2 + 4 * level
                highest_bar = max(highest_bar, bar_y)
                ax.plot([x1, x1, x2, x2], [bar_y - 0.5, bar_y, bar_y, bar_y - 0.5],
                        color="black", linewidth=1.1, clip_on=False)
                ax.text(
                    (x1 + x2) / 2, bar_y + 0.3,
                    _pvalue_to_stars(p_value),
                    ha="center", va="bottom", fontsize=14, fontweight="bold",
                    clip_on=False,
                )
        if highest_bar > 97:
            bottom, top = ax.get_ylim()
            ax.title.set_y(1 + (highest_bar - top + 5) / (top - bottom))

    fig.tight_layout(rect=(0.0, 0.0, 0.84, 1.0))
    save_figure(fig, out_path)
    plt.close(fig)


def plot_percent_pvalue_table(stats_df, out_path):
    """Save all pairwise percent-cfDNA MWU p-values as a readable table."""
    rows = [
        [
            row["fragment_type"],
            f"{format_group_label(row['group1'])} vs {format_group_label(row['group2'])}",
            _format_pvalue_text(row["p_value"]) if pd.notna(row["p_value"]) else "N/A",
            (_pvalue_to_stars(row["p_value"]) or "ns") if pd.notna(row["p_value"]) else "N/A",
        ]
        for _, row in stats_df.iterrows()
    ]
    fig, ax = plt.subplots(figsize=(12, max(2.8, 2.1 + 0.34 * len(rows))))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.axis("off")
    ax.set_title(
        "Percent cfDNA by fragment class: pairwise MWU p-values",
        fontsize=15,
        fontweight="bold",
        fontfamily="DejaVu Sans",
        loc="left",
        pad=14,
    )
    if rows:
        table = ax.table(
            cellText=rows,
            colLabels=["Fragment class", "Comparison", "p-value", "Significance"],
            colWidths=[0.28, 0.40, 0.16, 0.16],
            cellLoc="center",
            loc="center",
            bbox=[0.01, 0.04, 0.98, 0.90],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10.5)
        for (row_index, column_index), cell in table.get_celld().items():
            cell.set_edgecolor("#cbd5df")
            cell.set_linewidth(0.8)
            cell.get_text().set_fontfamily("DejaVu Sans")
            if row_index == 0:
                cell.set_text_props(color="white", weight="bold", fontsize=10.5)
                cell.set_facecolor("#1f4e79")
                cell.PAD = 0.05
            else:
                cell.set_facecolor("white")
                cell.get_text().set_color("#111111")
                if column_index == 0:
                    cell.get_text().set_weight("bold")
                    cell.get_text().set_ha("left")
    else:
        ax.text(0.5, 0.5, "No pairwise comparisons available", ha="center", va="center", fontsize=12)
    fig.text(
        0.5,
        0.01,
        "Two-sided Mann–Whitney U test; ns: p >= 0.05; N/A: no test",
        ha="center",
        fontsize=9.5,
        fontfamily="DejaVu Sans",
    )
    fig.tight_layout(rect=(0.0, 0.025, 1.0, 1.0))
    save_figure(fig, out_path)
    plt.close(fig)


def main():
    global DATA_DIRECTORY, OUTPUT_DIRECTORY, INPUT_FRAGMENT_TYPES, ANALYSIS_FRAGMENT_TYPES, DROP_UNKNOWN_GROUP

    args = parse_args()
    DATA_DIRECTORY = normalize_runtime_path(args.data_dir)
    OUTPUT_DIRECTORY = normalize_runtime_path(args.output_dir)
    INPUT_FRAGMENT_TYPES = [frag.strip() for frag in args.fragments.split(",") if frag.strip()]
    ANALYSIS_FRAGMENT_TYPES = []
    for fragment_type in INPUT_FRAGMENT_TYPES:
        if fragment_type == "mononucleosomal":
            ANALYSIS_FRAGMENT_TYPES.extend(["subnucleosomal", "mononucleosomal"])
        else:
            ANALYSIS_FRAGMENT_TYPES.append(fragment_type)
    DROP_UNKNOWN_GROUP = bool(args.drop_unknown)
    metadata_csv = normalize_runtime_path(args.sample_metadata_csv) if args.sample_metadata_csv else None

    print("=== Universal cfDNA Group KS + MWU Analysis ===")
    print(f"Data directory: {DATA_DIRECTORY}")
    print(f"Output directory: {OUTPUT_DIRECTORY}")
    print(f"Input fragments: {INPUT_FRAGMENT_TYPES}")
    print(f"Analysis fragments: {ANALYSIS_FRAGMENT_TYPES}")
    print(f"Subnucleosomal cutoff: < {args.subnuc_cutoff_bp} bp")
    print(f"Drop unknown groups: {DROP_UNKNOWN_GROUP}")
    print(f"Size range for KS plot: {args.size_min}-{args.size_max} bp")
    print(f"Metadata CSV: {metadata_csv}")

    if not os.path.exists(DATA_DIRECTORY):
        raise FileNotFoundError(f"Data directory not found: {DATA_DIRECTORY}")

    ensure_output_directory(OUTPUT_DIRECTORY)

    group_map = load_group_map(
        metadata_csv,
        sample_col=args.metadata_sample_col,
        group_col=args.metadata_group_col,
    )

    dist_tables, group_source, sample_source = load_fragment_tables(
        DATA_DIRECTORY,
        INPUT_FRAGMENT_TYPES,
        "distributions",
        group_map=group_map,
        drop_unknown=DROP_UNKNOWN_GROUP,
    )
    count_tables, _, _ = load_fragment_tables(
        DATA_DIRECTORY,
        INPUT_FRAGMENT_TYPES,
        "counts",
        group_map=group_map,
        drop_unknown=DROP_UNKNOWN_GROUP,
    )

    observed_groups = set()
    for df in dist_tables.values():
        observed_groups.update(df["group"].dropna().unique().tolist())
    group_order = get_ordered_groups(observed_groups)
    if len(group_order) < 2:
        raise ValueError("Need at least two groups with data")
    palette = build_group_color_map(group_order)

    dist_long = build_distribution_long_for_ks(dist_tables, args.size_min, args.size_max)
    peak_df, ks_df = compute_peak_ks_tests(dist_long, group_order)
    major_peak_df = compute_major_peaks(
        dist_long,
        group_order,
        peaks_per_group=5,
        max_total_peaks=5,
        min_sep_bp=70,
        min_peak_bp=25,
        merge_tol_bp=25,
    )
    local_peak_df, peakwise_ks_df = compute_peak_window_ks_tests(
        dist_long,
        major_peak_df,
        group_order,
        window_bp=25,
    )
    ks_df, peakwise_ks_df = add_ks_bh_q_values(ks_df, peakwise_ks_df)

    percent_df = build_percent_by_class(dist_tables, args.subnuc_cutoff_bp)
    mean_size_df = build_mean_size_by_class(count_tables, args.subnuc_cutoff_bp)
    fragment_size_summary_df = build_group_fragment_size_summary(count_tables, args.subnuc_cutoff_bp)

    mwu_percent_df = compute_mwu_by_fragment(
        percent_df,
        "percent_cfDNA",
        "percent_cfDNA",
        group_order,
        ANALYSIS_FRAGMENT_TYPES,
    )
    mwu_size_df = compute_mwu_by_fragment(
        mean_size_df,
        "mean_size_bp",
        "mean_size_bp",
        group_order,
        ANALYSIS_FRAGMENT_TYPES,
    )

    ks_plot_path = os.path.join(OUTPUT_DIRECTORY, "ks_group_size_distribution_25_1000.png")
    ks_plot_bh_path = os.path.join(OUTPUT_DIRECTORY, "ks_group_size_distribution_25_1000_bh.png")
    pct_grid_path = os.path.join(OUTPUT_DIRECTORY, "boxplot_percent_cfDNA_by_fragment_class.png")
    pct_grid_bh_path = os.path.join(OUTPUT_DIRECTORY, "boxplot_percent_cfDNA_by_fragment_class_bh.png")
    pct_combined_path = os.path.join(OUTPUT_DIRECTORY, "boxplot_percent_cfDNA_all_fragment_classes.png")
    pct_pvalue_table_path = os.path.join(OUTPUT_DIRECTORY, "mwu_percent_fragment_class_pvalues.png")
    size_grid_path = os.path.join(OUTPUT_DIRECTORY, "boxplot_mean_size_by_fragment_class.png")
    size_grid_bh_path = os.path.join(OUTPUT_DIRECTORY, "boxplot_mean_size_by_fragment_class_bh.png")
    size_combined_path = os.path.join(OUTPUT_DIRECTORY, "boxplot_mean_size_all_fragment_classes.png")

    plot_ks_distribution(
        dist_long,
        major_peak_df,
        peakwise_ks_df,
        ks_plot_path,
        args.size_min,
        args.size_max,
        group_order,
        palette,
    )
    plot_ks_distribution(
        dist_long,
        major_peak_df,
        peakwise_ks_df,
        ks_plot_bh_path,
        args.size_min,
        args.size_max,
        group_order,
        palette,
        stats_value_col="q_value_bh",
    )
    plot_metric_grid(
        percent_df,
        value_col="percent_cfDNA",
        ylabel="% of total cfDNA",
        title="Group comparison: % of fragments by class",
        out_path=pct_grid_path,
        stats_df=mwu_percent_df,
        group_order=group_order,
        palette=palette,
        fragment_types=ANALYSIS_FRAGMENT_TYPES,
    )
    plot_metric_grid(
        percent_df,
        value_col="percent_cfDNA",
        ylabel="% of total cfDNA",
        title="Percent cfDNA by class (BH-adjusted q-values)",
        out_path=pct_grid_bh_path,
        stats_df=mwu_percent_df,
        group_order=group_order,
        palette=palette,
        fragment_types=ANALYSIS_FRAGMENT_TYPES,
        stats_value_col="q_value_bh",
        statistic_label="q",
    )
    plot_metric_individual(
        percent_df,
        value_col="percent_cfDNA",
        ylabel="% of total cfDNA",
        out_dir=os.path.join(OUTPUT_DIRECTORY, "percent_cfDNA_panels_bh"),
        stats_df=mwu_percent_df,
        group_order=group_order,
        palette=palette,
        fragment_types=ANALYSIS_FRAGMENT_TYPES,
        stats_value_col="q_value_bh",
        statistic_label="q",
    )
    plot_metric_combined(
        percent_df,
        value_col="percent_cfDNA",
        ylabel="% of total cfDNA",
        title="All fragment classes together: % of total cfDNA",
        out_path=pct_combined_path,
        stats_df=mwu_percent_df,
        group_order=group_order,
        palette=palette,
        fragment_types=ANALYSIS_FRAGMENT_TYPES,
    )
    plot_percent_pvalue_table(mwu_percent_df, pct_pvalue_table_path)
    plot_metric_grid(
        mean_size_df,
        value_col="mean_size_bp",
        ylabel="Mean fragment size (bp)",
        title="Group comparison: mean fragment size by class",
        out_path=size_grid_path,
        stats_df=mwu_size_df,
        group_order=group_order,
        palette=palette,
        fragment_types=ANALYSIS_FRAGMENT_TYPES,
    )
    plot_metric_grid(
        mean_size_df,
        value_col="mean_size_bp",
        ylabel="Mean fragment size (bp)",
        title="Mean fragment size by class (BH-adjusted q-values)",
        out_path=size_grid_bh_path,
        stats_df=mwu_size_df,
        group_order=group_order,
        palette=palette,
        fragment_types=ANALYSIS_FRAGMENT_TYPES,
        stats_value_col="q_value_bh",
        statistic_label="q",
    )
    plot_metric_individual(
        mean_size_df,
        value_col="mean_size_bp",
        ylabel="Mean fragment size (bp)",
        out_dir=os.path.join(OUTPUT_DIRECTORY, "mean_size_panels_bh"),
        stats_df=mwu_size_df,
        group_order=group_order,
        palette=palette,
        fragment_types=ANALYSIS_FRAGMENT_TYPES,
        stats_value_col="q_value_bh",
        statistic_label="q",
    )
    plot_metric_combined(
        mean_size_df,
        value_col="mean_size_bp",
        ylabel="Mean fragment size (bp)",
        title="All fragment classes together: mean fragment size",
        out_path=size_combined_path,
        stats_df=mwu_size_df,
        group_order=group_order,
        palette=palette,
        fragment_types=ANALYSIS_FRAGMENT_TYPES,
    )

    paired_dir = os.path.join(OUTPUT_DIRECTORY, "paired_panels")
    ensure_output_directory(paired_dir)
    for fragment_type in ANALYSIS_FRAGMENT_TYPES:
        plot_paired_figure(
            percent_df, mean_size_df, mwu_percent_df, mwu_size_df,
            [fragment_type],
            os.path.join(paired_dir, f"{fragment_type}_mean_size_and_percent.png"),
            group_order, palette,
        )
    for name, frags in [
        ("grouped_sub_mono_di", ["subnucleosomal", "mononucleosomal", "dinucleosomal"]),
        ("grouped_tri_hmw", ["trinucleosomal", "hmw"]),
    ]:
        frags = [f for f in frags if f in ANALYSIS_FRAGMENT_TYPES]
        if frags:
            plot_paired_figure(
                percent_df, mean_size_df, mwu_percent_df, mwu_size_df,
                frags, os.path.join(paired_dir, f"{name}.png"), group_order, palette,
            )

    ks_df.to_csv(os.path.join(OUTPUT_DIRECTORY, "ks_peak_size_tests.csv"), index=False)
    peakwise_ks_df.to_csv(os.path.join(OUTPUT_DIRECTORY, "ks_peak_window_tests.csv"), index=False)
    major_peak_df.to_csv(os.path.join(OUTPUT_DIRECTORY, "detected_peak_centers.csv"), index=False)
    peak_df.to_csv(os.path.join(OUTPUT_DIRECTORY, "peak_sizes_by_sample.csv"), index=False)
    local_peak_df.to_csv(os.path.join(OUTPUT_DIRECTORY, "local_peak_sizes_by_sample.csv"), index=False)
    mwu_percent_df.to_csv(os.path.join(OUTPUT_DIRECTORY, "mwu_percent_fragment_class_tests.csv"), index=False)
    mwu_size_df.to_csv(os.path.join(OUTPUT_DIRECTORY, "mwu_mean_size_fragment_class_tests.csv"), index=False)
    fragment_size_summary_csv = os.path.join(OUTPUT_DIRECTORY, "group_fragment_size_summary.csv")
    fragment_size_summary_df.to_csv(fragment_size_summary_csv, index=False)

    summary_df = pd.DataFrame(
        [
            {
                "n_groups": len(group_order),
                "groups": "|".join(group_order),
                "group_source": group_source,
                "sample_name_source": sample_source,
                "n_samples": int(dist_long[["bam_file", "group"]].drop_duplicates().shape[0]),
            }
        ]
    )
    summary_csv = os.path.join(OUTPUT_DIRECTORY, "universal_group_statistics_summary.csv")
    summary_df.to_csv(summary_csv, index=False)

    print("\nGenerated files:")
    print(f"  - {ks_plot_path}")
    print(f"  - {ks_plot_bh_path}")
    print(f"  - {pct_grid_path}")
    print(f"  - {pct_grid_bh_path}")
    print(f"  - {os.path.join(OUTPUT_DIRECTORY, 'percent_cfDNA_panels_bh')}")
    print(f"  - {pct_combined_path}")
    print(f"  - {pct_pvalue_table_path}")
    print(f"  - {size_grid_path}")
    print(f"  - {size_grid_bh_path}")
    print(f"  - {os.path.join(OUTPUT_DIRECTORY, 'mean_size_panels_bh')}")
    print(f"  - {size_combined_path}")
    print(f"  - {os.path.join(OUTPUT_DIRECTORY, 'ks_peak_size_tests.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIRECTORY, 'ks_peak_window_tests.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIRECTORY, 'detected_peak_centers.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIRECTORY, 'peak_sizes_by_sample.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIRECTORY, 'local_peak_sizes_by_sample.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIRECTORY, 'mwu_percent_fragment_class_tests.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIRECTORY, 'mwu_mean_size_fragment_class_tests.csv')}")
    print(f"  - {fragment_size_summary_csv}")
    print(f"  - {summary_csv}")
    print("\n=== Universal Group Statistics Complete ===")


if __name__ == "__main__":
    main()
