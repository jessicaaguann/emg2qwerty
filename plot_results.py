"""Generate Part (b) preprocessing and augmentation analysis figures."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


parser = argparse.ArgumentParser()
parser.add_argument(
    "--results-dir",
    type=Path,
    default=Path("results/part_b"),
)
args = parser.parse_args()

ROOT = args.results_dir
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

metrics = pd.read_csv(ROOT / "all_training_metrics.csv")
summary = pd.read_csv(ROOT / "experiment_summary.csv")
configs = pd.read_csv(ROOT / "configuration_summary.csv")
manifest = pd.read_csv(ROOT / "run_manifest.csv")

assert not metrics.duplicated(
    ["experiment", "metric", "step"]
).any()

assert summary["experiment"].is_unique
assert manifest["experiment"].is_unique

assert set(metrics["experiment"]) == set(summary["experiment"])
assert set(summary["experiment"]) == set(manifest["experiment"])

summary = summary.set_index("experiment")
configs = configs.set_index("configuration")
manifest = manifest.set_index("experiment")

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

LABELS = {
    "tds_no_aug": "No augmentation",
    "tds_spatial_filter": "Spatial filter",
    "tds_band_rot": "Band rotation",
    "tds_strong_band_rot_only": "Strong rotation",
    "tds_jitter_only": "Temporal jitter",
    "tds_specaug_only": "SpecAugment",
    "tds_jitter_band_rot": "Jitter + rotation",
    "tds_standard": "Default augmentation",
    "tds_strong_aug": "Strong augmentation",
    "tds_no_aug_l2": "No augmentation + L2",
    "tds_jitter_l2": "Jitter + L2",
}

COLORS = {
    "tds_no_aug": "#666666",
    "tds_spatial_filter": "#9467bd",
    "tds_band_rot": "#1f77b4",
    "tds_strong_band_rot_only": "#17becf",
    "tds_jitter_only": "#ff7f0e",
    "tds_specaug_only": "#d62728",
    "tds_jitter_band_rot": "#2ca02c",
    "tds_standard": "#8c564b",
    "tds_strong_aug": "#e377c2",
}

PRIMARY = [
    "tds_no_aug",
    "tds_spatial_filter",
    "tds_band_rot",
    "tds_strong_band_rot_only",
    "tds_jitter_only",
    "tds_specaug_only",
    "tds_jitter_band_rot",
    "tds_standard",
    "tds_strong_aug",
]

CURVE_RUNS = [
    "tds_no_aug",
    "tds_band_rot",
    "tds_jitter_only",
    "tds_specaug_only",
    "tds_jitter_band_rot",
    "tds_standard",
    "tds_strong_aug",
]

REPEATED = [
    "tds_specaug_only",
    "tds_strong_band_rot_only",
    "tds_jitter_only",
    "tds_jitter_band_rot",
]


def save(fig, name):
    fig.tight_layout()

    for extension in ("png", "pdf"):
        path = OUT / f"{name}.{extension}"
        fig.savefig(path, bbox_inches="tight")
        print("Saved:", path)

    plt.close(fig)


def metric_rows(experiment, metric):
    return metrics.loc[
        (metrics["experiment"] == experiment)
        & (metrics["metric"] == metric),
        ["step", "value"],
    ].sort_values("step")


def epoch_curve(experiment, metric):
    """Align epoch-level observations using logged epoch indices."""
    epochs = int(manifest.loc[experiment, "max_epochs"])

    rows = metric_rows(experiment, metric)
    epoch_rows = metric_rows(experiment, "epoch")

    epoch_map = epoch_rows.set_index("step")["value"]

    rows = rows.copy()
    rows["epoch"] = rows["step"].map(epoch_map)

    assert rows["epoch"].notna().all(), (
        experiment, metric, "Unmapped epoch"
    )

    # Exclude post-training checkpoint evaluation.
    rows = rows[rows["epoch"] < epochs]

    assert rows["epoch"].is_unique

    rows["epoch"] = rows["epoch"].astype(int) + 1

    # Reindex so missing epochs remain visible as gaps.
    return rows.set_index("epoch")["value"].reindex(
        range(1, epochs + 1)
    )


def batch_loss_curve(experiment):
    """Preserve logged training-loss steps and missing observations."""
    rows = metric_rows(experiment, "train/loss")
    epochs = int(manifest.loc[experiment, "max_epochs"])

    # Confirm the expected step alignment before plotting.
    epoch_rows = metric_rows(experiment, "epoch")

    final_step = int(
        epoch_rows.loc[
            epoch_rows["value"] == epochs, "step"
        ].max()
    )

    assert final_step % epochs == 0
    steps_per_epoch = final_step // epochs

    steps = np.arange(49, final_step, 50)

    assert rows["step"].isin(steps).all()

    loss = rows.set_index("step")["value"].reindex(steps)

    progress = (loss.index.to_numpy() + 1) / steps_per_epoch

    return progress, loss.to_numpy()


def grid(ax):
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)


# ------------------------------------------------------------
# 1. Training and validation CER curves
# ------------------------------------------------------------

fig, axes = plt.subplots(2, 2, figsize=(12, 8))

for name in CURVE_RUNS:
    for col, metric in enumerate(["train/CER", "val/CER"]):
        curve = epoch_curve(name, metric)

        for row in range(2):
            axes[row, col].plot(
                curve.index,
                curve.values,
                label=LABELS[name],
                color=COLORS[name],
                linewidth=1.7,
            )

axes[0, 0].set_title("Training CER: all epochs")
axes[0, 1].set_title("Validation CER: all epochs")

axes[1, 0].set_title("Training CER: later epochs")
axes[1, 1].set_title("Validation CER: later epochs")

for ax in axes[0]:
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlim(1, 40)

for ax in axes[1]:
    ax.set_xlim(10, 40)
    ax.set_ylim(0, 120)

for ax in axes.flat:
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CER (%)")
    grid(ax)

axes[0, 1].legend(loc="upper right")

fig.suptitle(
    "Learning dynamics under different augmentation strategies"
)

save(fig, "01_cer_learning_curves")


# ------------------------------------------------------------
# 2. Training and validation CTC loss
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

for name in CURVE_RUNS:
    x, loss = batch_loss_curve(name)

    axes[0].plot(
        x,
        loss,
        label=LABELS[name],
        color=COLORS[name],
        linewidth=1.3,
        alpha=0.85,
    )

    curve = epoch_curve(name, "val/loss")

    axes[1].plot(
        curve.index,
        curve.values,
        label=LABELS[name],
        color=COLORS[name],
        linewidth=1.7,
    )

axes[0].set_title("Logged training loss")
axes[1].set_title("Validation loss")

for ax in axes:
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CTC loss (log scale)")
    grid(ax)

axes[1].legend()

save(fig, "02_ctc_loss_curves")


# ------------------------------------------------------------
# 3. Preprocessing and augmentation ablation
# ------------------------------------------------------------

table = configs.loc[PRIMARY].sort_values("mean_val_CER")

fig, ax = plt.subplots(figsize=(10, 6))

y = np.arange(len(table))
width = 0.34

for offset, metric, label, color in [
    (-width / 2, "val", "Validation CER", "#4c78a8"),
    (width / 2, "test", "Test CER", "#f28e2b"),
]:
    values = table[f"mean_{metric}_CER"].to_numpy()

    lower = values - table[f"min_{metric}_CER"].to_numpy()
    upper = table[f"max_{metric}_CER"].to_numpy() - values

    bars = ax.barh(
        y + offset,
        values,
        height=width,
        label=label,
        color=color,
        xerr=np.maximum(0, [lower, upper]),
        capsize=3,
    )

    for bar, value, maximum in zip(
        bars, values, table[f"max_{metric}_CER"]
    ):
        ax.text(
            maximum + 0.4,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f}",
            va="center",
            fontsize=8,
        )

ax.set_yticks(y)
ax.set_yticklabels([
    f"{LABELS[name]} (n={int(table.loc[name, 'num_runs'])})"
    for name in table.index
])

ax.invert_yaxis()
ax.set_xlabel("Character error rate (%)")
ax.set_xlim(0, table["max_test_CER"].max() + 5)

ax.set_title(
    "Preprocessing and augmentation ablation\n"
    "Means and observed ranges of same-seed runs"
)

ax.legend(loc="lower right")
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)

save(fig, "03_augmentation_ablation")


# ------------------------------------------------------------
# 4. Repeated-run comparison
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

x = np.arange(len(REPEATED))
width = 0.35

for ax, metric, title in [
    (axes[0], "best_val_CER", "Validation CER"),
    (axes[1], "test_CER", "Test CER"),
]:
    for offset, suffix, label, color in [
        (-width / 2, "", "Anya", "#4c78a8"),
        (width / 2, "_jessica", "Jessica", "#f28e2b"),
    ]:
        values = [
            summary.loc[name + suffix, metric]
            for name in REPEATED
        ]

        bars = ax.bar(
            x + offset,
            values,
            width,
            label=label,
            color=color,
        )

        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [LABELS[name] for name in REPEATED],
        rotation=25,
        ha="right",
    )

    ax.set_ylabel("CER (%)")
    ax.set_ylim(0, 35)
    ax.set_title(title)
    ax.legend()
    grid(ax)

fig.suptitle("Repeated augmentation experiments (seed 1501)")

save(fig, "04_repeated_runs")


# ------------------------------------------------------------
# 5. Character error decomposition
# ------------------------------------------------------------

table = configs.loc[PRIMARY].sort_values("mean_test_CER")

half_filter_runs = pd.DataFrame(
    {
        "mean_test_IER": [11.37, 6.05],
        "mean_test_DER": [2.10, 1.56],
        "mean_test_SER": [14.09, 14.05],
        "mean_test_CER": [27.56, 21.66],
    },
    index=["half_spatial_filter", "jitter_band_rot_half_spatial"],
)

LABELS.update({
    "half_spatial_filter": "Half-strength spatial filter",
    "jitter_band_rot_half_spatial": "Jitter + rotation + half-strength filter",
})

table = pd.concat([table, half_filter_runs]).sort_values("mean_test_CER")
fig, ax = plt.subplots(figsize=(10, 5.5))

y = np.arange(len(table))
left = np.zeros(len(table))

# The repository computes edit operations from prediction
# to reference. IER therefore counts missing characters,
# while DER counts extra predicted characters.

for column, label, color in [
    ("mean_test_IER", "Missing characters", "#4c78a8"),
    ("mean_test_DER", "Extra characters", "#f28e2b"),
    ("mean_test_SER", "Substitutions", "#59a14f"),
]:
    values = table[column].to_numpy()

    ax.barh(
        y,
        values,
        left=left,
        label=label,
        color=color,
    )

    left += values

assert np.allclose(
    left,
    table["mean_test_CER"].to_numpy(),
    atol=0.001,
)

for i, value in enumerate(left):
    ax.text(value + 0.3, i, f"{value:.2f}", va="center")

ax.set_yticks(y)
ax.set_yticklabels([LABELS[name] for name in table.index])
ax.invert_yaxis()
ax.set_xlabel("Error rate (% of reference characters)")
ax.set_xlim(0, left.max() + 5)
ax.set_title("Test CER decomposition by augmentation strategy")
ax.legend(loc="lower right")
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)

save(fig, "05_error_decomposition")


# ------------------------------------------------------------
# 6. Architecture-dependent augmentation
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(9, 4))

x = np.arange(2)
width = 0.35

for ax, metric, title in [
    (axes[0], "best_val_CER", "Validation CER"),
    (axes[1], "test_CER", "Test CER"),
]:
    for offset, names, label, color in [
        (
            -width / 2,
            ["tds_no_aug", "bilstm_no_aug"],
            "No augmentation",
            "#4c78a8",
        ),
        (
            width / 2,
            ["tds_standard", "bilstm_standard"],
            "Default augmentation",
            "#f28e2b",
        ),
    ]:
        values = [summary.loc[name, metric] for name in names]

        bars = ax.bar(
            x + offset, values, width,
            label=label, color=color,
        )

        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(["TDS ConvNet", "BiLSTM"])
    ax.set_ylabel("CER (%)")
    ax.set_ylim(0, 36)
    ax.set_title(title)
    grid(ax)

axes[0].legend()

fig.suptitle("Effect of default augmentation across architectures")

save(fig, "06_architecture_augmentation")


# ------------------------------------------------------------
# 7. Controlled L2 regularization comparison
# ------------------------------------------------------------

fig, axes = plt.subplots(1, 2, figsize=(9, 4))

for ax, metric, title in [
    (axes[0], "best_val_CER", "Validation CER"),
    (axes[1], "test_CER", "Test CER"),
]:
    for offset, names, label, color in [
        (
            -width / 2,
            ["tds_no_aug", "tds_jitter_only"],
            "Without L2",
            "#4c78a8",
        ),
        (
            width / 2,
            ["tds_no_aug_l2", "tds_jitter_l2"],
            "With L2 (0.0001)",
            "#f28e2b",
        ),
    ]:
        values = [summary.loc[name, metric] for name in names]

        bars = ax.bar(
            x + offset, values, width,
            label=label, color=color,
        )

        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(["No augmentation", "Temporal jitter"])
    ax.set_ylabel("CER (%)")
    ax.set_ylim(0, 36)
    ax.set_title(title)
    grid(ax)

axes[0].legend()

fig.suptitle("L2 regularization under matched training conditions")

save(fig, "07_l2_regularization")

print("\nAll Part (b) figures generated successfully.")
