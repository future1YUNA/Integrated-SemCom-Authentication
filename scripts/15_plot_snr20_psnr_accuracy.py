"""Plot SNR=20 PSNR line and identity-accuracy bars from existing results."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rfhide.config import load_config
from rfhide.utils import ensure_dir

METHODS = ["uncompensated", "random_perturb", "fixed_precomp"]
DISPLAY_LABELS = ["origin", "random-perturb", "pre-compensation"]
BAR_COLORS = ["#ff6b21", "#c9c9c9", "#08b894"]
LINE_COLOR = "#1db7e8"


def _resolve_project_path(path_like: str | Path) -> Path:
    """Resolve a project-relative path."""
    path = Path(path_like)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _load_json(path: Path) -> dict[str, Any]:
    """Load a JSON object."""
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def _load_identity_accuracy(output_root: Path, snr_db: float) -> dict[str, float]:
    """Load identity recognition accuracy for one SNR."""
    data = _load_json(output_root / "logs" / "multisnr_results.json")
    rows = data.get("results", [])
    if not isinstance(rows, list):
        raise ValueError("Expected a results list in multisnr_results.json")
    return {
        str(row["method"]): float(row["identity_accuracy"])
        for row in rows
        if isinstance(row, dict) and float(row.get("snr_db", -9999.0)) == float(snr_db)
    }


def _load_psnr(output_root: Path, snr_db: float) -> dict[str, float]:
    """Load Bob PSNR for one SNR."""
    snr_tag = str(int(snr_db)) if float(snr_db).is_integer() else str(snr_db).replace(".", "p")
    data = _load_json(output_root / f"snr{snr_tag}" / "logs" / "semantic_reconstruction_summary.json")
    rows = data.get("summary", [])
    if not isinstance(rows, list):
        raise ValueError("Expected a summary list in semantic_reconstruction_summary.json")
    return {
        str(row["method"]): float(row.get("semantic_psnr_mean", row["semantic_psnr"]))
        for row in rows
        if isinstance(row, dict)
    }


def _collect_rows(output_root: Path, snr_db: float) -> list[dict[str, float | str]]:
    """Join SNR=20 identity accuracy and PSNR values by method."""
    accuracy_by_method = _load_identity_accuracy(output_root, snr_db)
    psnr_by_method = _load_psnr(output_root, snr_db)
    rows: list[dict[str, float | str]] = []
    for method, label in zip(METHODS, DISPLAY_LABELS, strict=True):
        if method not in accuracy_by_method:
            raise FileNotFoundError(f"Missing identity accuracy for {method} at SNR={snr_db:g}")
        if method not in psnr_by_method:
            raise FileNotFoundError(f"Missing PSNR for {method} at SNR={snr_db:g}")
        rows.append(
            {
                "method": method,
                "label": label,
                "identity_accuracy": accuracy_by_method[method],
                "psnr_db": psnr_by_method[method],
            }
        )
    return rows


def _write_csv(rows: list[dict[str, float | str]], path: Path) -> None:
    """Save plotted values."""
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", "label", "identity_accuracy", "psnr_db"])
        writer.writeheader()
        writer.writerows(rows)


def _plot(rows: list[dict[str, float | str]], path: Path) -> None:
    """Draw identity-accuracy bars and PSNR line in one figure."""
    ensure_dir(path.parent)
    x = np.arange(len(rows))
    accuracy = np.asarray([float(row["identity_accuracy"]) for row in rows], dtype=np.float32)
    psnr = np.asarray([float(row["psnr_db"]) for row in rows], dtype=np.float32)
    labels = [str(row["label"]) for row in rows]

    fig, ax_left = plt.subplots(figsize=(6.6, 4.4))
    ax_right = ax_left.twinx()

    ax_left.bar(x, accuracy, color=BAR_COLORS, edgecolor="white", linewidth=1.2, width=0.72, zorder=2)
    ax_right.plot(
        x,
        psnr,
        color=LINE_COLOR,
        marker="o",
        markersize=6.5,
        linewidth=2.2,
        zorder=3,
    )

    ax_left.set_ylabel("Identity recognition accuracy")
    ax_right.set_ylabel("Bob PSNR (dB)", color=LINE_COLOR)
    ax_right.tick_params(axis="y", colors=LINE_COLOR)
    ax_right.spines["right"].set_color(LINE_COLOR)

    ax_left.set_xticks(x)
    ax_left.set_xticklabels(labels)
    ax_left.set_ylim(0.0, 1.05)
    ax_left.set_yticks(np.linspace(0.0, 1.0, 6))

    psnr_min = float(psnr.min())
    psnr_max = float(psnr.max())
    psnr_pad = max(0.25, (psnr_max - psnr_min) * 3.0)
    ax_right.set_ylim(psnr_min - psnr_pad, psnr_max + psnr_pad)

    ax_left.grid(True, axis="y", alpha=0.25, linewidth=0.8)
    ax_left.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="Plot SNR=20 PSNR line with identity-accuracy bars.")
    parser.add_argument("--config", default="configs/multisinr.yaml", help="Multi-SNR YAML config.")
    parser.add_argument("--snr", type=float, default=20.0, help="SNR value to plot.")
    parser.add_argument("--output", default=None, help="Optional PNG output path.")
    args = parser.parse_args()

    config = load_config(args.config)
    output_root = _resolve_project_path(config.get("experiment", {}).get("output_dir", "outputs/multisnr"))
    figure_path = (
        _resolve_project_path(args.output)
        if args.output
        else output_root / "figures" / f"snr{int(args.snr)}_psnr_accuracy.png"
    )
    csv_path = output_root / "logs" / f"snr{int(args.snr)}_psnr_accuracy.csv"

    rows = _collect_rows(output_root, args.snr)
    _plot(rows, figure_path)
    _write_csv(rows, csv_path)
    print(f"Saved figure: {figure_path}")
    print(f"Saved plotted data: {csv_path}")


if __name__ == "__main__":
    main()
