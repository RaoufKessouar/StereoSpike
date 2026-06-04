import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EPOCH_RE = re.compile(
    r"Epoch\s+(\d+)/(\d+)\s+\|\s+"
    r"train loss:\s+([0-9.eE+-]+)\s+\|\s+"
    r"train MDE:\s+([0-9.eE+-]+)\s+\|\s+"
    r"val loss:\s+([0-9.eE+-]+)\s+\|\s+"
    r"val MDE:\s+([0-9.eE+-]+)\s+\|\s+"
    r"best val:\s+([0-9.eE+-]+)"
)


def parse_log(log_path):
    rows = []
    with open(log_path, "r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            match = EPOCH_RE.search(line)
            if match is None:
                continue

            rows.append(
                {
                    "epoch": int(match.group(1)),
                    "max_epoch": int(match.group(2)),
                    "train_loss": float(match.group(3)),
                    "train_mde": float(match.group(4)),
                    "val_loss": float(match.group(5)),
                    "val_mde": float(match.group(6)),
                    "best_val_loss": float(match.group(7)),
                }
            )

    if not rows:
        raise ValueError(f"Aucune ligne d'epoch trouvee dans {log_path}")

    return rows


def save_csv(rows, output_path):
    with open(output_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(rows, output_path, title):
    epochs = [row["epoch"] for row in rows]
    train_loss = [row["train_loss"] for row in rows]
    val_loss = [row["val_loss"] for row in rows]
    best_val_loss = [row["best_val_loss"] for row in rows]
    train_mde = [row["train_mde"] for row in rows]
    val_mde = [row["val_mde"] for row in rows]

    best_epoch = min(rows, key=lambda row: row["val_loss"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    fig.suptitle(title)

    axes[0].plot(epochs, train_loss, label="train loss")
    axes[0].plot(epochs, val_loss, label="val loss")
    axes[0].plot(epochs, best_val_loss, linestyle="--", label="best val loss")
    axes[0].axvline(best_epoch["epoch"], color="tab:red", linestyle=":", linewidth=1.5)
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_mde, label="train MDE")
    axes[1].plot(epochs, val_mde, label="val MDE")
    axes[1].axvline(best_epoch["epoch"], color="tab:red", linestyle=":", linewidth=1.5)
    axes[1].set_title("Mean Depth Error")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MDE")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.text(
        0.5,
        0.01,
        f"Best validation loss: epoch {best_epoch['epoch']} | "
        f"val loss={best_epoch['val_loss']:.4f} | val MDE={best_epoch['val_mde']:.4f}",
        ha="center",
        fontsize=9,
    )

    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Plot training curves from train.py logs.")
    parser.add_argument("--log-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv-output", type=Path, default=None)
    parser.add_argument("--title", default="Training curves")
    return parser.parse_args()


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.csv_output is not None:
        args.csv_output.parent.mkdir(parents=True, exist_ok=True)

    rows = parse_log(args.log_file)
    plot_curves(rows, args.output, args.title)

    if args.csv_output is not None:
        save_csv(rows, args.csv_output)

    print(f"Parsed epochs: {len(rows)}")
    print(f"Saved figure: {args.output}")
    if args.csv_output is not None:
        print(f"Saved CSV: {args.csv_output}")


if __name__ == "__main__":
    main()
