import argparse
from pathlib import Path

import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mvsec_data import ProcessedMVSECDataset, SyntheticStereoDepthDataset
from viz import overlay_events_on_image


def parse_sequence_list(value):
    if value is None or value == "":
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def build_dataset(args):
    if args.dataset == "synthetic":
        return SyntheticStereoDepthDataset(
            num_samples=max(args.start_index + args.num_samples * args.sample_stride, 1),
            height=args.height,
            width=args.width,
            seed=args.seed,
        )

    sequences = parse_sequence_list(args.sequences)
    return ProcessedMVSECDataset(args.data_root, sequences=sequences, limit=args.limit_samples)


def mirror_sample(x, y):
    return torch.flip(x, dims=(-1,)), torch.flip(y, dims=(-1,))


def mirror_image(image):
    if image is None:
        return None
    return np.flip(image, axis=-1).copy()


def _read_processed_timestamp(dataset, sample_index):
    if not hasattr(dataset, "index"):
        return None, None

    file_path, local_index = dataset.index[sample_index]

    import h5py

    with h5py.File(file_path, "r") as h5:
        if "timestamps" not in h5:
            return file_path, None
        timestamp = float(h5["timestamps"][local_index])

    return file_path, timestamp


def _find_raw_mvsec_file(raw_root, processed_file, raw_scenario):
    if raw_root is None or processed_file is None:
        return None

    sequence_name = Path(processed_file).stem
    scenario = raw_scenario if raw_scenario is not None else Path(processed_file).parent.name

    candidates = [
        Path(raw_root) / scenario / f"{sequence_name}_data.hdf5",
        Path(raw_root) / f"{sequence_name}_data.hdf5",
    ]

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


def _nearest_raw_images(raw_file, timestamp):
    if raw_file is None or timestamp is None:
        return None, None

    import h5py

    images = {}
    with h5py.File(raw_file, "r") as h5:
        for camera in ("left", "right"):
            camera_group = h5["davis"][camera]
            if "image_raw" not in camera_group or "image_raw_ts" not in camera_group:
                images[camera] = None
                continue

            image_ts = camera_group["image_raw_ts"][:]
            nearest_index = int(np.argmin(np.abs(image_ts - timestamp)))
            images[camera] = camera_group["image_raw"][nearest_index]

    return images["left"], images["right"]


def load_raw_images_for_sample(args, dataset, sample_index):
    if args.dataset != "mvsec" or args.raw_root is None:
        return None, None

    processed_file, timestamp = _read_processed_timestamp(dataset, sample_index)
    raw_file = _find_raw_mvsec_file(args.raw_root, processed_file, args.raw_scenario)
    return _nearest_raw_images(raw_file, timestamp)


def depth_to_numpy(depth):
    depth = depth.detach().cpu().numpy().squeeze().astype(np.float32)
    valid = np.isfinite(depth) & (depth > 0)
    depth[~valid] = np.nan
    return depth


def save_augmentation_figure(
    x,
    y,
    x_mirror,
    y_mirror,
    output_path,
    title=None,
    left_image=None,
    right_image=None,
):
    left_image_mirror = mirror_image(left_image)
    right_image_mirror = mirror_image(right_image)

    left_before = overlay_events_on_image(x, left_image, camera="left")
    right_before = overlay_events_on_image(x, right_image, camera="right")
    left_after = overlay_events_on_image(x_mirror, left_image_mirror, camera="left")
    right_after = overlay_events_on_image(x_mirror, right_image_mirror, camera="right")

    depth_before = depth_to_numpy(y)
    depth_after = depth_to_numpy(y_mirror)

    finite_values = np.concatenate([
        depth_before[np.isfinite(depth_before)],
        depth_after[np.isfinite(depth_after)],
    ])
    if finite_values.size:
        vmin = float(np.nanpercentile(finite_values, 2))
        vmax = float(np.nanpercentile(finite_values, 98))
    else:
        vmin, vmax = 0.0, 1.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), constrained_layout=True)
    if title:
        fig.suptitle(title, fontsize=12)

    panels = [
        (axes[0, 0], left_before, "Before - left image + events", None),
        (axes[0, 1], right_before, "Before - right image + events", None),
        (axes[0, 2], depth_before, "Before - depth", "viridis"),
        (axes[1, 0], left_after, "After mirror - left image + events", None),
        (axes[1, 1], right_after, "After mirror - right image + events", None),
        (axes[1, 2], depth_after, "After mirror - depth", "viridis"),
    ]

    for ax, image, panel_title, cmap in panels:
        if cmap is None:
            ax.imshow(image)
        else:
            im = ax.imshow(image, cmap=cmap, vmin=vmin, vmax=vmax)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(panel_title)
        ax.axis("off")

    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize horizontal mirror data augmentation.")
    parser.add_argument("--dataset", choices=["synthetic", "mvsec"], default="mvsec")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--raw-root", type=Path, default=None, help="Racine des HDF5 bruts MVSEC, ex: ~/datasets/MVSEC/hdf5")
    parser.add_argument("--raw-scenario", default=None, help="Scenario brut MVSEC, ex: indoor_flying")
    parser.add_argument("--sequences", default=None, help="Exemple: 1 ou 1,2")
    parser.add_argument("--output-dir", type=Path, default=Path("augmentation_outputs"))
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--sample-stride", type=int, default=100)
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset(args)
    sample_indices = [
        args.start_index + idx * args.sample_stride
        for idx in range(args.num_samples)
        if args.start_index + idx * args.sample_stride < len(dataset)
    ]

    print(f"Saving augmentation figures to {args.output_dir}")
    print(f"Samples: {sample_indices}")

    for sample_index in sample_indices:
        x, y = dataset[sample_index]
        x_mirror, y_mirror = mirror_sample(x, y)
        left_image, right_image = load_raw_images_for_sample(args, dataset, sample_index)

        output_path = args.output_dir / f"mirror_sample_{sample_index:05d}.png"
        save_augmentation_figure(
            x=x,
            y=y,
            x_mirror=x_mirror,
            y_mirror=y_mirror,
            output_path=output_path,
            title=f"Horizontal mirror augmentation - sample {sample_index}",
            left_image=left_image,
            right_image=right_image,
        )
        print(f"saved {output_path}")


if __name__ == "__main__":
    main()
