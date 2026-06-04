import argparse
from pathlib import Path

import numpy as np
import torch
from spikingjelly.clock_driven import functional, surrogate

from model import StereoSpike
from mvsec_data import ProcessedMVSECDataset, SyntheticStereoDepthDataset
from viz import save_multiscale_prediction_figure, save_prediction_figure


def parse_sequence_list(value):
    if value is None or value == "":
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def get_device(requested_device):
    if requested_device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested_device)


def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state"] if "model_state" in checkpoint else checkpoint
    model.load_state_dict(state_dict)


def build_dataset(args):
    if args.dataset == "synthetic":
        return SyntheticStereoDepthDataset(
            num_samples=max(args.num_samples + args.start_index, 1),
            height=args.height,
            width=args.width,
            seed=args.seed,
        )

    sequences = parse_sequence_list(args.sequences)
    return ProcessedMVSECDataset(args.data_root, sequences=sequences, limit=args.limit_samples)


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
        return None, None, {}

    import h5py

    images = {}
    meta = {"raw_file": str(raw_file), "timestamp": float(timestamp)}
    with h5py.File(raw_file, "r") as h5:
        for camera in ("left", "right"):
            camera_group = h5["davis"][camera]
            if "image_raw" not in camera_group or "image_raw_ts" not in camera_group:
                images[camera] = None
                meta[f"{camera}_image_index"] = None
                meta[f"{camera}_image_ts"] = None
                continue

            image_ts = camera_group["image_raw_ts"][:]
            nearest_index = int(np.argmin(np.abs(image_ts - timestamp)))
            images[camera] = camera_group["image_raw"][nearest_index]
            meta[f"{camera}_image_index"] = nearest_index
            meta[f"{camera}_image_ts"] = float(image_ts[nearest_index])

    return images["left"], images["right"], meta


def load_raw_images_for_sample(args, dataset, sample_index):
    if args.dataset != "mvsec" or args.raw_root is None:
        return None, None, {}

    processed_file, timestamp = _read_processed_timestamp(dataset, sample_index)
    raw_file = _find_raw_mvsec_file(args.raw_root, processed_file, args.raw_scenario)
    return _nearest_raw_images(raw_file, timestamp)


def parse_args():
    parser = argparse.ArgumentParser(description="Visualize StereoSpike predictions.")
    parser.add_argument("--dataset", choices=["synthetic", "mvsec"], default="mvsec")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--raw-root", type=Path, default=None, help="Racine des HDF5 bruts MVSEC, ex: ~/datasets/MVSEC/hdf5")
    parser.add_argument("--raw-scenario", default=None, help="Scenario brut MVSEC, ex: indoor_flying")
    parser.add_argument("--sequences", default=None, help="Exemple: 1 ou 1,2")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("viz_outputs"))
    parser.add_argument("--num-samples", type=int, default=8)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--sample-stride", type=int, default=1, help="Ecart entre deux samples visualises.")
    parser.add_argument("--debug-timestamps", action="store_true")
    parser.add_argument("--limit-samples", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device(args.device)
    use_amp = args.amp and device.type == "cuda"

    dataset = build_dataset(args)

    model = StereoSpike(surrogate_function=surrogate.ATan()).to(device)
    if args.checkpoint is not None:
        load_checkpoint(model, args.checkpoint, device)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("No checkpoint provided: using random model weights.")

    model.eval()

    sample_indices = [
        args.start_index + idx * args.sample_stride
        for idx in range(args.num_samples)
        if args.start_index + idx * args.sample_stride < len(dataset)
    ]
    print(f"Saving visualizations to {args.output_dir}")
    print(f"Samples: {sample_indices}")

    for sample_index in sample_indices:
        x, target = dataset[sample_index]
        x_batch = x.unsqueeze(0).to(device)
        left_image, right_image, raw_meta = load_raw_images_for_sample(args, dataset, sample_index)

        if args.debug_timestamps and raw_meta:
            print(
                "sample",
                sample_index,
                "| ts",
                f"{raw_meta.get('timestamp', float('nan')):.6f}",
                "| left image",
                raw_meta.get("left_image_index"),
                f"ts={raw_meta.get('left_image_ts')}",
                "| right image",
                raw_meta.get("right_image_index"),
                f"ts={raw_meta.get('right_image_ts')}",
            )

        functional.reset_net(model)

        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            predictions, _ = model(x_batch)

        final_prediction = predictions[0][0]

        figure_path = args.output_dir / f"sample_{sample_index:05d}.png"
        save_prediction_figure(
            events=x,
            prediction=final_prediction,
            target=target,
            output_path=figure_path,
            title=f"Sample {sample_index}",
            left_image=left_image,
            right_image=right_image,
        )

        multiscale_path = args.output_dir / f"sample_{sample_index:05d}_multiscale.png"
        save_multiscale_prediction_figure(
            predictions=[prediction[0] for prediction in predictions],
            target=target,
            output_path=multiscale_path,
            title=f"Sample {sample_index} - multiscale I-neurons",
        )

        print(f"saved {figure_path}")


if __name__ == "__main__":
    main()
