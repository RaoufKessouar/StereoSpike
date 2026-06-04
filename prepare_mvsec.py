import argparse
from pathlib import Path

import numpy as np


FRAME_H = 260
FRAME_W = 346


SEQUENCE_FRAMES = {
    "indoor_flying": {
        "1": (139, 1201),
        "2": (159, 1581),
        "3": (124, 1816),
        "4": (90, 360),
    }
}


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare MVSEC HDF5 files for StereoSpike.")
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--scenario", default="indoor_flying")
    parser.add_argument("--sequences", nargs="+", default=["1", "2"])
    parser.add_argument("--window-ms", type=float, default=50.0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--rectify", action="store_true")
    parser.add_argument("--fill-holes", action="store_true")
    parser.add_argument("--compression", default="lzf", choices=["lzf", "gzip", "none"])
    return parser.parse_args()


def find_calibration_dir(raw_sequence_dir, scenario):
    candidates = [
        raw_sequence_dir / f"{scenario}_calib",
        raw_sequence_dir.parent / f"{scenario}_calib",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def load_rectification_maps(calib_dir, scenario):
    left_x = np.loadtxt(calib_dir / f"{scenario}_left_x_map.txt")
    left_y = np.loadtxt(calib_dir / f"{scenario}_left_y_map.txt")
    right_x = np.loadtxt(calib_dir / f"{scenario}_right_x_map.txt")
    right_y = np.loadtxt(calib_dir / f"{scenario}_right_y_map.txt")
    return (left_x, left_y), (right_x, right_y)


def rectify_events(events, x_map, y_map):
    x = events[:, 0].astype(np.int64)
    y = events[:, 1].astype(np.int64)

    valid = (x >= 0) & (x < x_map.shape[1]) & (y >= 0) & (y < x_map.shape[0])
    events = events[valid].copy()
    x = x[valid]
    y = y[valid]

    events[:, 0] = np.rint(x_map[y, x])
    events[:, 1] = np.rint(y_map[y, x])

    valid = (
        (events[:, 0] >= 0)
        & (events[:, 0] < FRAME_W)
        & (events[:, 1] >= 0)
        & (events[:, 1] < FRAME_H)
    )
    return events[valid]


def maybe_fill_depth_holes(depths):
    try:
        from skimage import morphology
    except ImportError as exc:
        raise ImportError("Installe scikit-image ou retire --fill-holes.") from exc

    filled = depths.copy()
    for idx in range(filled.shape[0]):
        filled[idx] = morphology.area_closing(filled[idx], area_threshold=24)
    return filled


def bin_events(events, start_ts, end_ts):
    frame = np.zeros((2, FRAME_H, FRAME_W), dtype=np.uint16)

    if len(events) == 0:
        return frame

    timestamps = events[:, 2]
    start_idx = np.searchsorted(timestamps, start_ts, side="left")
    end_idx = np.searchsorted(timestamps, end_ts, side="right")
    selected = events[start_idx:end_idx]

    if len(selected) == 0:
        return frame

    x = selected[:, 0].astype(np.int64)
    y = selected[:, 1].astype(np.int64)
    p = selected[:, 3]

    valid = (x >= 0) & (x < FRAME_W) & (y >= 0) & (y < FRAME_H)
    x = x[valid]
    y = y[valid]
    p = p[valid]

    pol_channel = np.where(p > 0, 0, 1).astype(np.int64)
    np.add.at(frame, (pol_channel, y, x), 1)

    return frame


def prepare_sequence(args, sequence):
    import h5py

    raw_sequence_dir = args.raw_root / args.scenario
    data_path = raw_sequence_dir / f"{args.scenario}{sequence}_data.hdf5"
    gt_path = raw_sequence_dir / f"{args.scenario}{sequence}_gt.hdf5"

    if not data_path.exists() or not gt_path.exists():
        print(f"SKIP sequence {sequence}: fichiers manquants")
        print(f"  data: {data_path}")
        print(f"  gt  : {gt_path}")
        return

    output_dir = args.output_root / args.scenario
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.scenario}{sequence}.h5"

    print(f"\n=== Preparing {args.scenario}{sequence} ===")
    print(f"data: {data_path}")
    print(f"gt  : {gt_path}")
    print(f"out : {output_path}")

    with h5py.File(data_path, "r") as data_h5, h5py.File(gt_path, "r") as gt_h5:
        depths = np.asarray(gt_h5["davis"]["left"]["depth_image_rect"], dtype=np.float32)
        depth_ts = np.asarray(gt_h5["davis"]["left"]["depth_image_rect_ts"], dtype=np.float64)

        start_idx, end_idx = SEQUENCE_FRAMES[args.scenario][str(sequence)]
        depths = depths[start_idx:end_idx]
        depth_ts = depth_ts[start_idx:end_idx]

        if args.max_samples is not None:
            depths = depths[:args.max_samples]
            depth_ts = depth_ts[:args.max_samples]

        if args.fill_holes:
            depths = maybe_fill_depth_holes(depths)

        depths[depths <= 0] = np.nan
        depths = depths[:, None, :, :]

        left_events = np.asarray(data_h5["davis"]["left"]["events"], dtype=np.float64)
        right_events = np.asarray(data_h5["davis"]["right"]["events"], dtype=np.float64)

    if args.rectify:
        calib_dir = find_calibration_dir(raw_sequence_dir, args.scenario)
        if calib_dir is None:
            raise FileNotFoundError(
                "Rectification demandee, mais dossier calibration introuvable. "
                "Retire --rectify ou ajoute indoor_flying_calib."
            )
        (left_x, left_y), (right_x, right_y) = load_rectification_maps(calib_dir, args.scenario)
        left_events = rectify_events(left_events, left_x, left_y)
        right_events = rectify_events(right_events, right_x, right_y)

    left_events = left_events[np.argsort(left_events[:, 2])]
    right_events = right_events[np.argsort(right_events[:, 2])]

    dt = args.window_ms / 1000.0
    compression = None if args.compression == "none" else args.compression

    with h5py.File(output_path, "w") as out_h5:
        events_ds = out_h5.create_dataset(
            "events",
            shape=(len(depth_ts), 1, 4, FRAME_H, FRAME_W),
            dtype=np.uint16,
            compression=compression,
            chunks=(1, 1, 4, FRAME_H, FRAME_W),
        )
        depth_ds = out_h5.create_dataset(
            "depth",
            data=depths.astype(np.float32),
            dtype=np.float32,
            compression=compression,
            chunks=(1, 1, FRAME_H, FRAME_W),
        )
        out_h5.create_dataset("timestamps", data=depth_ts)

        out_h5.attrs["scenario"] = args.scenario
        out_h5.attrs["sequence"] = str(sequence)
        out_h5.attrs["window_ms"] = args.window_ms
        out_h5.attrs["rectified"] = bool(args.rectify)
        out_h5.attrs["shape"] = "(N, 1, 4, 260, 346)"

        for idx, ts in enumerate(depth_ts):
            start_ts = ts - dt
            end_ts = ts

            left_frame = bin_events(left_events, start_ts, end_ts)
            right_frame = bin_events(right_events, start_ts, end_ts)
            stereo_frame = np.concatenate([left_frame, right_frame], axis=0)

            events_ds[idx, 0] = stereo_frame

            if (idx + 1) % 100 == 0 or idx + 1 == len(depth_ts):
                print(f"  {idx + 1}/{len(depth_ts)} samples")

        depth_ds.attrs["invalid_value"] = "NaN"

    print(f"OK: {output_path}")


def main():
    args = parse_args()
    for sequence in args.sequences:
        prepare_sequence(args, sequence)


if __name__ == "__main__":
    main()
