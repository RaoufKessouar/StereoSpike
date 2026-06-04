import numpy as np
import torch

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _to_numpy(tensor):
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def spike_histogram_rgb(events, camera="left"):
    """
    Transforme un histogramme de spikes en image RGB.

    events:
        (1, 4, H, W) ou (4, H, W)

    Convention des canaux:
        0: left ON
        1: left OFF
        2: right ON
        3: right OFF
    """
    events = _to_numpy(events)

    if events.ndim == 4:
        events = events[0]

    if camera == "left":
        on = events[0]
        off = events[1]
    elif camera == "right":
        on = events[2]
        off = events[3]
    else:
        raise ValueError("camera doit etre 'left' ou 'right'")

    image = np.zeros((on.shape[0], on.shape[1], 3), dtype=np.float32)

    on_mask = (on > 0) & (off == 0)
    off_mask = (on == 0) & (off > 0)
    both_mask = (on > 0) & (off > 0)

    image[on_mask] = [1.0, 0.0, 0.0]
    image[off_mask] = [0.0, 0.0, 1.0]
    image[both_mask] = [1.0, 0.1, 1.0]

    return image


def _normalize_grayscale(image, target_shape=None):
    image = _to_numpy(image).squeeze().astype(np.float32)

    if image.size == 0:
        return None

    if target_shape is not None and image.shape != target_shape:
        tensor = torch.from_numpy(image)[None, None]
        tensor = torch.nn.functional.interpolate(
            tensor,
            size=target_shape,
            mode="bilinear",
            align_corners=False,
        )
        image = tensor[0, 0].numpy()

    finite = np.isfinite(image)
    if not finite.any():
        return None

    vmin = float(np.nanpercentile(image[finite], 1))
    vmax = float(np.nanpercentile(image[finite], 99))
    if vmax <= vmin:
        vmax = vmin + 1.0

    image = np.clip((image - vmin) / (vmax - vmin), 0.0, 1.0)
    return image


def overlay_events_on_image(events, grayscale_image=None, camera="left", alpha=0.85):
    """
    Superpose les spikes ON/OFF sur l'image grayscale DAVIS correspondante.

    Si grayscale_image vaut None, on retombe sur l'histogramme de spikes seul.
    """
    event_rgb = spike_histogram_rgb(events, camera=camera)

    if grayscale_image is None:
        return event_rgb

    base = _normalize_grayscale(grayscale_image, target_shape=event_rgb.shape[:2])
    if base is None:
        return event_rgb

    overlay = np.repeat(base[..., None], 3, axis=2)
    event_mask = event_rgb.sum(axis=2) > 0
    overlay[event_mask] = (1.0 - alpha) * overlay[event_mask] + alpha * event_rgb[event_mask]
    return np.clip(overlay, 0.0, 1.0)


def mask_invalid_depth(prediction, target):
    prediction = _to_numpy(prediction).squeeze()
    target = _to_numpy(target).squeeze()

    valid = np.isfinite(target) & (target > 0)
    prediction = prediction.astype(np.float32)
    target = target.astype(np.float32)

    prediction[~valid] = np.nan
    target[~valid] = np.nan

    error = np.abs(prediction - target)
    return prediction, target, error


def _shared_depth_limits(prediction, target):
    values = np.concatenate([prediction[np.isfinite(prediction)], target[np.isfinite(target)]])

    if values.size == 0:
        return 0.0, 1.0

    vmin = float(np.nanpercentile(values, 2))
    vmax = float(np.nanpercentile(values, 98))

    if vmin == vmax:
        vmax = vmin + 1.0

    return vmin, vmax


def save_prediction_figure(
    events,
    prediction,
    target,
    output_path,
    title=None,
    left_image=None,
    right_image=None,
):
    """
    Sauvegarde une figure de synthese:
        left events | right events | prediction | ground truth | absolute error
    """
    left_events = overlay_events_on_image(events, left_image, camera="left")
    right_events = overlay_events_on_image(events, right_image, camera="right")
    prediction, target, error = mask_invalid_depth(prediction, target)
    depth_vmin, depth_vmax = _shared_depth_limits(prediction, target)

    error_values = error[np.isfinite(error)]
    error_vmax = float(np.nanpercentile(error_values, 98)) if error_values.size else 1.0
    if error_vmax <= 0:
        error_vmax = 1.0

    fig, axes = plt.subplots(1, 5, figsize=(17, 4), constrained_layout=True)

    if title:
        fig.suptitle(title, fontsize=12)

    axes[0].imshow(left_events)
    axes[0].set_title("Left image + events" if left_image is not None else "Left events")
    axes[0].axis("off")

    axes[1].imshow(right_events)
    axes[1].set_title("Right image + events" if right_image is not None else "Right events")
    axes[1].axis("off")

    im_pred = axes[2].imshow(prediction, cmap="viridis", vmin=depth_vmin, vmax=depth_vmax)
    axes[2].set_title("Prediction")
    axes[2].axis("off")
    fig.colorbar(im_pred, ax=axes[2], fraction=0.046, pad=0.04)

    im_gt = axes[3].imshow(target, cmap="viridis", vmin=depth_vmin, vmax=depth_vmax)
    axes[3].set_title("Ground truth")
    axes[3].axis("off")
    fig.colorbar(im_gt, ax=axes[3], fraction=0.046, pad=0.04)

    im_err = axes[4].imshow(error, cmap="magma", vmin=0.0, vmax=error_vmax)
    axes[4].set_title("Absolute error")
    axes[4].axis("off")
    fig.colorbar(im_err, ax=axes[4], fraction=0.046, pad=0.04)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def save_multiscale_prediction_figure(predictions, target, output_path, title=None):
    """
    Sauvegarde les 4 predictions multi-echelles accumulees par les I-neurons.
    Dans notre implementation, elles sont toutes ramenees a la taille finale.
    """
    target = _to_numpy(target).squeeze()
    valid = np.isfinite(target) & (target > 0)

    maps = []
    for prediction in predictions:
        prediction = _to_numpy(prediction).squeeze().astype(np.float32)
        prediction[~valid] = np.nan
        maps.append(prediction)

    maps.append(np.where(valid, target, np.nan))

    values = np.concatenate([m[np.isfinite(m)] for m in maps if np.isfinite(m).any()])
    vmin = float(np.nanpercentile(values, 2)) if values.size else 0.0
    vmax = float(np.nanpercentile(values, 98)) if values.size else 1.0
    if vmin == vmax:
        vmax = vmin + 1.0

    fig, axes = plt.subplots(1, 5, figsize=(17, 4), constrained_layout=True)
    if title:
        fig.suptitle(title, fontsize=12)

    names = ["depth1", "depth2", "depth3", "depth4", "ground truth"]
    for ax, name, depth_map in zip(axes, names, maps):
        im = ax.imshow(depth_map, cmap="viridis", vmin=vmin, vmax=vmax)
        ax.set_title(name)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)
