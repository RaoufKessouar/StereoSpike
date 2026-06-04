import torch
import torch.nn as nn
import torch.nn.functional as F


def _valid_mask(target):
    return torch.isfinite(target) & (target > 0)


def scale_invariant_loss(pred, target):
    mask = _valid_mask(target)

    if mask.sum() == 0:
        return pred.sum() * 0.0

    residual = pred - target
    residual = residual[mask]
    n = residual.numel()

    mse_term = torch.sum(residual ** 2) / n
    scale_term = torch.sum(residual) ** 2 / (n ** 2)

    return mse_term - scale_term


def gradient_matching_loss(pred, target):
    """
    Version proche du repo officiel : gradient du residual avec filtres Sobel.
    """
    mask = _valid_mask(target)

    if mask.sum() == 0:
        return pred.sum() * 0.0

    residual = pred - target
    residual = torch.where(mask, residual, torch.zeros_like(residual))

    sobel_x = pred.new_tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]]).view(1, 1, 3, 3)
    sobel_y = pred.new_tensor([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]).view(1, 1, 3, 3)

    grad_x = F.conv2d(residual, sobel_x, stride=1, padding=1)
    grad_y = F.conv2d(residual, sobel_y, stride=1, padding=1)

    return torch.mean(torch.abs(grad_x[mask]) + torch.abs(grad_y[mask]))


def multiscale_scale_invariant_loss(predictions, target, scale_weights):
    total = 0.0
    for weight, pred in zip(scale_weights, predictions):
        resized_target = target
        if pred.shape[-2:] != target.shape[-2:]:
            resized_target = F.interpolate(target, size=pred.shape[-2:], mode="bilinear", align_corners=False)
        total = total + weight * scale_invariant_loss(pred, resized_target)
    return total


def multiscale_gradient_matching_loss(predictions, target, scale_weights):
    total = 0.0
    for weight, pred in zip(scale_weights, predictions):
        resized_target = target
        if pred.shape[-2:] != target.shape[-2:]:
            resized_target = F.interpolate(target, size=pred.shape[-2:], mode="bilinear", align_corners=False)
        total = total + weight * gradient_matching_loss(pred, resized_target)
    return total


def spike_penalization_loss(spike_tensors):
    total = 0.0
    for spike_tensor in spike_tensors:
        total = total + torch.sum(spike_tensor ** 2) / (2 * spike_tensor.numel())
    return total


class TotalLoss(nn.Module):
    """
    Loss totale de StereoSpike :
        L = multiscale scale-invariant + alpha * multiscale gradient matching

    Optionnellement :
        + beta * penalisation de l'activite de spikes
    """
    def __init__(self, alpha=0.5, scale_weights=(1.0, 1.0, 1.0, 1.0), penalize_spikes=False, beta=1.0):
        super().__init__()
        self.alpha = alpha
        self.scale_weights = scale_weights
        self.penalize_spikes = penalize_spikes
        self.beta = beta

    def forward(self, predictions, target, spike_tensors=None):
        if not isinstance(predictions, (list, tuple)):
            predictions = [predictions]

        weights = self.scale_weights[:len(predictions)]
        loss = multiscale_scale_invariant_loss(predictions, target, weights)
        loss = loss + self.alpha * multiscale_gradient_matching_loss(predictions, target, weights)

        if self.penalize_spikes and spike_tensors is not None:
            loss = loss + self.beta * spike_penalization_loss(spike_tensors)

        return loss


def mean_depth_error(pred, target):
    mask = _valid_mask(target)

    if mask.sum() == 0:
        return pred.sum() * 0.0

    return torch.abs(pred[mask] - target[mask]).mean()
