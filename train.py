import argparse
import random
from pathlib import Path

import torch
from spikingjelly.clock_driven import functional, surrogate
from torch.utils.data import ConcatDataset, DataLoader, random_split

from losses import TotalLoss, mean_depth_error
from model import StereoSpike
from mvsec_data import ProcessedMVSECDataset, RandomHorizontalMirrorDataset, SyntheticStereoDepthDataset


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(requested_device):
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(requested_device)

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA est demande, mais torch.cuda.is_available() == False.")

    return device


def parse_sequence_list(value):
    if value is None or value == "":
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def build_loaders(args, device):
    pin_memory = device.type == "cuda"

    if args.dataset == "synthetic":
        dataset = SyntheticStereoDepthDataset(
            num_samples=args.synthetic_samples,
            height=args.height,
            width=args.width,
            seed=args.seed,
        )
        train_size = int(args.train_split * len(dataset))
        val_size = len(dataset) - train_size

        train_dataset, val_dataset = random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(args.seed),
        )

    elif args.dataset == "mvsec":
        if args.data_root is None:
            raise ValueError("--data-root est obligatoire avec --dataset mvsec")

        train_sequences = parse_sequence_list(args.train_sequences)
        val_sequences = parse_sequence_list(args.val_sequences)

        if train_sequences is not None:
            train_dataset = ProcessedMVSECDataset(
                args.data_root,
                sequences=train_sequences,
                limit=args.limit_train_samples,
            )
            if val_sequences is not None:
                val_dataset = ProcessedMVSECDataset(
                    args.data_root,
                    sequences=val_sequences,
                    limit=args.limit_val_samples,
                )
            else:
                val_dataset = train_dataset
        else:
            dataset = ProcessedMVSECDataset(args.data_root, limit=args.limit_train_samples)
            train_size = int(args.train_split * len(dataset))
            val_size = len(dataset) - train_size
            train_dataset, val_dataset = random_split(
                dataset,
                [train_size, val_size],
                generator=torch.Generator().manual_seed(args.seed),
            )
    else:
        raise ValueError(args.dataset)

    if args.mirror_augmentation:
        train_dataset = RandomHorizontalMirrorDataset(
            train_dataset,
            probability=args.mirror_probability,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=args.drop_last,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, val_loader


def unpack_model_output(output):
    if isinstance(output, tuple) and len(output) == 2:
        return output
    if isinstance(output, list):
        return output, None
    return [output], None


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, best_val_loss, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "best_val_loss": best_val_loss,
        "args": vars(args),
    }

    if scaler is not None:
        checkpoint["scaler_state"] = scaler.state_dict()

    torch.save(checkpoint, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])

    if optimizer is not None and "optimizer_state" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state"])

    if scheduler is not None and checkpoint.get("scheduler_state") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state"])

    if scaler is not None and "scaler_state" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler_state"])

    start_epoch = int(checkpoint.get("epoch", 0)) + 1
    best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))

    return start_epoch, best_val_loss


def autocast_context(use_amp):
    return torch.amp.autocast(device_type="cuda", enabled=use_amp)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp):
    model.train()
    total_loss = 0.0
    total_mde = 0.0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        functional.reset_net(model)
        optimizer.zero_grad(set_to_none=True)

        with autocast_context(use_amp):
            output = model(x_batch)
            predictions, spike_tensors = unpack_model_output(output)
            loss = criterion(predictions, y_batch, spike_tensors)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        if hasattr(model, "detach"):
            model.detach()

        final_pred = predictions[0].detach()
        total_loss += loss.item()
        total_mde += mean_depth_error(final_pred, y_batch).item()

    return total_loss / len(loader), total_mde / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp):
    model.eval()
    total_loss = 0.0
    total_mde = 0.0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device, non_blocking=True)
        y_batch = y_batch.to(device, non_blocking=True)

        functional.reset_net(model)

        with autocast_context(use_amp):
            output = model(x_batch)
            predictions, spike_tensors = unpack_model_output(output)
            loss = criterion(predictions, y_batch, spike_tensors)

        if hasattr(model, "detach"):
            model.detach()

        final_pred = predictions[0]
        total_loss += loss.item()
        total_mde += mean_depth_error(final_pred, y_batch).item()

    return total_loss / len(loader), total_mde / len(loader)


def parse_args():
    parser = argparse.ArgumentParser(description="Train StereoSpike.")

    parser.add_argument("--dataset", choices=["synthetic", "mvsec"], default="synthetic")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--train-sequences", default=None, help="Exemple: 1,2")
    parser.add_argument("--val-sequences", default=None, help="Exemple: 2")
    parser.add_argument("--limit-train-samples", type=int, default=None)
    parser.add_argument("--limit-val-samples", type=int, default=None)

    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--resume", type=Path, default=None)

    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--val-batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    parser.add_argument("--mirror-augmentation", action="store_true")
    parser.add_argument("--mirror-probability", type=float, default=0.5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--scale-weights", default="1,1,1,1")
    parser.add_argument("--penalize-spikes", action="store_true")
    parser.add_argument("--spike-beta", type=float, default=1.0)
    parser.add_argument("--multiply-factor", type=float, default=1.0)

    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, ...")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action="store_true", help="Active mixed precision sur GPU.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--drop-last", action="store_true")

    parser.add_argument("--synthetic-samples", type=int, default=40)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--train-split", type=float, default=0.8)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--scheduler", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)

    device = get_device(args.device)
    use_amp = args.amp and device.type == "cuda"

    if device.type == "cuda":
        print(f"Device: {device} | GPU: {torch.cuda.get_device_name(device)}")
    else:
        print(f"Device: {device}")

    train_loader, val_loader = build_loaders(args, device)

    scale_weights = tuple(float(value) for value in args.scale_weights.split(","))
    criterion = TotalLoss(
        alpha=args.alpha,
        scale_weights=scale_weights,
        penalize_spikes=args.penalize_spikes,
        beta=args.spike_beta,
    )
    model = StereoSpike(
        surrogate_function=surrogate.ATan(),
        multiply_factor=args.multiply_factor,
        v_threshold=1.0,
        v_reset=0.0,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr,
        betas=(args.beta1, args.beta2),
        weight_decay=args.weight_decay,
    )
    scheduler = None
    if args.scheduler:
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[8, 42, 60],
            gamma=0.5,
        )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    start_epoch = 1
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    if args.resume is not None:
        start_epoch, best_val_loss = load_checkpoint(args.resume, model, optimizer, scheduler, scaler, device)
        for group in optimizer.param_groups:
            group["weight_decay"] = args.weight_decay
        print(f"Checkpoint repris depuis {args.resume} | prochaine epoch: {start_epoch}")

    best_path = args.checkpoint_dir / "best_stereospike.pth"
    last_path = args.checkpoint_dir / "last_stereospike.pth"

    print(
        f"Dataset: {args.dataset} | epochs: {args.epochs} | batch_size: {args.batch_size} | "
        f"train batches: {len(train_loader)} | val batches: {len(val_loader)} | amp: {use_amp} | "
        f"weight_decay: {args.weight_decay} | early_stop_patience: {args.early_stopping_patience} | "
        f"mirror_aug: {args.mirror_augmentation} p={args.mirror_probability}"
    )
    print(f"Trainable params: {model.count_trainable_params():,}")

    for epoch in range(start_epoch, args.epochs + 1):
        train_loss, train_mde = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_amp
        )
        val_loss, val_mde = evaluate(model, val_loader, criterion, device, use_amp)

        if scheduler is not None:
            scheduler.step()

        improved = val_loss < (best_val_loss - args.early_stopping_min_delta)
        if improved:
            best_val_loss = val_loss
            epochs_without_improvement = 0
            save_checkpoint(best_path, model, optimizer, scheduler, scaler, epoch, best_val_loss, args)
        else:
            epochs_without_improvement += 1

        save_checkpoint(last_path, model, optimizer, scheduler, scaler, epoch, best_val_loss, args)

        if args.save_every > 0 and epoch % args.save_every == 0:
            epoch_path = args.checkpoint_dir / f"epoch_{epoch:04d}.pth"
            save_checkpoint(epoch_path, model, optimizer, scheduler, scaler, epoch, best_val_loss, args)

        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss: {train_loss:.4f} | train MDE: {train_mde:.4f} | "
            f"val loss: {val_loss:.4f} | val MDE: {val_mde:.4f} | "
            f"best val: {best_val_loss:.4f} | "
            f"no improve: {epochs_without_improvement}/{args.early_stopping_patience}"
        )

        if (
            args.early_stopping_patience > 0
            and epochs_without_improvement >= args.early_stopping_patience
        ):
            print(
                "Early stopping: validation loss did not improve for "
                f"{args.early_stopping_patience} epochs. "
                f"Best checkpoint: {best_path}"
            )
            break


if __name__ == "__main__":
    main()
