from pathlib import Path

import torch
from torch.utils.data import Dataset


class SyntheticStereoDepthDataset(Dataset):
    """
    Dataset temporaire pour verifier que le modele, la loss et la boucle
    d'entrainement fonctionnent avant de brancher MVSEC.
    """
    def __init__(self, num_samples=32, height=64, width=64, seed=0):
        super().__init__()
        self.samples = []

        generator = torch.Generator().manual_seed(seed)
        yy, xx = torch.meshgrid(
            torch.linspace(0.0, 1.0, height),
            torch.linspace(0.0, 1.0, width),
            indexing="ij",
        )

        for _ in range(num_samples):
            disparity = int(torch.randint(2, 8, (1,), generator=generator).item())

            left_on = (torch.rand(height, width, generator=generator) > 0.92).float()
            left_off = (torch.rand(height, width, generator=generator) > 0.94).float()

            right_on = torch.roll(left_on, shifts=-disparity, dims=1)
            right_off = torch.roll(left_off, shifts=-disparity, dims=1)

            event_noise = 0.03 * torch.rand(4, height, width, generator=generator)
            x = torch.stack([left_on, left_off, right_on, right_off], dim=0)
            x = torch.clamp(x + event_noise, min=0.0, max=1.0)

            base_depth = 1.0 + 4.0 / float(disparity + 1)
            target = base_depth + 0.8 * xx + 0.3 * yy
            target = target + 0.03 * torch.randn(height, width, generator=generator)
            target = target.unsqueeze(0).float()

            invalid_mask = torch.rand(1, height, width, generator=generator) < 0.03
            target = target.masked_fill(invalid_mask, float("nan"))

            self.samples.append((x.unsqueeze(0).float(), target))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


class RandomHorizontalMirrorDataset(Dataset):
    """
    Data augmentation par miroir horizontal.

    Elle suit l'idee utilisee par les auteurs : on retourne une scene
    horizontalement inversee en appliquant le meme flip aux histogrammes
    d'evenements stereo et a la carte de profondeur cible.

    Format attendu :
        x : (1, 4, H, W)
        y : (1, H, W)
    """
    def __init__(self, dataset, probability=0.5):
        super().__init__()
        if probability < 0.0 or probability > 1.0:
            raise ValueError("probability doit etre dans [0, 1].")

        self.dataset = dataset
        self.probability = float(probability)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        x, y = self.dataset[index]

        if torch.rand(()) < self.probability:
            x = torch.flip(x, dims=(-1,))
            y = torch.flip(y, dims=(-1,))

        return x, y


class ProcessedMVSECDataset(Dataset):
    """
    Charge les fichiers produits par prepare_mvsec.py.

    Chaque fichier HDF5 doit contenir :
        events : (N, 1, 4, H, W), uint16/float
        depth  : (N, 1, H, W), float32 avec NaN pour pixels invalides
    """
    def __init__(self, root, sequences=None, limit=None):
        super().__init__()
        self.root = Path(root)

        if sequences:
            wanted = {str(seq) for seq in sequences}
            files = [
                path for path in sorted(self.root.glob("*.h5"))
                if path.stem.replace("indoor_flying", "") in wanted
            ]
        else:
            files = sorted(self.root.glob("*.h5"))

        if not files:
            raise FileNotFoundError(f"Aucun fichier processed MVSEC trouve dans {self.root}")

        import h5py

        self.index = []
        for file_path in files:
            with h5py.File(file_path, "r") as h5:
                n_samples = int(h5["events"].shape[0])
            for sample_idx in range(n_samples):
                self.index.append((file_path, sample_idx))

        if limit is not None:
            self.index = self.index[:limit]

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        import h5py

        file_path, sample_idx = self.index[index]
        with h5py.File(file_path, "r") as h5:
            x = torch.from_numpy(h5["events"][sample_idx]).float()
            y = torch.from_numpy(h5["depth"][sample_idx]).float()
        return x, y
