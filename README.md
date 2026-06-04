# StereoSpike - Personal Implementation

This repository contains a personal PyTorch/SpikingJelly implementation inspired by the paper:

**StereoSpike: Depth Learning with a Spiking Neural Network**  
Ulysse Rançon, Javier Cuadrado-Anibarro, Benoit R. Cottereau, Timothée Masquelier  
arXiv: https://arxiv.org/abs/2109.13751  
DOI: https://doi.org/10.1109/ACCESS.2022.3226484

> This repository is not the official implementation of the authors.  
> It was developed as part of an internship project to understand, reproduce, and experiment with the main ideas of StereoSpike.

---

## Project Goal

The goal of this project is to estimate dense depth maps from stereo event-camera data using a Spiking Neural Network.

The implementation focuses on:

- understanding the StereoSpike architecture;
- building a U-Net-like spiking neural network;
- preprocessing MVSEC event-camera data;
- training the model in a supervised way;
- visualizing predictions, ground truth, and error maps;
- experimenting with regularization and data augmentation.

---

## Method Overview

The model takes stereo event histograms as input:

```text
Left camera  : ON / OFF events
Right camera : ON / OFF events
```

These are combined into a 4-channel tensor:

```text
[left ON, left OFF, right ON, right OFF]
```

The network predicts a dense depth map:

```text
input  : (B, 4, H, W)
output : (B, 1, H, W)
```

The architecture is inspired by a U-Net:

- encoder for spatial feature extraction;
- bottleneck with residual spiking blocks;
- decoder with skip connections;
- multi-scale readout;
- output I-neurons with infinite threshold to produce analog depth values.

---

## Implemented Components

### Model

Main files:

```text
blocks.py
model.py
losses.py
```

Implemented blocks include:

- separable convolution blocks;
- spiking IF neurons;
- residual spiking bottleneck;
- encoder-decoder architecture;
- multi-scale depth prediction;
- analog readout using output potentials.

---

### MVSEC Preprocessing

Main files:

```text
prepare_mvsec.py
mvsec_data.py
```

The preprocessing step converts raw MVSEC HDF5 files into tensors usable for training.

It performs:

- loading of left/right event streams;
- binning of events into temporal windows;
- construction of stereo spike histograms;
- alignment with ground-truth depth maps;
- saving processed tensors for faster training.

The dataset files are not included in this repository because they are large.

---

### Training

Main file:

```text
train.py
```

The training pipeline includes:

- supervised training on processed MVSEC data;
- scale-invariant depth loss;
- gradient matching loss;
- Adam optimizer;
- optional weight decay;
- learning-rate scheduler;
- early stopping;
- checkpoint saving;
- mixed precision training with AMP.

---

### Visualization

Main files:

```text
viz.py
visualize.py
visualize_augmentation.py
plot_training_curves.py
```

Visualization scripts allow:

- displaying input event histograms;
- overlaying events on grayscale camera images;
- comparing prediction and ground truth;
- plotting absolute error maps;
- visualizing multi-scale predictions;
- plotting training and validation curves;
- checking data augmentation effects.

---

## Data

This project uses the MVSEC dataset:

**Multi Vehicle Stereo Event Camera Dataset**  
https://daniilidis-group.github.io/mvsec/

Expected raw structure:

```text
datasets/
└── MVSEC/
    └── hdf5/
        └── indoor_flying/
            ├── indoor_flying1_data.hdf5
            ├── indoor_flying1_gt.hdf5
            ├── indoor_flying2_data.hdf5
            └── indoor_flying2_gt.hdf5
```

Processed data is generated separately and is not tracked by Git.

---

## Example Workflow

### 1. Preprocess MVSEC

```bash
python prepare_mvsec.py \
  --raw-root ~/datasets/MVSEC/hdf5 \
  --output-root ~/datasets/MVSEC/processed/indoor_flying
```

### 2. Train

```bash
python train.py \
  --dataset mvsec \
  --data-root ~/datasets/MVSEC/processed/indoor_flying \
  --train-sequences 2 \
  --val-sequences 1 \
  --epochs 70 \
  --batch-size 1 \
  --device cuda \
  --amp \
  --scheduler
```

### 3. Visualize predictions

```bash
python visualize.py \
  --dataset mvsec \
  --data-root ~/datasets/MVSEC/processed/indoor_flying \
  --checkpoint ~/checkpoints/stereospike/best_stereospike.pth \
  --output-dir ~/figures/stereospike \
  --num-samples 8 \
  --device cuda
```

---

## Notes

This implementation was developed progressively for learning and experimentation.

Some parts are intentionally simplified compared to the original paper and the official implementation, especially around:

- exact dataset preprocessing;
- full temporal event representation;
- neuromorphic hardware constraints;
- advanced event-based data augmentation.

The repository mainly aims to reproduce the core mechanism and provide a clear experimental base.

---

## Credits

Scientific credit goes to the authors of the original StereoSpike paper:

```bibtex
@article{rancon2022stereospike,
  title={StereoSpike: Depth Learning with a Spiking Neural Network},
  author={Rançon, Ulysse and Cuadrado-Anibarro, Javier and Cottereau, Benoit R. and Masquelier, Timothée},
  journal={IEEE Access},
  year={2022},
  doi={10.1109/ACCESS.2022.3226484}
}
```

This repository is a personal reimplementation for research and educational purposes.