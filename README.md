# Point-Cloud Compression — PyTorch Prototype

**Historical source snapshot:** [2024-07-17 (4587546)](https://github.com/abdullahsoomro/pt-tariq/commit/4587546a053fca0f6c280d837d3cf6098ea39d98). This README is a retrospective description of that revision, not a claim that documentation or deployment existed on that date.

Experimental neural point-cloud compression components. This repository contains two Python source files rather than a notebook or a standalone runnable package.

## Components
- [AE.py](AE.py): local point-cloud encoder/decoder, straight-through quantization, conditional probability model and rate-distortion loss.
- [train.py](train.py): loading patch datasets, local coordinate transforms, training, rate estimation and checkpointing.

## Pipeline
1. Load patches with a custom CompressDataset, optionally locate nearest sample points, convert patches to local coordinates.
2. Encode with SAPP/PointNet layers; map a latent vector into bounded symbols and round with a straight-through estimator.
3. Reconstruct local positions with a decoder and restore global coordinates. Estimate latent code probabilities conditioned on sampled coordinates and derive estimated bits per point.
4. Optimize Chamfer reconstruction distortion, enabling the rate penalty after the specified warm-up steps. Save autoencoder and probability-model checkpoints at intervals.

## Reproduction status
The code imports PyTorch, PyTorch3D and local `utils`, `dataset` and `args_file` modules that are not present in this repository. The training data, configs and weights are not included. The files are an implementation fragment, not a verified executable compressor or measured benchmark. Estimated bit rates are not actual encoded-file sizes; an entropy coder/decoder and separate evaluation would be required for deployment.

## Engineering progression
The prototype explores geometric representation learning, learned compression, quantization, rate-distortion tradeoffs and joint training—techniques that can be developed further in a complete point-cloud system.
