# Deep Generative Modeling of InSAR Noise

This repository provides TensorFlow implementations and pretrained checkpoints for **Pix2Pix-R3** and a **conditional denoising diffusion probabilistic model (conditional DDPM)**. Both models generate synthetic interferometric synthetic aperture radar (InSAR) noise conditioned on topography and a target noise intensity.

## Getting started

```bash
git clone https://github.com/xklinCNH/deep_generative_modeling_of_InSAR_noise.git
cd deep_generative_modeling_of_InSAR_noise
python -m pip install "tensorflow==2.15.*" numpy
```

The training code runs with TensorFlow 2.15. The checkpoints are included in the repository and are available at the paths below after a standard clone. No separate download or Git LFS setup is required.

| Model | EMA checkpoint | Non-EMA checkpoint |
| --- | --- | --- |
| Pix2Pix-R3 | [generator_ema_best_99.weights.h5](pix2pix_r3/saved_models/generator_ema_best_99.weights.h5) | [generator_best_99.weights.h5](pix2pix_r3/saved_models/generator_best_99.weights.h5) |
| Conditional DDPM | [denoiser_ema_best_116.weights.h5](c_ddpm/saved_models/denoiser_ema_best_116.weights.h5) | [denoiser_best_116.weights.h5](c_ddpm/saved_models/denoiser_best_116.weights.h5) |

## Note

The Sentinel-1 interferograms and associated digital elevation models (DEMs) used in this study are publicly available through LiCSAR. The processed InSAR noise data used to train and validate the two generative models can be provided upon request.

This repository provides the model definitions and pretrained weights for Pix2Pix-R3 and the conditional DDPM. Additional code will be released in future updates, and we are continuing to improve the documentation.
