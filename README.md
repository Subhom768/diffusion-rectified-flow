# Diffusion Models and Rectified Flow

DDPM, DDIM, classifier and classifier-free guidance, DDIM inversion, latent flow matching and reflow, written in PyTorch.

![One-step samples before and after reflow](figures/reflow_one_step.jpg)

## Results

| Experiment | Result |
|---|---|
| DDPM U-Net on AFHQ-v2, 64×64 | 27.9M parameters, 112,000 steps |
| Best FID over 15 DDIM settings | 6.86 (1,000 steps, η = 1); real-data floor 1.36 |
| Classifier-free guidance, 100 ImageNet-64 classes | best FID 23.70 at w = 3 |
| Classifier guidance | best FID 48.25 at s = 5 |
| DDIM inversion error (MSE), 50 steps | 0.0224 plain, 0.0001 with fixed-point correction |
| One-step FID on WikiArt latents | 499.7 before reflow, 50.5 after |

FID uses 5,000 samples and Inception weights that differ from those in published work. Compare these values with each other, not with papers.

![FID against DDIM steps](figures/fid_vs_steps.png)
![FID against classifier accuracy](figures/guidance_tradeoff.png)
![DDPM samples](figures/ddpm_samples.jpg)

## Running it

```bash
pip install -r requirements.txt
jupyter lab diffusion_rectified_flow.ipynb
```

Put the datasets under `data/`: AFHQ-v2, a 100-class subset of ImageNet-64, and WikiArt. A CUDA GPU is needed for training. The saved outputs come from my original run. Cells were edited and rerun in places, so execution numbers are not in order.

The Stable Diffusion VAE architecture is written in the notebook and loads pretrained weights.

## References

- Ho et al. (2020), [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- Song et al. (2021), [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502)
- Ho and Salimans (2022), [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598)
- Liu et al. (2022), [Flow Straight and Fast: Rectified Flow](https://arxiv.org/abs/2209.03003)

## Notes

Written for the *Advanced Deep Representation Learning* course at the Indian Institute of Science, 2026. Datasets and checkpoints are not included.
