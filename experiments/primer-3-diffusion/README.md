# Primer 3: diffusion examples

The images and text examples in "How diffusion models make images and text", generated on one
A10G (23 GB).

| File | What it does |
|---|---|
| `gen_images.py` | SDXL base 1.0: one 30-step run recording the noisy latent and the predicted clean latent at every step, the forward-noise strip, and the seed, guidance, and step-count sweeps |
| `gen_text.py` | LLaDA-8B-Instruct with the reference low-confidence remasking sampler, recording the committed tokens and the model's guesses at every step |
| `render_figs.py` | renders every `primer3-*` figure in `assets/figures/`, including the three schematics |
| `results/text/*.json` | the raw per-step text traces behind the text figures and the few-steps table |
| `results/images_manifest.json` | settings and file list for the image runs; the PNGs themselves are not checked in |

## Run

```bash
python -m venv venv && venv/bin/pip install torch "diffusers>=0.31" "transformers>=4.44,<5" accelerate safetensors pillow matplotlib numpy
venv/bin/python gen_images.py out/images
venv/bin/python gen_text.py out/text
venv/bin/python render_figs.py out/images out/text ../../assets/figures
```

`gen_text.py` loads LLaDA with `trust_remote_code=True`, which runs the model code published in
the `GSAI-ML/LLaDA-8B-Instruct` repository. Seeds are fixed, so `gen_images.py` reproduces the
same images on the same software versions; the text sampler is greedy and deterministic.
Versions used: torch 2.11.0+cu128, diffusers 0.39.0, transformers 4.57.6.
