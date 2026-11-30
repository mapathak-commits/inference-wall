"""Generate the real images for Primer 3 with SDXL base on one A10G.

Writes PNGs and a manifest to OUT:
  steps/       noisy latent and predicted clean image at every denoising step
  forward/     the finished image with pixel-space noise added at rising levels
  seeds/       one prompt, four starting noises
  guidance/    one prompt and seed, four guidance scales
  nsteps/      one prompt and seed, four step counts
"""
import json
import os
import sys

import numpy as np
import torch
from diffusers import StableDiffusionXLPipeline
from PIL import Image

OUT = sys.argv[1] if len(sys.argv) > 1 else "/mnt/mpathak/diffusion-primer/out/images"
MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
PROMPT = "a lighthouse on a rocky cliff at sunset, waves crashing below, oil painting"
SEED = 7
SIZE = 1024
manifest = {"model": MODEL, "prompt": PROMPT, "size": SIZE, "runs": {}}

pipe = StableDiffusionXLPipeline.from_pretrained(
    MODEL, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
).to("cuda")
pipe.set_progress_bar_config(disable=True)
manifest["scheduler"] = type(pipe.scheduler).__name__


def gen(seed):
    return torch.Generator("cuda").manual_seed(seed)


def save(img, sub, name):
    d = os.path.join(OUT, sub)
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, name)
    img.save(p)
    return os.path.relpath(p, OUT)


@torch.no_grad()
def decode(latents):
    vae = pipe.vae
    vae.to(torch.float32)
    x = vae.decode(latents.to(torch.float32) / vae.config.scaling_factor).sample
    vae.to(torch.float16)
    x = (x / 2 + 0.5).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((x * 255).round().astype(np.uint8))


# 1. Every step: record the noisy latent and the scheduler's predicted clean latent.
record = []
orig_step = pipe.scheduler.step


def step_and_record(model_output, timestep, sample, *a, **kw):
    out = orig_step(model_output, timestep, sample, *a, **kw)
    sigma = float(pipe.scheduler.sigmas[pipe.scheduler.step_index - 1])
    x0 = out[1] if isinstance(out, tuple) else out.pred_original_sample
    record.append((sigma, sample.detach().clone(), x0.detach().clone()))
    return out


pipe.scheduler.step = step_and_record
N = 30
final = pipe(PROMPT, num_inference_steps=N, guidance_scale=7.0, generator=gen(SEED),
             height=SIZE, width=SIZE).images[0]
pipe.scheduler.step = orig_step
steps = []
for i, (sigma, noisy, x0) in enumerate(record):
    # Euler latents are x0 + sigma * noise; rescale to unit variance for display.
    nimg = decode(noisy / (sigma ** 2 + 1) ** 0.5)
    pimg = decode(x0)
    steps.append({"step": i + 1, "sigma": sigma,
                  "noisy": save(nimg, "steps", f"noisy_{i + 1:02d}.png"),
                  "pred": save(pimg, "steps", f"pred_{i + 1:02d}.png")})
manifest["runs"]["steps"] = {"num_steps": N, "guidance": 7.0, "seed": SEED,
                             "final": save(final, "steps", "final.png"), "steps": steps}

# 2. Forward process in pixel space, on the finished image.
rng = np.random.default_rng(0)
img = np.asarray(final).astype(np.float32) / 127.5 - 1
noise = rng.standard_normal(img.shape).astype(np.float32)
fwd = []
for keep in [1.0, 0.9, 0.7, 0.45, 0.2, 0.0]:
    x = np.sqrt(keep) * img + np.sqrt(1 - keep) * noise
    x = ((np.clip(x, -1, 1) + 1) * 127.5).round().astype(np.uint8)
    fwd.append({"signal_fraction": keep, "path": save(Image.fromarray(x), "forward", f"keep_{keep:.2f}.png")})
manifest["runs"]["forward"] = fwd

# 3. Seeds.
manifest["runs"]["seeds"] = []
for s in [7, 11, 23, 42]:
    im = pipe(PROMPT, num_inference_steps=30, guidance_scale=7.0, generator=gen(s),
              height=SIZE, width=SIZE).images[0]
    manifest["runs"]["seeds"].append({"seed": s, "path": save(im, "seeds", f"seed_{s}.png")})

# 4. Guidance scale.
manifest["runs"]["guidance"] = []
for g in [1.0, 3.0, 7.0, 15.0]:
    im = pipe(PROMPT, num_inference_steps=30, guidance_scale=g, generator=gen(SEED),
              height=SIZE, width=SIZE).images[0]
    manifest["runs"]["guidance"].append({"guidance": g, "path": save(im, "guidance", f"cfg_{g:g}.png")})

# 5. Step count.
manifest["runs"]["nsteps"] = []
for n in [2, 5, 10, 30]:
    im = pipe(PROMPT, num_inference_steps=n, guidance_scale=7.0, generator=gen(SEED),
              height=SIZE, width=SIZE).images[0]
    manifest["runs"]["nsteps"].append({"steps": n, "path": save(im, "nsteps", f"steps_{n}.png")})

with open(os.path.join(OUT, "manifest.json"), "w") as f:
    json.dump(manifest, f, indent=1)
print("IMAGES_DONE", OUT)
