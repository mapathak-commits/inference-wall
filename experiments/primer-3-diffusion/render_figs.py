#!/usr/bin/env python3
"""Render Primer 3 figures from the SDXL and LLaDA outputs written by gen_images.py / gen_text.py.

usage: render_figs.py <images_dir> <text_dir> <out_dir>

  primer3-forward.jpg        a finished image with noise added at rising levels
  primer3-generation.jpg     the canvas and the model's guess of the finished image, step by step
  primer3-denoising.gif      the canvas over all steps, as an animation
  primer3-seeds.jpg          one prompt, four starting noises
  primer3-guidance.jpg       one prompt and seed, four guidance scales
  primer3-steps.jpg          one prompt and seed, four step counts
  primer3-text-unmask.png    LLaDA filling a blank response, step by step
  primer3-text-blocks.png    the same, filled block by block
  primer3-d1-training.png    schematic: one training example
  primer3-d2-latent.png      schematic: text-to-image with latent diffusion
  primer3-d3-gpu.png         schematic: token by token versus one diffusion step
"""
import json
import os
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

IMG, TXT_DIR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
PAPER = "#faf7f2"
INK, SOFT, MUTED, LINE, FILL = "#1a2b45", "#52514e", "#8a8984", "#c9c7c1", "#ecebe6"
BLUE, GREEN, AMBER = "#2a78d6", "#1baf7a", "#e07a3f"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 11, "text.color": INK})
M = json.load(open(os.path.join(IMG, "manifest.json")))


def im(rel, size=None):
    x = Image.open(os.path.join(IMG, rel)).convert("RGB")
    return x.resize((size, size), Image.LANCZOS) if size else x


def strip(paths, labels, title, out, size=384, note=None):
    n = len(paths)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 3.5), dpi=170)
    fig.patch.set_facecolor(PAPER)
    for ax, p, lab in zip(axes, paths, labels):
        ax.imshow(im(p, size))
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_color(LINE)
        ax.set_xlabel(lab, fontsize=10.5, color=SOFT, labelpad=6)
    fig.suptitle(title, fontsize=12, fontweight="bold", x=0.012, ha="left", y=0.975)
    if note:
        fig.text(0.012, 0.875, note, fontsize=9, color=MUTED, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.85 if note else 0.92])
    fig.savefig(os.path.join(OUT, out), facecolor=PAPER, bbox_inches="tight", pad_inches=0.18,
                pil_kwargs={"quality": 85})
    plt.close(fig)
    print("wrote", out)


prompt_note = f'SDXL base 1.0, prompt: "{M["prompt"]}"'

# Forward process.
fwd = M["runs"]["forward"]
strip([f["path"] for f in fwd],
      ["clean image" if f["signal_fraction"] == 1 else
       ("pure noise" if f["signal_fraction"] == 0 else f'{round((1 - f["signal_fraction"]) * 100)}% noise')
       for f in fwd],
      "Training corrupts a real image by a random amount: the same picture at rising noise levels",
      "primer3-forward.jpg", note="Noise added in pixel space to an SDXL image, for illustration.")

# Generation: canvas row and guess row.
st = M["runs"]["steps"]["steps"]
pick = [1, 3, 6, 12, 20, 25, 30]
fig, axes = plt.subplots(2, len(pick), figsize=(2.6 * len(pick), 5.9), dpi=170)
fig.patch.set_facecolor(PAPER)
for j, k in enumerate(pick):
    s = st[k - 1]
    for i, key in enumerate(["noisy", "pred"]):
        ax = axes[i, j]
        ax.imshow(im(s[key], 384))
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_color(LINE)
        if i == 1:
            ax.set_xlabel(f"after step {k} of 30", fontsize=10.5, color=SOFT, labelpad=6)
axes[0, 0].set_ylabel("the canvas", fontsize=11, fontweight="bold", color=INK, labelpad=8)
axes[1, 0].set_ylabel("the model's guess\nof the finished image", fontsize=11, fontweight="bold", color=INK, labelpad=8)
fig.suptitle("Generation: the composition is settled in the first few steps, the detail in the last",
             fontsize=12, fontweight="bold", x=0.012, ha="left", y=0.985)
fig.text(0.012, 0.935, prompt_note + "; 30 steps, guidance 7. The canvas is the latent at that step, decoded.",
         fontsize=9, color=MUTED)
fig.tight_layout(rect=[0, 0, 1, 0.92])
fig.savefig(os.path.join(OUT, "primer3-generation.jpg"), facecolor=PAPER, bbox_inches="tight", pad_inches=0.18, pil_kwargs={"quality": 85})
plt.close(fig)
print("wrote primer3-generation.jpg")

# Animation of the canvas.
frames = [im(s["noisy"], 320) for s in st] + [im(M["runs"]["steps"]["final"], 320)] * 6
frames[0].save(os.path.join(OUT, "primer3-denoising.gif"), save_all=True, append_images=frames[1:],
               duration=[260] * len(st) + [400] * 6, loop=0, optimize=True)
print("wrote primer3-denoising.gif")

strip([r["path"] for r in M["runs"]["seeds"]], [f'seed {r["seed"]}' for r in M["runs"]["seeds"]],
      "Same prompt, four different starting noises: four different pictures", "primer3-seeds.jpg",
      note=prompt_note + "; 30 steps, guidance 7.")
strip([r["path"] for r in M["runs"]["guidance"]], [f'guidance {r["guidance"]:g}' for r in M["runs"]["guidance"]],
      "Same prompt and seed, rising guidance: from loosely prompted to overdone", "primer3-guidance.jpg",
      note=prompt_note + "; 30 steps, seed 7. Guidance 1 means the prompt is used without any extra push.")
strip([r["path"] for r in M["runs"]["nsteps"]], [f'{r["steps"]} steps' for r in M["runs"]["nsteps"]],
      "Same prompt and seed, more steps: too few leaves the picture unfinished", "primer3-steps.jpg",
      note=prompt_note + "; guidance 7, seed 7, default sampler.")


# Text: LLaDA unmasking.
def clean(piece):
    if piece.strip() in ("<|eot_id|>", "<|endoftext|>", "<|end_of_text|>"):
        return "(end)"
    return piece.replace("\n", " ")


def text_fig(name, out, title, rows=8):
    rec = json.load(open(os.path.join(TXT_DIR, name + ".json")))
    tr = rec["steps_trace"]
    idx = sorted(set(np.linspace(0, len(tr) - 1, rows).round().astype(int).tolist()))
    n = rec["gen_length"]
    per_line = 16
    fig_h = 0.9 + len(idx) * (0.36 * ((n + per_line - 1) // per_line) + 0.32)
    fig = plt.figure(figsize=(13, fig_h), dpi=170)
    fig.patch.set_facecolor(PAPER)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.set_xlim(0, 13); ax.set_ylim(fig_h, 0)
    ax.text(0.25, 0.42, title, fontsize=12, fontweight="bold", va="center")
    ax.text(0.25, 0.72, f'LLaDA-8B-Instruct, prompt: "{rec["question"]}"  ·  {n} positions, '
            f'{rec["steps"]} steps, block length {rec["block_length"]}', fontsize=9, color=MUTED, va="center")
    y = 1.15
    cw, ch = 0.69, 0.28
    for k in idx:
        t = tr[k]
        new = set(t["committed"])
        ax.text(0.25, y + 0.14, f"step {k + 1}", fontsize=9.5, color=SOFT, va="center", fontweight="bold")
        for p, tokn in enumerate(t["tokens"]):
            r, c = divmod(p, per_line)
            x0, y0 = 1.05 + c * (cw + 0.03), y + r * (ch + 0.08)
            blank = tokn == "[MASK]"
            fc = FILL if blank else ("#fbe3d4" if p in new else "#ffffff")
            ec = LINE if blank else (AMBER if p in new else "#9fb6cf")
            ax.add_patch(FancyBboxPatch((x0, y0), cw, ch, boxstyle="round,pad=0,rounding_size=0.05",
                                        fc=fc, ec=ec, lw=1))
            label = "" if blank else clean(tokn).strip() or "·"
            if len(label) > 11: label = label[:10] + "…"
            ax.text(x0 + cw / 2, y0 + ch / 2, label, fontsize=6.6 if len(label) > 8 else 7.3, ha="center", va="center",
                    color=INK if not blank else MUTED)
        y += ((n + per_line - 1) // per_line) * (ch + 0.08) + 0.32
    fig.savefig(os.path.join(OUT, out), facecolor=PAPER)
    plt.close(fig)
    print("wrote", out, "|", rec["final_text"])


text_fig("one_block", "primer3-text-unmask.png",
         "A text diffusion model fills a blank response: gray = still blank, amber = filled at this step, (end) = end of response")
text_fig("blocks", "primer3-text-blocks.png",
         "The same request filled in three blocks of 16, left to right, diffusion inside each block")


# Schematics.
def canvas(w=14, h=6.2):
    fig = plt.figure(figsize=(w, h), dpi=150)
    fig.patch.set_facecolor(PAPER)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_axis_off()
    ax.set_xlim(0, w); ax.set_ylim(h, 0)
    return fig, ax


def op(ax, x, y, w, h, label, sub=None, ec=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15",
                                fc="#ffffff", ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2 - (0.13 if sub else 0), label, ha="center", va="center",
            fontsize=11, fontweight="bold", color=INK)
    if sub:
        ax.text(x + w / 2, y + h / 2 + 0.22, sub, ha="center", va="center", fontsize=9, color=SOFT)


def arrow(ax, a, b, color=SOFT, rad=0.0, lw=1.4, style="-|>"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=13, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def thumb(ax, img, x, y, s, label=None):
    ax.imshow(img, extent=(x, x + s, y + s, y), zorder=2)
    ax.add_patch(plt.Rectangle((x, y), s, s, fill=False, ec=LINE, lw=1, zorder=3))
    if label:
        ax.text(x + s / 2, y + s + 0.25, label, ha="center", va="top", fontsize=9.5, color=SOFT)


def vec(ax, x, y, color, h=1.0, w=0.22):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=color, ec="none"))


clean_img = im(M["runs"]["steps"]["final"], 256)
noisy = im(next(f["path"] for f in fwd if abs(f["signal_fraction"] - 0.45) < 1e-6), 256)
rng = np.random.default_rng(1)
noise = Image.fromarray(((np.clip(rng.standard_normal((256, 256, 3)) * 0.5, -1, 1) + 1) * 127.5).astype(np.uint8))

# D1: one training example.
fig, ax = canvas(14, 5.6)
ax.text(0.5, 0.55, "One training example: corrupt a real image, ask the network what the corruption was",
        fontsize=13, fontweight="bold")
thumb(ax, clean_img, 0.6, 1.5, 2.0, "a real image")
op(ax, 3.3, 2.05, 1.3, 0.9, "ADD", "noise")
arrow(ax, (2.65, 2.5), (3.3, 2.5))
thumb(ax, noise, 3.45, 3.55, 1.0, None)
ax.text(3.95, 4.7, "random noise,\nrandom amount", ha="center", va="top", fontsize=9.5, color=SOFT)
arrow(ax, (3.95, 3.55), (3.95, 2.95))
thumb(ax, noisy, 5.3, 1.5, 2.0, "the noisy image")
arrow(ax, (4.6, 2.5), (5.3, 2.5))
op(ax, 7.95, 1.85, 2.3, 1.3, "DENOISING\nNETWORK")
ax.text(9.1, 1.62, "also told the noise level", ha="center", fontsize=9.5, color=SOFT)
arrow(ax, (7.35, 2.5), (7.95, 2.5))
thumb(ax, noise, 10.95, 1.7, 1.6, None)
ax.text(11.75, 1.55, "its guess of the noise", ha="center", fontsize=9.5, color=SOFT)
arrow(ax, (10.25, 2.5), (10.95, 2.5))
op(ax, 11.05, 4.0, 1.4, 0.8, "COMPARE", ec=AMBER)
arrow(ax, (11.75, 3.35), (11.75, 4.0))
arrow(ax, (4.5, 4.4), (11.05, 4.4), color=MUTED)
ax.text(7.8, 4.3, "the noise really added is known, so the guess can be checked exactly",
        ha="center", va="bottom", fontsize=9.5, color=MUTED)
arrow(ax, (11.05, 4.75), (9.1, 3.15), color=AMBER, rad=-0.25)
ax.text(9.0, 5.25, "adjust the weights to shrink the error", ha="center", fontsize=9.5, color=AMBER)
fig.savefig(os.path.join(OUT, "primer3-d1-training.png"), facecolor=PAPER); plt.close(fig)
print("wrote primer3-d1-training.png")

# D2: text-to-image with latent diffusion.
fig, ax = canvas(14, 6.5)
ax.text(0.5, 0.55, "Text to image with latent diffusion: the prompt is read once, the small latent is denoised many times",
        fontsize=13, fontweight="bold")
ax.add_patch(FancyBboxPatch((0.5, 1.55), 2.3, 0.75, boxstyle="round,pad=0,rounding_size=0.12", fc="#ffffff", ec="#9fb6cf"))
ax.text(1.65, 1.92, '"a lighthouse at sunset"', ha="center", va="center", fontsize=9.5, style="italic")
op(ax, 3.3, 1.45, 1.9, 0.95, "TEXT\nENCODER")
arrow(ax, (2.8, 1.92), (3.3, 1.92))
for i in range(5):
    vec(ax, 5.75 + i * 0.32, 1.42, BLUE)
ax.text(6.4, 2.75, "prompt vectors", ha="center", fontsize=9.5, color=SOFT)
arrow(ax, (5.2, 1.92), (5.7, 1.92))
lat = np.asarray(im(st[0]["noisy"], 64)).copy()
thumb(ax, Image.fromarray(lat), 0.85, 3.7, 1.3, None)
ax.text(1.5, 5.25, "random latent\n(small grid)", ha="center", va="top", fontsize=9.5, color=SOFT)
op(ax, 5.2, 3.55, 2.6, 1.6, "DENOISER", "attends to the prompt")
arrow(ax, (2.2, 4.35), (5.2, 4.35))
arrow(ax, (6.4, 2.35), (6.5, 3.55), color=BLUE)
arrow(ax, (7.5, 5.15), (5.5, 5.15), color=AMBER, rad=-1.0, lw=1.6)
ax.text(6.5, 3.15, "", ha="center")
ax.text(6.5, 6.25, "repeat for every step, on the same small latent", ha="center", fontsize=9.5, color=AMBER)
thumb(ax, Image.fromarray(np.asarray(im(M["runs"]["steps"]["final"], 64))), 8.45, 4.15, 0.9, None)
ax.text(8.9, 5.3, "finished latent", ha="center", va="top", fontsize=9.5, color=SOFT)
arrow(ax, (7.8, 4.6), (8.45, 4.6))
op(ax, 9.85, 4.1, 1.5, 1.0, "DECODER")
arrow(ax, (9.35, 4.6), (9.85, 4.6))
thumb(ax, im(M["runs"]["steps"]["final"], 384), 11.7, 3.5, 2.2, None)
ax.text(12.8, 5.85, "full-size image", ha="center", va="top", fontsize=9.5, color=SOFT)
arrow(ax, (11.35, 4.6), (11.7, 4.6))
fig.savefig(os.path.join(OUT, "primer3-d2-latent.png"), facecolor=PAPER); plt.close(fig)
print("wrote primer3-d2-latent.png")

# D3: token by token versus one diffusion step.
fig, ax = canvas(14, 6.2)
ax.text(0.5, 0.55, "Each read of the weights feeds one new token, or a whole output", fontsize=13, fontweight="bold")


def shelf(x, y, w=1.5, h=2.2):
    for i in range(6):
        ax.add_patch(FancyBboxPatch((x + i * (w / 6), y), w / 6 - 0.05, h, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc="#d9d7d0", ec="#bdbab2", lw=0.8))
    ax.text(x + w / 2, y + h + 0.3, "the model's weights", ha="center", va="top", fontsize=9.5, color=SOFT)


ax.text(0.5, 1.25, "Writing one token at a time", fontsize=11.5, fontweight="bold", color=INK)
for r in range(4):
    yy = 1.7 + r * 1.05
    for i in range(6):
        ax.add_patch(FancyBboxPatch((0.6 + i * 0.22, yy), 0.17, 0.75, boxstyle="round,pad=0,rounding_size=0.03",
                                    fc="#d9d7d0", ec="#bdbab2", lw=0.6))
    arrow(ax, (2.0, yy + 0.38), (2.9, yy + 0.38))
    for c in range(r):
        ax.add_patch(FancyBboxPatch((3.05 + c * 0.62, yy + 0.12), 0.52, 0.5, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc="#ffffff", ec="#9fb6cf", lw=1))
    ax.add_patch(FancyBboxPatch((3.05 + r * 0.62, yy + 0.12), 0.52, 0.5, boxstyle="round,pad=0,rounding_size=0.08",
                                fc="#fbe3d4", ec=AMBER, lw=1.4))
ax.text(0.6, 6.0, "every run reads all the weights to produce one new token (amber)", fontsize=9.5, color=SOFT)
ax.plot([6.9, 6.9], [1.1, 5.9], color=LINE, lw=1)
ax.text(7.4, 1.25, "One diffusion step", fontsize=11.5, fontweight="bold", color=INK)
shelf(7.6, 2.4)
for i in range(6):
    arrow(ax, (9.2, 3.5), (10.3, 2.05 + i * 0.58), color=SOFT, lw=1.0)
for r in range(6):
    for c in range(6):
        ax.add_patch(FancyBboxPatch((10.4 + c * 0.55, 1.8 + r * 0.58), 0.47, 0.5,
                                    boxstyle="round,pad=0,rounding_size=0.06", fc="#fbe3d4", ec=AMBER, lw=1.1))
ax.text(7.4, 6.0, "one read of the weights updates every patch or position at once", fontsize=9.5, color=SOFT)
fig.savefig(os.path.join(OUT, "primer3-d3-gpu.png"), facecolor=PAPER); plt.close(fig)
print("wrote primer3-d3-gpu.png")
