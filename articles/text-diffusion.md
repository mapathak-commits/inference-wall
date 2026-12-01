---
title: "Writing every word at once: how well text diffusion models work"
permalink: /articles/text-diffusion/
image: /assets/figures/td-quality-speed.png
---

*A companion to "The Inference Wall". Text diffusion models write a whole response in parallel
instead of one token at a time. How their quality and speed compare with next-token language
models, from published results and from our own runs of open 7 to 8 billion parameter models on
one GPU. Draft.*

*Manas Pathak · draft, December 2026*

[The Inference Wall]({{ '/' | relative_url }}) · [All posts]({{ '/articles/' | relative_url }}) · **Text diffusion**

Give the same grade-school math problem to the same 8-billion-parameter model twice. Writing its
answer one token at a time, it takes 8.8 seconds on average and gets 94 of 100 problems right.
Writing by diffusion, filling in several tokens per pass of the model, it takes 3.5 seconds and
still gets 94 right. Push it to fill in more tokens per pass and it finishes in 2.5 seconds, but
the score drops to 81. Both modes run the same weights on the same GPU, a model NVIDIA built to
decode either way, and that trade between tokens per pass and quality is most of what there is to
know about text diffusion today.

The short answer to how well these models work is: close, but not yet equal. Diffusion models
converted from strong next-token models roughly match them on knowledge, coding, and instruction
following, and trail them on hard multi-step reasoning. They are several times faster when one
user is waiting on one response, and that advantage shrinks as more requests share the GPU, until
next-token serving takes the lead again. The open models and serving software for them matured
quickly in 2026, while commercial adoption is still small.

## How a text diffusion model writes

A next-token language model produces its answer left to right. Each pass of the model reads
everything written so far and adds one token, so a 200-token answer takes 200 passes, one after
another. A text diffusion model starts from a response of blank positions and fills them in over a
series of passes. Each pass predicts a token for every blank at once, keeps the predictions the
model is most confident about, and leaves the rest blank for the next pass.

Training follows the same idea. The model is shown real passages with a random fraction of their
tokens replaced by a blank, from a few to all of them, and learns to predict the hidden tokens.
Because it fills positions in any order, attention in a diffusion model is bidirectional: every
position can look at every other position, before and after it, instead of only at the tokens to
its left. The approach is called masked diffusion, the text counterpart of the image diffusion
models that start from noise and remove it step by step.

![Six snapshots of a 48-position response being filled by a text diffusion model. At the first step every position is blank except two end-of-response markers at the very end. A few steps later the opening words "The lighthouse stands tall against" and a final period appear, then the closing phrase "across the sea." near the end, and the middle fills in last, until every position holds a word](../assets/figures/td-unmask.png)

The order is not left to right. In this run of LLaDA, an open diffusion model, the first decision
was where the response would end. The opening words came next, then the closing phrase, and the
middle of each sentence filled in last, once the words on both sides were in place.

Two refinements matter for everything below. Most current models fill the response in blocks, often
32 positions at a time, running diffusion inside a block and moving left to right between blocks.
That lets a response grow to any length, and it lets finished blocks be cached the way a
next-token model caches its past tokens. Most strong models are also no longer trained from
scratch. They start from a trained next-token model and are converted with a comparatively short
round of further training; DiffusionGemma, for example, was converted from Gemma 4 using less than
a tenth of Gemma 4's training tokens.

## Where the speed comes from

A next-token model writing one response spends most of its time waiting on memory. Every pass reads
all of the model's weights to produce a single token, and the GPU's arithmetic units finish their
small share of work long before the next weights arrive. The time per token is set by how fast the
weights can be read, which is why one request barely uses a GPU's arithmetic.

A diffusion model attacks the number of passes. If each pass commits several tokens, a response
needs fewer passes, and each pass reads the weights once for all of them. Whether that saves time
depends on what a pass costs, and the two kinds of diffusion model differ sharply here. We timed
one forward pass of each on the GPU used for this post, for a single request:

| Forward pass | Positions computed | Time |
|---|---|---|
| Next-token decode step, with cache | 1 | 34 ms |
| Block-diffusion step, 32 positions with cached context | 32 | 39 ms |
| Full-sequence diffusion step, no cache | 400 | 156 ms |

A model that recomputes the whole response at every pass, as the original LLaDA and Dream do, pays
almost five times the cost of a decode step for every pass. It must commit about five tokens per
pass just to break even with writing one token at a time. A block-diffusion model with a cache,
such as Nemotron-Labs-Diffusion, DiffusionGemma, or LLaDA2.0, computes only the current block
against cached context. A block of 32 positions costs almost the same as one position, because a
single request is still waiting on memory either way, so the speedup is close to the number of
tokens committed per pass.

## What each extra token per pass costs in quality

Committing more tokens per pass is where quality is lost. Tokens filled in the same pass are chosen
independently, each without seeing what its neighbors are becoming. When the model is unsure, two
neighbors can each pick a reasonable word that makes no sense next to the other, or several
positions can settle on the same safe filler.

We measured the trade on 100 problems from GSM8K, a standard set of grade-school math word
problems, scored on the final answer, for three models of similar size:

| Model and mode | Tokens per pass | GSM8K accuracy | Output tokens per second |
|---|---|---|---|
| Qwen2.5-7B, one token at a time | 1 | 93% | 28 |
| Nemotron-Labs-Diffusion-8B, one token at a time | 1 | 94% | 25 |
| Nemotron-Labs-Diffusion-8B, diffusion, confidence 0.9 | 2.1 | 94% | 44 |
| Nemotron-Labs-Diffusion-8B, diffusion, confidence 0.7 | 3.1 | 94% | 64 |
| Nemotron-Labs-Diffusion-8B, diffusion, confidence 0.5 | 4.4 | 81% | 90 |
| LLaDA-8B, diffusion, 1 token per step | 1 | 77% | 6 |
| LLaDA-8B, diffusion, 2 tokens per step | 2 | 66% | 12 |
| LLaDA-8B, diffusion, 4 tokens per step | 4 | 58% | 24 |
| LLaDA-8B, diffusion, 8 tokens per step | 8 | 41% | 49 |

![Accuracy against output tokens per second for one request at a time. Qwen2.5-7B sits at 93 percent and 28 tokens per second. Nemotron-Labs-Diffusion-8B holds 94 percent from one token at a time at 25 tokens per second through diffusion at confidence 0.9 and 0.7, reaching 64 tokens per second, then drops to 81 percent at 90 tokens per second at confidence 0.5. LLaDA-8B falls from 77 percent at 6 tokens per second to 41 percent at 49 tokens per second as it commits 1, 2, 4, and 8 tokens per step, with 47 percent of outputs collapsing at 8 per step](../assets/figures/td-quality-speed.png)

The two diffusion models decide how many tokens to commit in different ways, and the difference
shows. LLaDA, run the way its reference code runs it, commits a fixed number of tokens at every
step whether or not it is confident about them. Each doubling of that number costs accuracy, and at
8 tokens per step 47% of its responses fall apart into repeated words or empty lines. One answer
to an egg-counting problem it solves cleanly at one token per step began, at eight per step:

> To determine how much Janet Janet makes every day at the farmers' market, we need to follow
> these steps: 1. CalculateCalculate the number number of eggs laid's per day day day

Nemotron-Labs-Diffusion commits every token whose confidence clears a threshold, so it fills many
positions where the text is predictable and few where it is not. At a threshold of 0.7 it averaged
3.1 tokens per pass with no loss of accuracy at all, which made it 2.6 times faster than the same
weights writing one token at a time. Lowering the threshold to 0.5 bought another 40% of speed and
cost 13 points of accuracy. Confidence-based commitment, which most current models use in some
form, is what turns diffusion from an interesting idea into a practical speedup.

We also ran Dream 7B, a diffusion model converted from Qwen2.5-7B. Its authors report 81% on GSM8K
for the instruction-tuned version, but in our zero-shot setup it scored 48%, mostly because it gave
very short answers with little working. Since our setup clearly did not do it justice, it is left
out of the table. Its answers did show one cost of the simplest designs: its responses averaged
about 35 tokens, yet every pass still computed all 256 positions of the fixed-length response.

## What the published comparisons show

Author-reported results comparing diffusion models with next-token models of the same size, or
with the model they were converted from, show a consistent pattern:

| Diffusion model | Next-token comparison | Where they are close | Where diffusion trails |
|---|---|---|---|
| [DiffusionGemma 26B-A4B](https://arxiv.org/abs/2608.00146) | Gemma 4 26B-A4B, its starting point | MMLU-Pro 77.6 vs 78.8, IFEval 97.4 vs 97.2, LiveCodeBench 69.1 vs 71.4 | AIME 2026 69.1 vs 84.2, GPQA Diamond 73.2 vs 79.8 |
| [LLaDA2.0-flash, 100B](https://huggingface.co/inclusionAI/LLaDA2.0-flash) | Qwen3-30B-A3B-Instruct | average 79.3 vs 79.5, HumanEval 94.5 vs 93.3, GSM8K 96.1 vs 96.4 | AIME 2025 60.0 vs 61.9 |
| [Gemini Diffusion](https://deepmind.google/models/gemini-diffusion/) | Gemini 2.0 Flash-Lite | HumanEval 89.6 vs 90.2, MBPP 76.0 vs 75.8 | GPQA Diamond 40.4 vs 56.5, Global MMLU 69.1 vs 79.0 |
| [Dream 7B Instruct](https://arxiv.org/abs/2508.15487) | Qwen2.5-7B-Instruct, its starting point | none at the instruct level | GSM8K 81.0 vs 91.6, MATH 39.2 vs 75.5, HumanEval 55.5 vs 84.8 |

On knowledge, coding, and instruction following, a well-trained diffusion model now lands within a
few points of its next-token counterpart. Hard multi-step reasoning is where the gap remains:
DiffusionGemma, the most carefully built comparison, trails Gemma 4 by 15 points on AIME 2026
problems even with its thinking mode on, and Google recommends standard Gemma 4 "for applications
that demand maximum quality". Post-training explains a lot of the variation. Dream's instruction-tuned model used
supervised fine-tuning only, while its Qwen2.5 counterpart also had reinforcement learning, and its
gap is far larger than the others. Reinforcement learning methods adapted for diffusion models,
such as [d1](https://arxiv.org/abs/2504.12216), narrow it.

The published speed results are just as consistent. DiffusionGemma runs at about 1,480 output
tokens per second on one H100 for a single request, against 204 for Gemma 4 and 303 for Gemma 4
with multi-token speculative decoding, a strong baseline that most comparisons leave out.
[NVIDIA reports](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B) 850 tokens per second
for Nemotron-Labs-Diffusion-8B on a GB200 against 253 written one token at a time and 360 with
EAGLE-3 speculation. Vendor claims deserve more care. Inception Labs advertised over 1,000 tokens
per second for its Mercury models, and [Artificial Analysis](https://artificialanalysis.ai/models/mercury-2-5)
measured 330 for Mercury 2 and 516 for Mercury 2.5 through the public API, still fast, but well
short of the claim.

## Why the advantage fades under load

Every speed number above is for one request at a time, and that is the case diffusion is built
for. A server handling many users has another way to get past the memory wait: batching. Put 32
requests into one decode step and the weights are still read once, so the step costs barely more
than it did for one request, and the server produces 32 tokens for the price of one. A
block-diffusion step does not get that for free, because it already does 32 positions of work per
request.

![Two panels against the number of concurrent requests in a batch, from 1 to 32. Left, milliseconds per forward pass on a log scale: the next-token decode step stays nearly flat from 34 to 42 ms, the block-diffusion step rises from 39 ms to 301 ms, climbing steeply from 8 requests on, and the full-sequence diffusion step rises from 156 ms to 3.6 s. Right, the total output tokens per second those costs imply: one token per pass rises from 29 to 757, while block diffusion at 3.1 tokens per pass rises from 79 to about 290 and levels off, so one token per pass overtakes it between 8 and 16 requests](../assets/figures/td-batch.png)

The left panel shows what happens on our GPU as the batch grows. The decode step stays nearly
flat, from 34 ms for one request to 42 ms for 32. The block-diffusion step barely moves up to 4
requests and then climbs steeply: 8 requests are 256 positions of work per pass, enough to keep the
arithmetic units busy instead of waiting on memory, and from there the cost grows in proportion to
the batch. The right panel turns those costs into total output at 3.1 tokens per pass, the setting
that kept full accuracy. Diffusion produces about 2.7 times as many tokens per second for one
request, but next-token decoding overtakes it between 8 and 16 concurrent requests, and at 32 it
produces more than twice as much.

The crossing point depends on the GPU. A faster GPU has more arithmetic to spare, so it takes a
bigger batch to saturate it, and Google measured the same crossover for DiffusionGemma at about 32
concurrent requests on an H100. The direction is the same everywhere: diffusion spends arithmetic
that a lightly loaded GPU has idle, and a heavily loaded server has no idle arithmetic left to
spend. That makes diffusion a good fit for latency-sensitive work with few users at a time, such
as a coding assistant waiting on an edit or an agent waiting on its next step, and a weaker fit for
high-volume serving where throughput per GPU sets the cost.

Speculative decoding solves the same problem from the other side. A small draft guesses several
tokens and the main model checks them in one pass, which also commits several tokens per pass while
keeping the main model's exact output. The published comparisons above put diffusion ahead of the
best speculative methods at a single request, and Nemotron-Labs-Diffusion includes a mode that uses
its own diffusion predictions as the draft and verifies them one token at a time, which keeps the
next-token quality while using diffusion to draft.

## Where adoption stands

The open ecosystem moved quickly in 2026. Google released [DiffusionGemma](https://deepmind.google/models/gemma/diffusiongemma/)
as an experimental open model under Apache 2.0, NVIDIA released Nemotron-Labs-Diffusion in 3, 8, and
14 billion parameter sizes, and Ant Group's inclusionAI released LLaDA2.0 at up to 100 billion
parameters. Serving support followed: [vLLM](https://docs.vllm.ai/en/latest/models/supported_models.html)
supports DiffusionGemma and Nemotron-Labs-Diffusion, and
[SGLang](https://docs.sglang.io/supported_models/text_generation/diffusion_language_models.html)
supports LLaDA2.0, SDAR, and DiffusionGemma.

Commercial adoption is thinner. No frontier lab serves a diffusion model as its main product model,
and Google's two diffusion models are both labeled experimental. Inception Labs, the company that
built its business on diffusion language models and sold the Mercury models through its API, has [announced](https://docs.inceptionlabs.ai/support/wind-down) that the
Mercury API will stop serving requests after December 28, 2026, without giving a reason.

## Key takeaways

1. **A text diffusion model fills in a blank response over several passes**, committing the tokens
   it is most confident about at each pass, with attention that looks in both directions. Most
   current models work in cached blocks and are converted from trained next-token models.
2. **The speedup is the number of tokens committed per pass, if a pass is cheap.** A cached
   block step cost about the same as a decode step for one request, 39 against 34 ms, while a
   model that recomputes the whole response paid 156 ms per pass.
3. **Committing only confident tokens is what keeps quality.** The same 8B weights ran 2.6 times
   faster at 94% on GSM8K with a confidence threshold, while a fixed quota of 8 tokens per step cut
   LLaDA from 77% to 41% and broke nearly half its answers.
4. **Quality is close but not equal.** Converted diffusion models land within a few points of
   their next-token counterparts on knowledge, code, and instruction following, and trail by 6 to
   16 points on hard reasoning tests.
5. **The advantage is for few users at a time.** On our GPU, next-token decoding overtook block
   diffusion between 8 and 16 concurrent requests; on an H100, DiffusionGemma's crossover is about
   32.
6. **Open models and serving support arrived in 2026; commercial use has not followed yet**, and the
   one company built around diffusion language models is shutting down its API.

---

## Key papers and models

- Nie et al., 2025, [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) (LLaDA), and inclusionAI, 2025, [LLaDA2.0](https://arxiv.org/abs/2512.15745).
- Ye et al., 2025, [Dream 7B](https://arxiv.org/abs/2508.15487).
- Sahoo et al., 2024, [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) (MDLM).
- Arriola et al., 2025, [Block Diffusion](https://arxiv.org/abs/2503.09573) (BD3-LM), and JetLM, 2025, [SDAR](https://arxiv.org/abs/2510.06303).
- Wu et al., 2025, [Fast-dLLM](https://arxiv.org/abs/2505.22618): approximate caching and confidence-based parallel decoding.
- Zhao et al., 2025, [d1](https://arxiv.org/abs/2504.12216): reinforcement learning for diffusion language models.
- DiffusionGemma Team, 2026, [DiffusionGemma Technical Report](https://arxiv.org/abs/2608.00146).
- NVIDIA, 2026, [Nemotron-Labs-Diffusion](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B).
- Google DeepMind, 2025, [Gemini Diffusion](https://deepmind.google/models/gemini-diffusion/), and Inception Labs, 2025, [Mercury](https://arxiv.org/abs/2506.17298).

---

*How the runs were made: one NVIDIA A10G with 24 GB, bfloat16 weights through Hugging Face
Transformers for every model, one request at a time. Accuracy is on the first 100 problems of the
GSM8K test set with a zero-shot prompt asking for a final line "Answer: <number>", scored on that
number. Qwen2.5-7B-Instruct and Nemotron-Labs-Diffusion-8B had up to 512 output tokens; LLaDA-8B-
Instruct had a fixed 256-position response in blocks of 32 with its reference low-confidence
sampler. Nemotron's diffusion mode used blocks of 32 at the stated confidence thresholds. Speeds are
output tokens divided by wall time. The forward-pass timings use a 400-token context, with
Qwen2.5-7B standing in for the block-step and decode-step measurements and LLaDA-8B for the
full-sequence step.*

---

## About the author

I am **Manas Pathak**. Questions, corrections, or a sharper way to picture any of this are all
welcome: email me at <mapathak@gmail.com> or find me on
[LinkedIn](https://www.linkedin.com/in/manas-pathak-806b002a/).

---

*Disclaimer: This blog is written and published in my personal capacity. The opinions, findings,
and conclusions expressed herein are solely my own and do not necessarily represent the views,
policies, or endorsements of my current or past employers.*
