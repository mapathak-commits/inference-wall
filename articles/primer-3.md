---
title: "How diffusion models make images and text"
permalink: /articles/primer-3/
image: /assets/figures/primer3-generation.jpg
---

*A reference companion for "The Inference Wall". How a diffusion model turns random static into
a picture, how the same idea was adapted to write text, and why the two approaches use a GPU so
differently from the language models in the rest of the series. No benchmarks, no equations, no
notation. Draft.*

*Manas Pathak · draft, November 2026*

[The Inference Wall]({{ '/' | relative_url }}) · [All posts]({{ '/articles/' | relative_url }}) · **Primer 3**

Type a phrase such as "a lighthouse on a cliff at sunset" into an image generator, and a few
seconds later it hands back a picture that never existed. Many of the models behind these tools,
including Stable Diffusion and OpenAI's DALL-E 2, are **diffusion models**. The problem they solve
is generating something new that looks like it belongs among the real examples a model has seen:
an image that could pass for a real painting, or a paragraph that reads like real writing, without
copying any one of them.

Diffusion models solve that problem in an unusual way. The language models in
[the first]({{ '/articles/primer/' | relative_url }}) and
[second primers]({{ '/articles/primer-2/' | relative_url }}) write an answer one token at a time,
left to right, and never go back to change a word. A diffusion model instead starts with the whole
output at once, as random noise, and improves all of it a little in each of many steps, so the
result comes into focus gradually everywhere at the same time. The idea was developed for images,
where it now dominates, and it has more recently been adapted to text.

The animation below shows one such run. The model starts from static, a grid of random values with
no picture in it at all, makes a guess about what image might be hidden underneath, removes a
little of the noise in that direction, and looks again. After thirty rounds the static has become
a painting of a lighthouse, because that is what the prompt asked for.

![An animation of one image being generated: thirty frames of colored static that slowly give way to an oil painting of a white lighthouse on a dark cliff at sunset, with waves crashing below](../assets/figures/primer3-denoising.gif)

*Thirty denoising steps, one frame per step, ending in the finished picture.*

This primer walks through how that works in three stages. The first is the core idea for images:
how a model learns to remove noise, and how it turns static into a picture one step at a time. The
second is what makes it practical: how a written prompt steers the picture, why most models work
on a compressed version of the image, and how the number of steps has come down. The third is how
the same idea was adapted to text, where a model fills in a blank response many words at a time,
and what that gains and costs. A last section explains why diffusion uses a GPU very differently
from a language model writing one token at a time.

A note on scope. This is a picture of how these models work, meant to be solid enough to reason
with, and it skips the probability theory that makes the method rigorous. Where a sentence says
"roughly", the real method is more involved, and the papers linked along the way, gathered in a
list at the end, have the exact version. Every example of a model at work in this primer was
generated for it on one GPU, the images with [Stable Diffusion](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0)
and the text with [LLaDA](https://github.com/ML-GSAI/LLaDA), an open text diffusion model.

## The core idea: ruining an image is easy, so learn to undo it

Take a photograph and sprinkle a little random noise over it, the kind of grain a camera produces
in low light. The photograph is still clearly a photograph. Add a little more, and then more again,
and after enough rounds the original is gone and only static is left. Destroying an image this way
takes no skill and no model; it is just repeatedly adding randomness.

![Six copies of the lighthouse painting side by side, from clean on the left through 10, 30, 55, and 80 percent noise to pure gray static on the right; the lighthouse and cliff stay recognizable until most of the way along](../assets/figures/primer3-forward.jpg)

The insight behind diffusion is that each of those small steps is easy to undo, if you know what
images tend to look like. Shown a slightly grainy photograph of a face, a well-trained model can
make a good guess at which specks are grain and which are freckles. It cannot reverse the whole
destruction in one move, because pure static carries no information about which picture it came
from. But it can reverse one small step, and a long chain of small reversals, starting from pure
static, ends at a clean image that never existed before.

The name comes from physics. A drop of ink in water spreads out until it is evenly mixed, a
process called diffusion, and the noising process resembles that gradual spreading of structure
into uniform randomness. The generative model learns to run the spreading backward. The modern
form of the method was laid out in [a 2020 paper by Ho, et al.](https://arxiv.org/abs/2006.11239),
building on [earlier work by Sohl-Dickstein, et al.](https://arxiv.org/abs/1503.03585), and a
closely related view of the same idea, based on [score matching](https://arxiv.org/abs/2011.13456),
was developed around the same time. Within a year,
[diffusion models were producing better images than the previous best methods](https://arxiv.org/abs/2105.05233),
and they have led image generation since.

## Training: teaching a model to remove noise

Training a diffusion model needs a large collection of images and nothing else for the basic
version. Each training example is made the same way. Take a real image, pick a noise level at
random, anywhere from barely grainy to almost pure static, and add that much noise. Then show the
noisy image to the model, tell it which noise level was used, and ask it to predict the noise
that was added. Because the training code added that noise itself, it knows the right answer
exactly and can measure how far off the model's guess was. Many methods ask the model to
predict the clean image instead, or a blend of the two, but these are different ways of asking
the same question: what part of this image is noise?

![One training example as a pipeline: a real image and a patch of random noise go into an ADD box, producing a noisy image; the noisy image goes into a DENOISING MODEL box, which is also told the noise level, and out comes its guess of the noise; a COMPARE box checks that guess against the noise really added, and an amber arrow back to the model says adjust the weights to shrink the error](../assets/figures/primer3-d1-training.png)

Repeated over hundreds of millions of images and every noise level, this teaches the model what
real images look like at every stage of corruption. At low noise levels it learns fine detail,
such as the texture of skin, the edges of letters, and the way light falls on metal. At high noise
levels, where almost everything is hidden, it learns the large structures, such as where a horizon
usually sits, how a face is laid out, and that the sky is usually at the top.

Two things about this training method explain much of diffusion's success. First, every example is
a simple prediction with a known right answer, so training is stable and predictable, without the
delicate balancing between two competing networks that the earlier image generators called
[GANs](https://arxiv.org/abs/1406.2661) needed. Second, the model never has to produce a whole
image from nothing in one go. It only ever learns to make an image slightly cleaner, which is a
much easier job.

## Generating: from static to a picture

<!-- C1 cartoon (the restorer's row of easels) goes here once generated: /assets/diagrams/primer3-c1-restorer.jpg -->

Generation runs the process in reverse. Start with a grid of pure random noise the size of the
image you want. Ask the model, told that the noise level is at its maximum, what noise it
thinks is in the grid. Remove part of that estimated noise, which leaves a grid that is slightly
less noisy. Tell the model the new, lower noise level and ask again. Each round is one **step**,
and each step runs the entire model once over the entire image.

The first steps are where the composition gets decided. With so much noise, the model's best
guess about the clean image is a blurry average of everything that could plausibly be there, and
removing a small amount of noise in that direction nudges the static toward a rough layout of
light and dark regions. Once a layout begins to appear, the next guesses become more specific, and
the image commits to a subject, a pose, and a lighting arrangement. The last steps only sharpen
texture and fine detail.

![Two rows of seven images for steps 1, 3, 6, 12, 20, 25, and 30 of a 30-step run. Top row, the canvas: colored static that only begins to show a cliff and lighthouse around step 20 and is clean at step 30. Bottom row, the model's guess of the finished image: a dark blob with an orange glow at step 1, a gray blurred cliff at step 3, a recognizable lighthouse on a cliff by step 6, and a nearly finished painting from step 12 on](../assets/figures/primer3-generation.jpg)

The figure shows both sides of one run. The top row is the canvas itself, the noisy grid the
model is working on, and the bottom row is the model's guess, at that moment, of what the finished
image will be. After the first step the guess is just a dark mass with an orange glow where the
sunset will be. By the sixth of thirty steps a lighthouse stands on a cliff, and from about the
twelfth step on the guess barely changes except in its detail, even though the canvas still looks
like static until about step 20. The picture is decided early and only revealed late.

The process takes many small steps because the model's guess is unreliable when the noise is
heavy. If the model jumped straight from static to its first guess of the clean image, it would
get that blurry average of all possible pictures, the dark blob in the first column. Taking a
small step and then guessing again lets it make one decision at a time, each based on a picture
that is a little clearer than the last.

The starting static determines which picture comes out. Run the same prompt from two different
grids of noise and you get two different images; run it from the same grid with the same settings
and you get the same image again. That starting grid is generated from a number called the
**seed**, which is why image tools let you fix the seed to reproduce or tweak a result.

![Four lighthouse paintings from the same prompt with seeds 7, 11, 23, and 42: each has a lighthouse on a rocky cliff at sunset with crashing waves, but the lighthouse sits on the left in one, the right in two others, and the center in another, with different rock shapes, skies, and wave patterns](../assets/figures/primer3-seeds.jpg)

## Inside the denoising model

The model that does the denoising takes in a noisy image and a noise level and puts out an
image-sized prediction of the noise. For the first several years most diffusion models were built on a
design called a [U-Net](https://arxiv.org/abs/1505.04597), originally built for medical image
segmentation. It shrinks the image down in several stages, so that the middle of the model sees
a small, coarse summary of the whole picture and can reason about its overall layout, and then
expands it back up to full size. Shortcut connections carry fine detail from the shrinking side
directly to the matching stage of the expanding side, so the small-scale texture is not lost on
the way through the coarse middle. The original Stable Diffusion models, including
[the version](https://arxiv.org/abs/2307.01952) that made the pictures here, are built this way.

More recent models replace the U-Net with a transformer, the same kind of network that powers
language models. The image is cut into small square patches, each patch is treated like a token,
and the transformer's attention lets every patch look at every other patch, much as each word in
a sentence attends to the others in a language model. The
[Diffusion Transformer](https://arxiv.org/abs/2212.09748) showed that this design scales well as
the model grows, and large recent image models such as
[Stable Diffusion 3](https://arxiv.org/abs/2403.03206) and
[FLUX](https://github.com/black-forest-labs/flux) are built this way. The noise level is fed to
the model as an extra input at every layer, so the same weights know whether they are looking
at heavy static or a nearly finished image and can behave accordingly.

## Steering the picture with words

A model trained only on images would generate plausible images of anything. To make it draw what a
prompt asks for, it is trained on images paired with captions, and the caption is given to the
model alongside the noisy image at every step. Early systems that made this work at scale
include OpenAI's [GLIDE](https://arxiv.org/abs/2112.10741) and
[DALL-E 2](https://arxiv.org/abs/2204.06125) and Google's
[Imagen](https://arxiv.org/abs/2205.11487).

The caption first goes through a **text encoder**, a separate language model that turns the
words into a sequence of vectors that capture their meaning. Early text-to-image models used the
text half of [CLIP](https://arxiv.org/abs/2103.00020), a model trained to match images with their
descriptions; the version of Stable Diffusion used here combines two CLIP text encoders; and later models add or substitute
larger language encoders such as [T5](https://arxiv.org/abs/1910.10683), which handle long and
detailed prompts better. The text encoder runs once per image, since the prompt does not change
between steps.

Inside the denoising model, the image connects to the prompt through attention. In a U-Net
this is **cross-attention**: each region of the image asks which words of the prompt are relevant
to it, and pulls in their meaning, so the patch where a face is forming can draw on "smiling" and
"elderly" while the patch at the top draws on "sunset". In the newer transformer designs, the
prompt's vectors and the image's patches are placed into one sequence and attend to each other
jointly. Either way, the prompt shapes every step of the denoising, and especially the early steps
where the layout is decided.

## Guidance: turning up the prompt

Conditioning on the caption alone tends to produce images that only loosely follow the prompt. The
technique that fixed this, and that nearly every text-to-image model now uses, is
[classifier-free guidance](https://arxiv.org/abs/2207.12598).

During training, the caption is occasionally dropped and replaced with an empty prompt, so the same
model learns both to denoise toward a particular description and to denoise toward any plausible
image at all. At generation time, each step runs the model twice, once with the prompt and once
with the empty prompt. The difference between the two predictions points in the direction that
the prompt specifically adds, and the model moves further along that direction than the prompted
prediction alone would. The **guidance scale** setting in image tools controls how much further.

![Four versions of the lighthouse painting from the same seed at guidance 1, 3, 7, and 15: at 1 the lighthouse is a faint ghost in the haze; at 3 and 7 it is clear and well lit; at 15 the colors are harsher, the sky is streaked, and a red-roofed building the prompt never mentioned has appeared beside the lighthouse](../assets/figures/primer3-guidance.jpg)

A moderate amount of guidance produces images that follow the prompt closely and look sharper and
more striking. Too much makes images oversaturated, overly contrasted, and less varied, because the
model is pushed past what real images look like. In the figure, guidance 1, which applies the
prompt without any extra push, leaves the lighthouse a faint ghost in the haze; guidance 3 and 7
paint it clearly; and at 15 the colors turn harsh and a red-roofed building the prompt never asked
for appears beside it. Guidance also means each step does twice the work, since the model runs
twice, which is one reason later methods try to build the effect into the model directly.

## Working in a compressed space: latent diffusion

Running a large model over every pixel of a high-resolution image, dozens of times, is expensive,
and most of that work goes into detail the eye barely registers. The design that made diffusion
practical on ordinary hardware is
[latent diffusion](https://arxiv.org/abs/2112.10752), which became the basis of Stable Diffusion.

A separate, smaller model called an **autoencoder** is trained first. Its encoder half compresses an image
into a much smaller grid of numbers, called the **latent**, that keeps the image's content and
structure while discarding redundant pixel-level detail, and its decoder half turns a latent back
into a full image. In Stable Diffusion, a 1024-pixel square image becomes a latent one eighth as
wide and one eighth as tall. The diffusion model then does all its work in this compact latent space: the
static it starts from is latent-sized, every denoising step runs on the latent, and only at the
very end does the decoder expand the final latent into pixels. The images look just as detailed,
because the decoder restores the fine texture, while each denoising step handles far fewer numbers.

![Text to image with latent diffusion: the prompt "a lighthouse at sunset" goes through a TEXT ENCODER once and becomes a row of blue prompt vectors, which feed into a DENOISER box; a small grid of random latent noise enters the denoiser, an amber loop beneath it says repeat for every step on the same small latent, and the finished small latent goes through a DECODER that turns it into the full-size lighthouse painting](../assets/figures/primer3-d2-latent.png)

Most widely used image models today, including the transformer-based ones, are latent diffusion
models in this sense. The canvas row in the generation figure above is exactly this latent, run
through the decoder at each step so that it can be seen. Video models such as OpenAI's
[Sora](https://openai.com/index/video-generation-models-as-world-simulators/) extend the same recipe
by adding time as another dimension of the latent, so the model denoises a short stack of frames
at once and keeps them consistent with one another.

## Fewer steps

Because every step runs the whole model, the number of steps sets the cost of an image, and much
of the work on diffusion since 2020 has gone into needing fewer of them.

One line of work improves the procedure for stepping. The original method took small, partly random
steps and needed hundreds or even a thousand of them. Methods such as
[DDIM](https://arxiv.org/abs/2010.02502) showed that the same trained model could take larger,
more deliberate steps and reach a good image in far fewer. The family of step procedures is called
**samplers**, and image tools usually let you choose among them. Even with a good sampler, too few
steps leaves the job unfinished, as the same prompt and seed run for different step counts show.

![The lighthouse painting from the same seed with 2, 5, 10, and 30 steps: at 2 steps the image is a mosaic of meaningless texture; at 5 a soft, fog-bound cliff with a small dark lighthouse; at 10 a clear painting close to the final one; at 30 the finished painting with full detail](../assets/figures/primer3-steps.jpg)

A second line changes what the model learns. [Flow matching](https://arxiv.org/abs/2210.02747)
and the closely related [rectified flow](https://arxiv.org/abs/2209.03003) train the model to move
from noise to image along paths that are as straight as possible, which can be followed in fewer,
larger steps than the winding paths of the original method. Many recent image models, including
Stable Diffusion 3 and FLUX, are trained this way.

A third line trains a fast student from a slow teacher. [Consistency
models](https://arxiv.org/abs/2303.01469) and adversarial distillation, the method behind
[SDXL Turbo](https://arxiv.org/abs/2311.17042), teach a model to jump from any noise level
directly to the final image, so that it can generate in a handful of steps or even one. These fast
models usually trade some variety or fine detail for the speed, and they are what make real-time,
type-and-watch image generation possible.

## Text is different: you cannot blur a word

Images are made of continuous values. A pixel can be slightly brighter or slightly redder, so adding
a little noise to an image produces a slightly worse version of the same image, and the gradual path
from picture to static exists naturally.

Text is made of discrete tokens, the words and word pieces described in
[the second primer]({{ '/articles/primer-2/' | relative_url }}). There is no such thing as a word
that is ten percent noisier than "lighthouse". Early attempts such as
[Diffusion-LM](https://arxiv.org/abs/2205.14217) added noise to the vectors that represent words and
then rounded the result back to the nearest word, which worked for short, controlled text but did
not scale well. The approach that succeeded replaced the idea of noise altogether.

In **masked diffusion**, the noise is hiding. A clean sentence is corrupted by replacing some of its
tokens with a special blank token, called the mask. A lightly corrupted sentence has a few blanks; a
heavily corrupted one has mostly blanks; and the fully corrupted state, the equivalent of pure
static, is a sequence that is entirely blank. Training works exactly as for images: take a real
passage, blank out a randomly chosen fraction of its tokens, and ask the model to predict what
belongs in each blank. The discrete-diffusion framework was set out in
[D3PM](https://arxiv.org/abs/2107.03006), and later work such as
[SEDD](https://arxiv.org/abs/2310.16834), [MDLM](https://arxiv.org/abs/2406.07524), and
[MD4](https://arxiv.org/abs/2406.04329) showed that the simple masking version works best and
brought its quality close to that of autoregressive models of the same size.

This will sound familiar to anyone who knows [BERT](https://arxiv.org/abs/1810.04805), the
influential model trained to fill in blanked-out words. The difference is that BERT always blanked a
small, fixed fraction of a passage and was used to understand text, while a masked diffusion model is
trained at every level of blanking, up to a passage that is entirely blank, so that it can generate a
passage from nothing.

## How a text diffusion model writes

<!-- C2 cartoon (the typesetters who fill many slots at once) goes here once generated: /assets/diagrams/primer3-c2-typesetters.jpg -->

Generation starts from a sequence of blanks of some chosen length, along with the prompt. At each
step the model looks at the whole sequence and predicts a token for every blank position at once.
The model then keeps some of those predictions, usually the ones it is most confident about, writes
them into their positions, and leaves the rest blank for the next step. With each step, more of the
response is filled in, until no blanks remain.

![Eight snapshots of a 48-position response being filled over 24 steps. Step 1: all blank except two end-of-response markers at the very end. Step 4: the opening words "The lighthouse stands tall against" and a final period. Step 8: "the sky, its" and, near the end, "across the sea." Later steps fill the middle, "hues of the setting. As the sun dips below the horizon", and by step 24 every position holds a word](../assets/figures/primer3-text-unmask.png)

The order in which a response appears is unusual. In this run, asked to describe a lighthouse at
sunset in two sentences, the model's very first decision was where the response would end: it
placed the end-of-response markers in the last two positions. Next it wrote the opening words, "The
lighthouse stands tall against", along with the final period, then the closing phrase "across the
sea" before most of the middle existed. The middle of each sentence came last, filled in once the
words on both sides were in place. Filling two positions per step, the model wrote the
48-position answer in 24 runs of the model.

The run also shows the main weakness of filling several positions at once. The finished first
sentence ends "reflecting the warm hues of the setting.", with the word "sun" missing. In step 11
the model committed "setting" and the period right after it together, each chosen without seeing
the other, and once both were in place nothing could go between them. The section after next
comes back to this.

Two design choices make this work. First, attention in a text diffusion model is **bidirectional**.
The language models in the second primer use masked, or causal, attention, where each token may only
look at tokens before it, because they write left to right and the future does not exist yet. A
diffusion model writes all positions together, so every position may look at every other, the way
patches in an image model do. Second, many models split a long response into blocks and fill one
block at a time, left to right, using diffusion inside each block. This keeps the flexibility of
parallel filling within a block while letting the response grow to whatever length it needs,
instead of fixing the length in advance.

![The same request filled in three blocks of 16 positions over 24 steps: the first block fills completely, with "The lighthouse stands tall against the setting sky, its white tower reflecting the vibrant", before the second block begins; then the second, "of the fading. As the sun dips below the horizon, the lighthouse's"; and finally the third, ending "guiding ships safely through the dark waters."](../assets/figures/primer3-text-blocks.png)

The approach has moved from research to working models.
[LLaDA](https://arxiv.org/abs/2502.09992), an open model from Renmin University and Ant Group, showed that a masked diffusion model trained at the scale of a mainstream language model
could hold its own against autoregressive models of similar size on many tasks; it wrote the
examples here. Inception Labs' [Mercury](https://arxiv.org/abs/2506.17298) models are commercial
diffusion language models aimed at fast code generation, and Google DeepMind has shown an
experimental [Gemini Diffusion](https://deepmind.google/models/gemini-diffusion/) model.

## What diffusion gives text, and what it costs

The main attraction is speed for a single response. An autoregressive model must run once for every
token it writes, so a long answer means a long chain of runs, each waiting for the one before. A
diffusion model can fill many tokens per run, so the same answer can need far fewer runs.

The approach also suits tasks where the right answer depends on what comes later. Filling in the
middle of a document, editing a passage in place, or writing code that must match a signature at the
bottom of the file are natural for a model that sees the whole sequence at every step, and awkward
for one that only ever looks backward. In principle, a model that settles the overall shape of a
response first can plan better than one that commits to the first word before it knows the last.

The costs come from the same parallelism. When the model fills several blanks in the same step, it
chooses each word on its own, without seeing what it is choosing for the neighboring blanks. Asked
for a city, one position might lean toward "New" and the next toward "Francisco", each a reasonable
choice alone, and together they produce a city that does not exist. The more positions are filled
per step, the more often this happens. The same 48-position lighthouse request, run with fewer and
fewer steps, shows how quickly it sets in:

| Steps for 48 positions | Positions filled per step | What LLaDA wrote |
|---|---|---|
| 48 | 1 | The lighthouse stands tall against the twilight sky, its stark white tower reflecting the golden hues of the setting sun. Its beam, a single line of light, guides ships safely back to shore as the sun dips low on the horizon. |
| 12 | 4 | The lighthouse lighthouse tall and the, its white tower silhouetted against the golden hues of the sky. Its soft, flickering light illuminated the sea, casting a warm glow across the the waves as the sun dipped below the horizon. |
| 4 | 12 | The lighthouse stands, the the silhouette against the the sky, the the the the colors of the the the sky.. The light glow of the the light of the the sea, illuminating the the the edge of the the horizon. |
| 2 | 24 | The lighthouse stands, the the the the the the the the,, the the the the the the the the.. The,,,,,,,,,,,,, the, the the the the the. |

With few steps, many neighboring blanks are filled at once, and each one independently picks the
safest guess for its position, often "the" or a comma, so the words repeat and the sentence falls
apart. Filling fewer positions per step avoids these clashes but gives back some of the speed, so
every text diffusion model balances the two, and much current research aims to fill more positions
per step without the damage.

The second cost is one the rest of the series knows well. An autoregressive model computes the keys
and values for each token once and keeps them in the **KV cache**, so that producing the next token
only requires work for that one new token. In a diffusion model with bidirectional attention, every
position can change what every other position sees, so the cached keys and values from one step are
not exactly right for the next, and the model may need to recompute the whole sequence each step.
Filling blocks left to right helps, because finished blocks stop changing and can be cached, and
there is active research on caching approximately within a block. Finally, while the gap has narrowed
quickly, the best text diffusion models have so far generally trailed the best autoregressive models
in overall quality, and it remains an open question how far the approach will scale.

## Two ways to keep a GPU busy

The earlier posts in this series rest on one observation about language models writing one token at
a time: producing a token means reading every weight in the model from memory, but the arithmetic
done with each weight is tiny, because there is only one new token to apply it to. The GPU spends
most of its time waiting for memory rather than computing, which is why the series measures
everything in bytes moved per token, and why serving many users at once helps so much: one read of
the weights can serve a whole batch of requests.

![Two panels. Left, writing one token at a time: four rows, each showing the full stack of the model's weights feeding a single new amber token at the end of a growing row of earlier tokens. Right, one diffusion step: the same stack of weights read once, with arrows fanning out to a six-by-six grid of amber cells, every patch or position updated at once](../assets/figures/primer3-d3-gpu.png)

A diffusion step is the opposite case. Each step reads the model's weights once and applies them to
the whole output at once, every patch of an image or every position of a text sequence. That is a
great deal of arithmetic for every byte read from memory, so a diffusion model keeps the GPU's
arithmetic units busy even when it serves a single user. Its cost is set mostly by how many steps it
runs and how large the output is, and batching many requests together helps less, because a single
request already fills the GPU with work.

This is the real reason text diffusion can be fast. It turns a long chain of memory-bound runs, each
producing one token, into a short chain of arithmetic-heavy runs, each producing many. On hardware
that has more arithmetic to spare than memory bandwidth, which describes most modern GPUs, that is a
favorable trade. It is also why reducing the number of steps matters so much for image models, since
each step is a full pass of heavy computation, and why serving diffusion is planned around compute
capacity and step counts rather than around memory bandwidth and the KV cache.

## What you can now see

1. **A diffusion model learns to undo a little damage, and generation repeats that many times.**
   Training corrupts real examples by a random amount and asks the model to predict the
   corruption, and generation starts from pure noise and removes it a step at a time.
2. **Images form coarse to fine.** Early steps decide the composition, late steps add the detail,
   and the starting noise, set by the seed, decides which of the many possible images appears.
3. **The prompt steers every step.** A text encoder turns the prompt into vectors, attention lets
   each part of the image draw on the relevant words, and guidance pushes the result further toward
   the prompt at the cost of running the model twice per step.
4. **Most image models work in a compressed latent space and need far fewer steps than they once
   did**, thanks to better samplers, straighter paths, and distilled fast models.
5. **For text, noise becomes masking.** A text diffusion model starts from a blank response and
   fills in many positions per step, using attention that looks both ways, which brings speed and
   natural editing at the cost of clashes between words chosen together and a harder fit with the
   KV cache.
6. **Diffusion is compute-heavy where token-by-token generation is memory-heavy**, which is the
   underlying reason for its speed on a single request and for its very different serving costs.

---

## Key papers and models

**Foundations**

- Sohl-Dickstein et al., 2015, [Deep Unsupervised Learning using Nonequilibrium Thermodynamics](https://arxiv.org/abs/1503.03585): the original diffusion idea.
- Ho, Jain, and Abbeel, 2020, [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239): the modern training recipe.
- Song et al., 2021, [Score-Based Generative Modeling through Stochastic Differential Equations](https://arxiv.org/abs/2011.13456): the score-matching view of the same process.
- Dhariwal and Nichol, 2021, [Diffusion Models Beat GANs on Image Synthesis](https://arxiv.org/abs/2105.05233): the point at which diffusion took the lead.

**Images from text**

- Ho and Salimans, 2022, [Classifier-Free Diffusion Guidance](https://arxiv.org/abs/2207.12598).
- Rombach et al., 2022, [High-Resolution Image Synthesis with Latent Diffusion Models](https://arxiv.org/abs/2112.10752): the basis of Stable Diffusion.
- Nichol et al., [GLIDE](https://arxiv.org/abs/2112.10741); Ramesh et al., [DALL-E 2](https://arxiv.org/abs/2204.06125); Saharia et al., [Imagen](https://arxiv.org/abs/2205.11487): early large text-to-image systems.
- Podell et al., 2023, [SDXL](https://arxiv.org/abs/2307.01952), with open weights on [Hugging Face](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0): the model that made the images in this primer.
- Peebles and Xie, 2023, [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748): the Diffusion Transformer.
- Esser et al., 2024, [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206): Stable Diffusion 3. Black Forest Labs' [FLUX](https://github.com/black-forest-labs/flux) is a related open family.

**Fewer steps**

- Song, Meng, and Ermon, 2021, [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502) (DDIM).
- Lipman et al., 2023, [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747), and Liu et al., 2023, [Flow Straight and Fast](https://arxiv.org/abs/2209.03003) (rectified flow).
- Song et al., 2023, [Consistency Models](https://arxiv.org/abs/2303.01469), and Sauer et al., 2023, [Adversarial Diffusion Distillation](https://arxiv.org/abs/2311.17042) (SDXL Turbo).

**Video**

- Ho et al., 2022, [Video Diffusion Models](https://arxiv.org/abs/2204.03458), and OpenAI's [Sora technical report](https://openai.com/index/video-generation-models-as-world-simulators/).

**Text**

- Austin et al., 2021, [Structured Denoising Diffusion Models in Discrete State-Spaces](https://arxiv.org/abs/2107.03006) (D3PM).
- Li et al., 2022, [Diffusion-LM Improves Controllable Text Generation](https://arxiv.org/abs/2205.14217): diffusion on word vectors.
- Lou, Meng, and Ermon, 2024, [Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution](https://arxiv.org/abs/2310.16834) (SEDD).
- Sahoo et al., 2024, [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) (MDLM), and Shi et al., 2024, [Simplified and Generalized Masked Diffusion for Discrete Data](https://arxiv.org/abs/2406.04329) (MD4).
- Nie et al., 2025, [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) (LLaDA), with [code](https://github.com/ML-GSAI/LLaDA) and [weights](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct): the model that wrote the text examples here.
- Inception Labs, 2025, [Mercury: Ultra-Fast Language Models Based on Diffusion](https://arxiv.org/abs/2506.17298), and Google DeepMind's [Gemini Diffusion](https://deepmind.google/models/gemini-diffusion/).

**Background from other fields**

- Ronneberger et al., 2015, [U-Net](https://arxiv.org/abs/1505.04597); Radford et al., 2021, [CLIP](https://arxiv.org/abs/2103.00020); Raffel et al., 2020, [T5](https://arxiv.org/abs/1910.10683); Devlin et al., 2019, [BERT](https://arxiv.org/abs/1810.04805); Goodfellow et al., 2014, [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661).

---

## Glossary

| Term | Meaning |
|---|---|
| **Diffusion model** | a generator that learns to reverse a gradual corruption process, producing an output by starting from pure noise and cleaning it up over many steps. |
| **Noise level** | how much corruption has been applied, from barely any to pure noise; the model is always told the current level. |
| **Denoising step** | one run of the whole model over the whole output, which estimates the noise and removes part of it. |
| **Seed** | the number that generates the starting noise; the same seed and settings reproduce the same image. |
| **U-Net** | the design used by most early diffusion models, which shrinks the image to reason about its layout and expands it back, with shortcuts that preserve fine detail. |
| **Diffusion Transformer** | a denoising model that cuts the image into patches and treats them like tokens in a transformer. |
| **Text encoder** | a language model, such as CLIP's text half or T5, that turns the prompt into vectors the denoiser can attend to. |
| **Cross-attention** | the attention step in which each part of the image looks up the relevant words of the prompt. |
| **Classifier-free guidance** | running the model with and without the prompt and moving further in the direction the prompt adds; the guidance scale sets how far. |
| **Latent diffusion** | doing the denoising in a compressed latent space produced by an autoencoder, and decoding to pixels only at the end. |
| **Sampler** | the procedure for stepping from noise to image; better samplers reach a good image in fewer steps. |
| **Flow matching** | a training method that teaches straight paths from noise to image, so they can be followed in fewer steps. |
| **Distillation** | training a fast student model to reproduce a slow teacher's results in a few steps or one. |
| **Masked diffusion** | diffusion for text, where corruption means replacing tokens with a blank mask token and generation fills the blanks in over several steps. |
| **Bidirectional attention** | attention in which every position may look at every other, used by diffusion models because they work on all positions together. |
| **Block-wise generation** | filling a long text response one block at a time, left to right, with diffusion inside each block. |

---

*How the examples were made: the images come from SDXL base 1.0 at 1024 by 1024 pixels with its
default sampler, prompt "a lighthouse on a rocky cliff at sunset, waves crashing below, oil
painting", 30 steps, guidance 7, and seed 7 unless a figure says otherwise; the canvas row decodes
the noisy latent at each step and the guess row decodes the sampler's prediction of the clean
latent. The text comes from LLaDA-8B-Instruct with the reference low-confidence sampler, which
commits the most confident predictions at each step. Both ran on one A10G. The scripts, the raw
text traces, and the figure renderer are in
[`experiments/primer-3-diffusion/`](https://github.com/mapathak-commits/inference-wall/tree/main/experiments/primer-3-diffusion).*

---

## About the author

I am **Manas Pathak**. Questions, corrections, or a sharper way to picture any of this are all
welcome: email me at <mapathak@gmail.com> or find me on
[LinkedIn](https://www.linkedin.com/in/manas-pathak-806b002a/).

---

**Read next:** for what happens inside the token-by-token language models this primer contrasts with,
see [the second primer: what actually happens inside an LLM]({{ '/articles/primer-2/' | relative_url }}) · [All posts]({{ '/articles/' | relative_url }})

---

*Disclaimer: This blog is written and published in my personal capacity. The opinions, findings,
and conclusions expressed herein are solely my own and do not necessarily represent the views,
policies, or endorsements of my current or past employers.*
