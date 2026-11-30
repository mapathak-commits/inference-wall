---
title: "How diffusion models make images"
permalink: /articles/primer-3/
image: /assets/diagrams/primer3-c1-restorer.jpg
---

*A reference companion for "The Inference Wall". How a diffusion model turns random static into
a picture, how the same idea extends to video, and why it keeps a GPU busy in a way the language
models in the rest of the series do not. No benchmarks, no equations, no notation. Draft.*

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
where it has been the leading approach for several years, and it has more recently been adapted to
text.

The animation below shows one such run. The model starts from static, a grid of random values with
no picture in it at all. It guesses what image might be hidden underneath, removes a little of
the noise in that direction, and looks again. After thirty rounds the static has become
a painting of a lighthouse, because that is what the prompt asked for.

![An animation of one image being generated: thirty frames of colored static that slowly give way to an oil painting of a white lighthouse on a dark cliff at sunset, with waves crashing below](../assets/figures/primer3-denoising.gif)

*Thirty denoising steps, one frame per step, ending in the finished picture.*

This primer covers how that works for images: how a model is trained to remove noise, how
generation turns static into a picture, why most models work on a compressed version of the image,
what the denoising model looks like inside, how a prompt steers it, and how the number of steps has
come down. It then looks at how
diffusion uses a GPU, which differs sharply from a language model writing one token at a time, and
ends with short notes on video and text. The papers linked along the way, gathered in a list at the
end, have the probability theory this primer skips. Every example of a model at work here was
generated for this primer, the images with
[Stable Diffusion](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0).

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

The name comes from physics, where diffusion describes structure spreading out into uniform
randomness over time. The noising process does the same to an image, and the model learns to run
it backward. The modern form of the method comes from [a 2020 paper by Ho, et
al.](https://arxiv.org/abs/2006.11239), which built on [earlier work by Sohl-Dickstein, et
al.](https://arxiv.org/abs/1503.03585). Within a year, [diffusion models were producing better
images than the previous best methods](https://arxiv.org/abs/2105.05233).

## Training: teaching a model to remove noise

Every training example is made the same way. Take a real image, pick a noise level at random,
anywhere from barely grainy to almost pure static, and add that much random Gaussian noise. Give the
noisy image and the noise level to the model and ask it to predict the noise that was added. The
training code drew that noise itself, so it knows the right answer exactly, and the loss is the mean
squared error between the predicted and the real noise. Some methods predict the clean image
instead, or a blend of the two, which asks the same question: which part of this image is noise?

![One training example as a pipeline: a real image and a patch of random noise go into an ADD box, producing a noisy image; the noisy image goes into a DENOISING MODEL box, which is also told the noise level, and out comes its guess of the noise; a COMPARE box checks that guess against the noise really added, and an amber arrow back to the model says adjust the weights to shrink the error](../assets/figures/primer3-d1-training.png)

Repeated over hundreds of millions of images and every noise level, this teaches the model what real
images look like at every stage of corruption. At low noise it learns fine detail, such as the
texture of skin and the edges of letters. At high noise, where almost everything is hidden, it
learns large structures, such as where a horizon usually sits and how a face is laid out.

This recipe is a large part of why diffusion works so well. Each example is a simple prediction with
a known right answer, which makes training stable. The earlier image generators, called
[GANs](https://arxiv.org/abs/1406.2661), trained two networks against each other, and keeping them in
balance was often unstable. A diffusion model also never has to produce a whole image at once; it
only learns to make an image slightly cleaner, which is much easier.

## Generating: from static to a picture

![A row of six easels holding the same canvas at successive moments: on the left it is covered in gray static, the next easels show only a dark cliff mass and a warm glow through the speckle, then a soft lighthouse silhouette, and on the right a crisp painting of a white lighthouse on a rocky cliff at sunset; restorers with swabs move along the row cleaning a little at each easel, with a small pile of used swabs on the floor](../assets/diagrams/primer3-c1-restorer.jpg)

*Generation as restoration: the same canvas is cleaned a little at every step, the large shapes appear first, and the fine detail comes last.*

Generation runs the process in reverse, in a loop. Draw a grid of pure random noise and run the
model on it with the noise level set to the maximum; it returns its estimate of the noise. Subtract
part of that estimate, lower the noise level, and run the model again. Each pass through the loop is
one **step**, and each step runs the entire model over the entire image. The code that runs this
loop and decides how much noise to remove at each step is called the **sampler**.

The first steps decide the composition. With so much noise, the model's best guess about the clean
image is a blurry average of everything that could plausibly be there, and removing a little noise
in that direction nudges the static toward a rough layout of light and dark. Once a layout appears,
the guesses become more specific, and the last steps only sharpen detail.

![Two rows of seven images for steps 1, 3, 6, 12, 20, 25, and 30 of a 30-step run. Top row, the canvas: colored static that only begins to show a cliff and lighthouse around step 20 and is clean at step 30. Bottom row, the model's guess of the finished image: a dark blob with an orange glow at step 1, a gray blurred cliff at step 3, a recognizable lighthouse on a cliff by step 6, and a nearly finished painting from step 12 on](../assets/figures/primer3-generation.jpg)

The figure shows both sides of one run: the canvas the model is working on, and its guess at each
step of what the finished image will be. After the first step the guess is a dark mass with an
orange glow where the sunset will be. By step 6 of 30 it shows a lighthouse on a cliff, and from
about step 12 only the detail changes, while the canvas still looks like static until about step
20. Jumping straight to the first guess would produce only that blurry average, so the model takes
small steps and guesses again after each one, making one decision at a time on a slightly clearer
picture.

The starting static decides which picture comes out. The same prompt from two different grids of
noise gives two different images, and the same grid with the same settings gives the same image
again. The grid comes from a random number generator whose starting value is the **seed**, which is
why image tools let you fix the seed to reproduce a result.

![Four lighthouse paintings from the same prompt with seeds 7, 11, 23, and 42: each has a lighthouse on a rocky cliff at sunset with crashing waves, but the lighthouse sits on the left in one, the right in two others, and the center in another, with different rock shapes, skies, and wave patterns](../assets/figures/primer3-seeds.jpg)

## Working in a compressed space: latent diffusion

Running a large model over every pixel of a high-resolution image, dozens of times, is expensive,
and most of that work goes into detail the eye barely registers.
[Latent diffusion](https://arxiv.org/abs/2112.10752), the basis of Stable Diffusion, fixes this with
a separate, smaller model called an **autoencoder**. Its encoder compresses an image into a much
smaller grid of numbers, the **latent**, that keeps the content and structure, and its decoder turns
a latent back into a full image. In the version of Stable Diffusion used here, the latent is one eighth the
width and height of the image, with four values per position instead of three colors, so a 1024 by
1024 image becomes a 128 by 128 latent holding 48 times fewer numbers. Stable Diffusion 3 keeps the
same 128 by 128 size with sixteen values per position.

The diffusion model does all its work on the latent: it starts from latent-sized static, every step
runs on the latent, and only at the end does the decoder expand the result into pixels, restoring
the fine texture. The canvas row in the generation figure is this latent, decoded at each step so it
can be seen, and most image models today, transformer-based ones included, work this way.

![Text to image with latent diffusion: the prompt "a lighthouse at sunset" goes through a TEXT ENCODER once and becomes a row of blue prompt vectors, which feed into a DENOISER box; a small grid of random latent noise enters the denoiser, an amber loop beneath it says repeat for every step on the same small latent, and the finished small latent goes through a DECODER that turns it into the full-size lighthouse painting](../assets/figures/primer3-d2-latent.png)

## Inside the denoising model

The denoising model takes the noisy latent and the current noise level and returns its estimate of
the noise, a tensor of exactly the same shape as its input. To estimate well, it has to judge at two
scales. Telling grain from real texture is a local decision about a small neighborhood of positions,
while deciding that a smudge in one corner should become a cliff that matches the horizon needs the
whole picture. Current large image and video models, including
[Stable Diffusion 3](https://arxiv.org/abs/2403.03206), [FLUX](https://github.com/black-forest-labs/flux),
and Sora, do this with a transformer, the same architecture used by language models, in a design
known as the [Diffusion Transformer](https://arxiv.org/abs/2212.09748).

![A Diffusion Transformer as a left-to-right pipeline: a noisy latent cut into a grid of patches goes through a PATCHIFY box, labeled linear plus position, and becomes a row of image tokens, joined by blue prompt tokens; the combined row enters a stack of TRANSFORMER BLOCK boxes, each doing attention over all tokens and then a feed-forward step, repeated many times with no causal mask, while amber arrows feed the noise level into every block to scale and shift its values; the output goes through an UNPATCHIFY box and comes out as a noise estimate with the same shape as the latent](../assets/figures/primer3-d4-architectures.png)

### From latent to tokens

A transformer works on a sequence of tokens, so the first layer turns the latent into one. It cuts
the latent into small square patches, two positions on a side in Stable Diffusion 3, so a 128 by 128
latent becomes a 64 by 64 grid of 4,096 patches. A linear layer projects each patch's values into a
vector of the model's width, the image equivalent of a token embedding. Attention on its own has no
idea where a token sits, so each patch also gets a position embedding that encodes its row and
column, which is how the model knows that one patch is the sky above another.

### The transformer blocks

The tokens then pass through a stack of transformer blocks like those in
[the second primer]({{ '/articles/primer-2/' | relative_url }}), each with attention followed by
a feed-forward network. Attention is where the whole picture comes in: every patch compares itself
with every other patch and pulls in what is relevant, so the patches forming the top of a lighthouse
line up with the patches forming its base. The feed-forward network then works on each patch on its
own, refining local detail. Unlike a language model, there is no causal mask. Nothing is generated
left to right, so every patch attends to every other patch, before and after it, in every layer.

A final linear layer turns each token back into its patch, and the patches are reassembled into a
tensor the shape of the latent. Models trained with flow matching, covered under fewer steps below,
such as Stable Diffusion 3 and FLUX, predict the direction from noise toward the image instead of
the noise itself, but the output has the same
shape and the sampler uses it the same way.

### Telling every block the noise level

The model needs the noise level because at heavy noise it should make broad guesses about layout,
and at light noise it should only touch up detail. The noise level is turned into a vector, much as a
token becomes an embedding, and every block uses that vector to scale and shift its values, a
technique called adaptive layer normalization. One set of weights can then handle every step from
pure static to the finished image. The prompt enters through attention, as the next section
describes.

The [Diffusion Transformer](https://arxiv.org/abs/2212.09748) paper showed that this design keeps improving as the model grows, much as language models
do, and it lets image models reuse the training and serving infrastructure built for transformers.
The price is that attention compares every patch with every other in every layer, so its cost grows
with the square of the number of patches, which comes back in the GPU section.

### Earlier models: the U-Net

Diffusion models from about 2020 to 2023, including [the version of Stable Diffusion](https://arxiv.org/abs/2307.01952)
that made the pictures here, used a [U-Net](https://arxiv.org/abs/1505.04597) instead. It is a mostly
convolutional network that halves the image's width and height a few times to see the overall
layout, doubles it back up, and uses skip connections to carry fine detail across, with attention
only at the coarser scales. U-Nets still run many popular open models, but new large models have
moved to transformers.

## Steering the picture with words

To make a model draw what a prompt asks for, it is trained on images paired with captions, and the
caption is given to the model alongside the noisy image at every step. OpenAI's
[GLIDE](https://arxiv.org/abs/2112.10741) and [DALL-E 2](https://arxiv.org/abs/2204.06125) and
Google's [Imagen](https://arxiv.org/abs/2205.11487) were early systems that made this work at scale.

The caption first goes through a **text encoder**, a separate language model that turns the words
into a sequence of vectors. Early models used the text half of [CLIP](https://arxiv.org/abs/2103.00020),
a model trained to match images with their descriptions. Later models add larger encoders such as
[T5](https://arxiv.org/abs/1910.10683), which handle long, detailed prompts better; Stable Diffusion
3 combines two CLIP encoders with T5. The encoder runs
once per image, since the prompt does not change between steps.

Inside the transformer, the prompt's vectors are placed in the same sequence as the image's patch
tokens, and attention runs over both. Each patch can then look up the words relevant to it, so the
patches where a face is forming draw on "smiling" while the patches at the top draw on "sunset".
Stable Diffusion 3 gives the text tokens and the image tokens separate weights and joins them only
in attention. Older U-Net models do the same lookup in a separate step called cross-attention.
Either way, the prompt shapes every step, especially the early ones where the layout is decided.

## Guidance: turning up the prompt

On its own, conditioning on the caption produces images that only loosely follow the prompt. The fix
that nearly every text-to-image model uses is
[classifier-free guidance](https://arxiv.org/abs/2207.12598). During training, the caption is
sometimes replaced with an empty prompt, so the same model learns to denoise toward a particular
description and toward any plausible image. At generation time, each step runs the model twice,
with the prompt and without it. The difference between the two noise estimates points in the
direction the prompt adds, and the sampler moves further along it than the prompted estimate alone
would. The **guidance scale** sets how much further.

![Four versions of the lighthouse painting from the same seed at guidance 1, 3, 7, and 15: at 1 the lighthouse is a faint ghost in the haze; at 3 and 7 it is clear and well lit; at 15 the colors are harsher, the sky is streaked, and a red-roofed building the prompt never mentioned has appeared beside the lighthouse](../assets/figures/primer3-guidance.jpg)

Moderate guidance gives sharper images that follow the prompt closely, and too much makes them
oversaturated and less varied. In the figure, guidance 1, which applies no extra push, leaves the
lighthouse a faint ghost in the haze; 3 and 7 paint it clearly; and at 15 the colors turn harsh and
a red-roofed building the prompt never asked for appears. Guidance also doubles the work of every
step, which is one reason later methods build the effect into the model directly.

## Fewer steps

Every step runs the whole model, so the number of steps sets the cost of an image, and much of the
work on diffusion since 2020 has gone into needing fewer of them. Three lines of work have
contributed.

Better samplers take larger steps with the same trained model. The original method needed hundreds
or a thousand small, partly random steps, and methods such as [DDIM](https://arxiv.org/abs/2010.02502)
showed that larger, more deliberate steps reach a good image in far fewer. Too few still leaves the
job unfinished, as the same prompt and seed run for different step counts show.

![The lighthouse painting from the same seed with 2, 5, 10, and 30 steps: at 2 steps the image is a mosaic of meaningless texture; at 5 a soft, fog-bound cliff with a small dark lighthouse; at 10 a clear painting close to the final one; at 30 the finished painting with full detail](../assets/figures/primer3-steps.jpg)

[Flow matching](https://arxiv.org/abs/2210.02747) and the closely related
[rectified flow](https://arxiv.org/abs/2209.03003) train the model to move from noise to image along
paths that are as straight as possible, which can be followed in a few large steps. Stable
Diffusion 3 and FLUX are trained this way. Distillation trains a fast student from a slow teacher:
[consistency models](https://arxiv.org/abs/2303.01469) and adversarial distillation, the method
behind [SDXL Turbo](https://arxiv.org/abs/2311.17042), teach a model to jump from any noise level
to the final image in a handful of steps or one, usually at some cost in variety or detail. These
fast models are what make real-time, type-and-watch image generation possible.

## Video: the same idea with time added

Video generators such as OpenAI's
[Sora](https://openai.com/index/video-generation-models-as-world-simulators/), Google's
[Veo](https://deepmind.google/models/veo/), and Alibaba's open [Wan](https://github.com/Wan-Video/Wan2.1)
use the same recipe with time added to the latent. The autoencoder compresses a clip across
neighboring frames as well as within each frame, and the model denoises every frame of a short
clip together, starting from static that fills all of them. Because every frame settles at the
same steps, a face or a building stays consistent instead of flickering from frame to frame. The
cost grows quickly with length, since every extra second adds frames that every step must
process, and attention across the whole clip grows faster still.

## Why diffusion keeps a GPU busy

![Two workshops side by side, each with shelves of ledgers and a conveyor belt feeding a worker. On the left the worker has finished with one ledger after writing a single small note and sits idle, chin in hand, while the next ledger is still far down the belt. On the right the worker holds one open ledger and paints energetically across a large wall of canvas panels where a picture of a lighthouse at sunset is forming on every panel at once, while several ledgers pile up at the end of the belt](../assets/diagrams/primer3-c2-workshop.jpg)

*Writing one token, each ledger of weights feeds a single small note and the worker waits on the belt. In a diffusion step, each ledger is applied across the whole picture, and the belt waits on the worker.*

Every model in this series does two kinds of work on the GPU: it reads its weights from memory, and
it does arithmetic with them. A modern data-center GPU performs a few hundred operations in the time
it takes to read one byte from its memory, and that ratio is the GPU's balance point. Whether a step is limited by memory or by
arithmetic depends on how many operations it does for each byte it reads, often called its
arithmetic intensity. A step below the balance point leaves the arithmetic units waiting for data
and is **memory-bound**. A step above it keeps them busy while memory waits, and is
**compute-bound**.

A language model writing one token at a time sits far below that line. It multiplies each weight
matrix by a single vector, the new token, so each two-byte weight is read from memory to take part
in one multiply and one add, about one operation per byte. The arithmetic units are idle almost all
of the time, which is why the rest of the series measures everything in bytes moved per token, and
why batching many users into one step is nearly free. Prefill, which
[the first primer]({{ '/articles/primer/' | relative_url }}) describes as reading the whole prompt at
once, multiplies the same weights by a matrix with one row per prompt token. A 2,000-token prompt does roughly 2,000
operations per byte, well past the balance point, so prefill is compute-bound.

A diffusion step is in the same position as prefill, and often further past the line, because a
Diffusion Transformer applies each weight to every patch token at once. That is 4,096 tokens for a
1024-pixel image, 16,384 for a 2048-pixel image, and still 1,024 for a small 512-pixel one. Every
one of these is several times past the balance point, so a diffusion step is compute-bound even for
a single image for a single user, and a 30-step image is 30 such passes in a row. U-Nets land in the
same place, since each convolution weight is applied at every position of its stage.

![A horizontal bar chart on a log scale of operations per byte of weights read, with a shaded band marking a GPU's balance point at about 150 to 400. A language model writing one token sits at 1, far to the left in the memory-bound region. Prefill of a 2,000-token prompt sits at 2,000, and diffusion steps sit at 1,024 patches for a 512-pixel image, 4,096 for a 1024-pixel image, and 16,384 for a 2048-pixel image, all to the right in the compute-bound region](../assets/figures/primer3-d5-ops-per-byte.png)

![Two panels. Left, writing one token at a time: four rows, each showing the full stack of the model's weights feeding a single new amber token at the end of a growing row of earlier tokens. Right, one diffusion step: the same stack of weights read once, with arrows fanning out to a six-by-six grid of amber cells, every patch or position updated at once](../assets/figures/primer3-d3-gpu.png)

### What makes an image expensive

Because the arithmetic units set the pace, the time to make an image follows the amount of
arithmetic it needs, and that comes down to a few multipliers.

- The number of steps is the largest. The total cost is the steps times the cost of one step, so
  the samplers, straighter paths, and distilled models described earlier cut the cost directly. An
  image made in four steps does a small fraction of the work of one made in thirty.
- Resolution costs more than it looks. Doubling the width and height quadruples the number of
  positions, so most layers do four times the work, and attention, which compares every position
  with every other, does about sixteen times as much. Models are trained at a native size and
  usually generate there, with a separate upscaling step for larger pictures.
- Guidance doubles the work, since the model runs once with the prompt and once without. The two
  passes usually run together as a batch of two, and on a compute-bound GPU that batch takes nearly
  twice as long as one pass. Some recent models are trained with guidance built in so that they
  need only one pass.
- Model size matters in proportion. A model with more parameters does more arithmetic at every
  position, so a 12-billion-parameter model such as FLUX does several times the work per step of
  the 2-billion-parameter Stable Diffusion 3 Medium.

### What it means for serving

The same fact turns several habits from language model serving around.

- Batching helps much less. A language model server adds requests to a decode step almost for free,
  because the arithmetic units were idle, as [Part 3]({{ '/articles/part-3/' | relative_url }})
  measured. A diffusion step has no idle arithmetic, so four images at once take close to four times
  as long as one. Diffusion servers tend to keep batches small to protect latency and add GPUs to
  add capacity.
- The GPU to choose is the one with the most arithmetic. Decode is priced by memory bandwidth, which
  is why [Part 9]({{ '/articles/part-9/' | relative_url }}) found a CPU with fast memory can rival a
  GPU. Diffusion is priced by arithmetic throughput, especially in the low-precision formats the
  model can use.
- Smaller number formats help only if the arithmetic runs in them.
  [Part 6]({{ '/articles/part-6/' | relative_url }}) shrank a language model's weights so each token
  moved fewer bytes. A compute-bound step gains little from that, since the weights are expanded
  back before the arithmetic; it speeds up when the matrix multiplies themselves run in a smaller
  format, such as 8-bit, on GPUs built for it.
- Per-step overheads matter less. Kernel launch cost, a large share of a small decode step in
  [Part 11]({{ '/articles/part-11/' | relative_url }}), is small next to a diffusion step's large
  kernels, while efficient attention kernels such as
  [FlashAttention]({{ '/articles/part-8/' | relative_url }}) matter more as resolution grows.
- Memory use is fixed per image. There is no cache that grows during generation the way a language
  model's KV cache does. Memory holds the weights, the text encoders, and one step's activations,
  which grow with resolution. In some recent models the text encoder is as large as the denoiser,
  though it runs once per image, so servers often move it off the GPU after use, and very large
  images are decoded in tiles to limit the decoder's memory burst at the end.

Video takes all of this further. Its latent multiplies the positions of an image by the number of
latent frames, so each step does the arithmetic of a prefill tens of thousands of tokens long, and
attention, whose work grows with the square of the number of positions, takes a larger share.

## A brief look at text

Diffusion has also been adapted to text, where noise cannot be added to a discrete word. Masked
diffusion replaces noise with blanks. Training hides a random fraction of a passage and asks the
model to fill it in, and generation starts from an entirely blank response and fills in the
positions the model is most confident about, several per step, until none are left. Open models
such as [LLaDA](https://github.com/ML-GSAI/LLaDA) and commercial ones such as Inception Labs'
[Mercury](https://arxiv.org/abs/2506.17298) and Google DeepMind's
[Gemini Diffusion](https://deepmind.google/models/gemini-diffusion/) show the approach working. It
gains speed by writing many words per step and loses quality when too many are chosen at once.

## Key takeaways

1. **A diffusion model learns to undo a little damage, and generation repeats that many times**,
   starting from pure noise and removing it a step at a time.
2. **Images form coarse to fine.** Early steps decide the composition, late steps add detail, and
   the seed decides which of the many possible images appears.
3. **The denoiser is a transformer over image patches.** Attention between every pair of patches
   lets it see the whole picture, and the noise level and the prompt reach every block.
4. **The prompt steers every step** through a text encoder and attention, and guidance pushes
   further toward it by running the model twice per step.
5. **Most image models work on a small compressed latent and need far fewer steps than they once
   did**, thanks to better samplers, straighter paths, and distillation.
6. **Every diffusion step is compute-bound, like a prefill.** Each weight read is applied at
   thousands of positions, far past a GPU's balance point, even for a single image.
7. **The cost of an image is set by steps, resolution, guidance, and model size.** Batching helps
   little, GPUs are chosen for arithmetic throughput, and faster arithmetic formats help where
   smaller weights alone do not.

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

- Ho et al., 2022, [Video Diffusion Models](https://arxiv.org/abs/2204.03458); OpenAI's [Sora technical report](https://openai.com/index/video-generation-models-as-world-simulators/); Google DeepMind's [Veo](https://deepmind.google/models/veo/); Alibaba's open [Wan](https://github.com/Wan-Video/Wan2.1) models.

**Text**

- Nie et al., 2025, [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) (LLaDA); Inception Labs, 2025, [Mercury](https://arxiv.org/abs/2506.17298); Google DeepMind's [Gemini Diffusion](https://deepmind.google/models/gemini-diffusion/).

---

*How the examples were made: the images come from SDXL base 1.0 at 1024 by 1024 pixels with its
default sampler, prompt "a lighthouse on a rocky cliff at sunset, waves crashing below, oil
painting", 30 steps, guidance 7, and seed 7 unless a figure says otherwise; the canvas row decodes
the noisy latent at each step and the guess row decodes the sampler's prediction of the clean
latent.*

---

## About the author

I am **Manas Pathak**. Questions, corrections, or a sharper way to picture any of this are all
welcome: email me at <mapathak@gmail.com> or find me on
[LinkedIn](https://www.linkedin.com/in/manas-pathak-806b002a/).

---

**Read next:** for the token-by-token language models this primer contrasts with,
see [the second primer: what actually happens inside an LLM]({{ '/articles/primer-2/' | relative_url }}) · [All posts]({{ '/articles/' | relative_url }})

---

*Disclaimer: This blog is written and published in my personal capacity. The opinions, findings,
and conclusions expressed herein are solely my own and do not necessarily represent the views,
policies, or endorsements of my current or past employers.*
