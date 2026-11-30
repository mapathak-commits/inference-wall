---
title: "How diffusion models make images"
permalink: /articles/primer-3/
image: /assets/figures/primer3-generation.jpg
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

This primer covers how that works for images. It starts with the core idea, how a model is
trained to remove noise and how generation turns static into a picture step by step, then covers
what makes it practical: how a prompt steers the picture, why most models work on a compressed
version of the image, how the number of steps has come down, and how the same recipe produces
video. It then looks at how diffusion uses a GPU, which differs sharply from a language model
writing one token at a time. A short section near the end covers the adaptation to text, which a
future post will treat in depth.

The explanations skip the probability theory that makes the method rigorous, and the papers
linked along the way, gathered in a list at the end, have the exact version. Every example of a
model at work here was generated for this primer, the images with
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

Training a diffusion model needs a large collection of images, and every training example is
made the same way. Take a real image, pick a noise level at random, anywhere from barely grainy to
almost pure static, and add that much random Gaussian noise. Give the noisy image and the noise
level to the model and ask it to predict the noise that was added. The training code drew that noise itself, so it knows the right answer exactly. The loss is the
mean squared error between the predicted noise and the real noise, computed pixel by pixel. Some methods ask the
model to predict the clean image instead, or a blend of the two, but these are different ways of
asking the same question: which part of this image is noise?

![One training example as a pipeline: a real image and a patch of random noise go into an ADD box, producing a noisy image; the noisy image goes into a DENOISING MODEL box, which is also told the noise level, and out comes its guess of the noise; a COMPARE box checks that guess against the noise really added, and an amber arrow back to the model says adjust the weights to shrink the error](../assets/figures/primer3-d1-training.png)

Repeated over hundreds of millions of images and every noise level, this teaches the model what
real images look like at every stage of corruption. At low noise levels it learns fine detail,
such as the texture of skin, the edges of letters, and the way light falls on metal. At high noise
levels, where almost everything is hidden, it learns the large structures, such as where a horizon
usually sits, how a face is laid out, and that the sky is usually at the top.

This recipe is a large part of why diffusion works so well. Each training example is a simple
prediction with a known right answer, which makes training stable. The earlier image generators,
called [GANs](https://arxiv.org/abs/1406.2661), trained two networks against each other, and
keeping them in balance was often unstable. A diffusion model also never has to produce a
whole image from nothing. Its only job is to make an image slightly cleaner, which is much easier
to learn.

## Generating: from static to a picture

<!-- C1 cartoon (the restorer's row of easels) goes here once generated: /assets/diagrams/primer3-c1-restorer.jpg -->

Generation runs the process in reverse, in a loop. Draw a grid of pure random noise the size of
the image you want, and run the model on it with the noise level set to the maximum; it returns its
estimate of the noise in the grid. Subtract part of that estimate, which leaves a slightly less
noisy grid, lower the noise level, and run the model again. Each pass through the loop is one
**step**, and each step runs the entire model once over the entire image. The code that runs this
loop and decides how much noise to remove at each step is called the **sampler**.

The first steps are where the composition gets decided. With so much noise, the model's best guess
about the clean image is a blurry average of everything that could plausibly be there. Removing a
little noise in that direction nudges the static toward a rough layout of light and dark. Once a layout appears, the guesses become more specific, and the last steps only sharpen
texture and fine detail.

![Two rows of seven images for steps 1, 3, 6, 12, 20, 25, and 30 of a 30-step run. Top row, the canvas: colored static that only begins to show a cliff and lighthouse around step 20 and is clean at step 30. Bottom row, the model's guess of the finished image: a dark blob with an orange glow at step 1, a gray blurred cliff at step 3, a recognizable lighthouse on a cliff by step 6, and a nearly finished painting from step 12 on](../assets/figures/primer3-generation.jpg)

The figure shows both sides of one run. The top row is the canvas itself, the noisy grid the
model is working on, and the bottom row is the model's guess, at that moment, of what the finished
image will be. After the first step the guess is just a dark mass with an orange glow where the sunset will be.
By the sixth of thirty steps it shows a lighthouse on a cliff, and from about the twelfth step on
only the detail changes. The canvas, meanwhile, still looks like static until about step 20. The
picture is decided long before it becomes visible.

This is why generation takes many small steps. Jumping straight to the first guess would produce
the blurry average of all possible pictures, the dark blob in the first column. Taking a small
step and then guessing again lets the model make one decision at a time, each based on a slightly
clearer picture than the last.

The starting static determines which picture comes out. Run the same prompt from two different
grids of noise and you get two different images; run it from the same grid with the same settings
and you get the same image again. The starting grid comes from a random number generator, and its
starting value is the **seed**, which is why image tools let you fix the seed to reproduce or tweak
a result.

![Four lighthouse paintings from the same prompt with seeds 7, 11, 23, and 42: each has a lighthouse on a rocky cliff at sunset with crashing waves, but the lighthouse sits on the left in one, the right in two others, and the center in another, with different rock shapes, skies, and wave patterns](../assets/figures/primer3-seeds.jpg)

## Inside the denoising model

The denoising model does one job at every step. It receives the noisy latent and the current noise
level, and it returns its estimate of the noise, a tensor of exactly the same shape as its input.
For a 1024 by 1024 image in Stable Diffusion, that is a grid of 128 by 128 positions with four values at each position. To
make a good estimate, the model has to work at two scales at once. Telling grain apart from real
texture is a local decision, made by looking at a small neighborhood of positions. Deciding that a
smudge in one corner should become a cliff, consistent with the horizon on the far side of the
picture, requires seeing the whole image.

Two architectures do this. The first diffusion models, from about 2020 to 2023, used a U-Net, and
U-Nets still run many widely used open models, including the version of Stable Diffusion that made
the pictures here. The newest large models with published designs, such as Stable Diffusion 3,
FLUX, and video models like Sora, use a transformer instead, and new models have mostly followed
them. Both are worth knowing: the U-Net shows the problem clearly, and the transformer is where the
field has moved.

![Two panels. Left, the U-Net: a full-resolution 128 by 128 stage on the left of a U shape steps down to 64 by 64 and then to a small 32 by 32 middle, and back up the right side to full resolution, with dotted skip connections across each level; the full-resolution stages use convolutions only, the 64 by 64 stages add some attention layers and the 32 by 32 middle holds most of them, and a note says the noise level is fed into every stage. Right, the Diffusion Transformer: the latent grid is cut into patches, the patches become a row of tokens, the row passes through a stack of identical transformer blocks in which every patch attends to every other, and the tokens are reassembled into the noise estimate, with amber arrows feeding the noise level into every block](../assets/figures/primer3-d4-architectures.png)

### The U-Net: shrink to see the whole picture, then expand back

The [U-Net](https://arxiv.org/abs/1505.04597) was first designed for medical image segmentation,
and the original Stable Diffusion models, including [the version](https://arxiv.org/abs/2307.01952)
used here, are built on it. Its basic building block is the convolution, a small filter that looks at each
position together with its immediate neighbors. Convolutions are good at local texture, but each
one sees only a few positions at a time.

The U-Net gets a view of the whole picture by shrinking it. It runs a few layers at full
resolution, halves the width and height, runs more layers, and repeats. In the version used here the
latent goes from 128 by 128 to 64 by 64 to 32 by 32. Each position at the smallest scale summarizes
a large region of the image, so a small filter there spans much of the picture, and this is where
the model works out the layout. The second half mirrors the first, doubling the resolution stage
by stage until it is back at full size and produces the noise estimate.

Fine detail would be lost on the way through the small middle, so the U-Net adds skip connections
that copy the output of each shrinking stage straight across to the expanding stage of the same
size. Drawn on paper, the shrinking path, the middle, and the expanding path form a U, which gives
the architecture its name. At every stage of the way back up, the model combines the coarse
decisions coming from the middle with the sharp detail carried across from the same resolution.

Diffusion U-Nets also add attention blocks, which let every position look at every other and tie
distant parts of the picture together. These blocks also carry the cross-attention to the prompt
described in the next section. Attention over all sixteen thousand full-resolution positions would
be expensive, so the version of Stable Diffusion used here has none at full resolution, some at
the 64 by 64 scale, and most of them at the 32 by 32 scale, where the layout is decided.

### The Diffusion Transformer: every patch sees every other

Newer models replace the U-Net with a transformer, the same architecture used by language
models. The latent is cut into small square patches, two positions on a side in Stable Diffusion
3, so a 128 by 128 latent becomes 4,096 patches. Each patch is flattened into a vector and treated
as a token. The tokens pass through a stack of transformer blocks, each with attention and a
feed-forward network, like the blocks in [the second primer]({{ '/articles/primer-2/' | relative_url }}).
The difference is that there is no causal mask. Nothing is generated left to right, so every
patch attends to every other patch in every layer. At the end, each token is turned back into its
patch of the noise estimate.

A transformer has no shrinking stages, because attention gives every layer a view of the whole
image. The [Diffusion Transformer](https://arxiv.org/abs/2212.09748) paper showed that this design
keeps improving as the model grows, much as language models do, and it lets image models reuse the
training and serving infrastructure built for transformers. Large recent image models such as
[Stable Diffusion 3](https://arxiv.org/abs/2403.03206) and
[FLUX](https://github.com/black-forest-labs/flux) are built this way. The price is that attention
compares every patch with every other in every layer, so its cost grows with the square of the
number of patches, which comes back in the GPU section below.

### Telling the model how noisy its input is

Both architectures need the noise level, because the right answer depends on it. At heavy noise
the model should make broad guesses about layout, and at light noise it should only touch up
detail. The noise level is turned into a vector, much as a token is turned into an embedding, and
that vector is fed into every block. A U-Net adds it to the values at each stage, and a Diffusion
Transformer uses it to scale and shift the values inside each block. Either way, one set of weights
behaves differently depending on how noisy its input is, so a single model handles every step from
pure static to the finished image.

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
descriptions, and the version of Stable Diffusion used here combines two CLIP text encoders. Later
models add or substitute larger language encoders such as [T5](https://arxiv.org/abs/1910.10683),
which handle long and detailed prompts better. The text encoder runs once per image, since the prompt does not change
between steps.

Inside the denoising model, the image connects to the prompt through attention. In a U-Net
this is **cross-attention**: each region of the image looks up which words of the prompt are
relevant to it and pulls in their meaning. The region where a face is forming can draw on
"smiling" and "elderly", while the region at the top draws on "sunset". In the newer transformer designs, the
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
with the empty prompt. The difference between the two noise estimates points in the direction that
the prompt specifically adds, and the sampler moves further along that direction than the prompted
estimate alone would. The **guidance scale** setting in image tools controls how much further.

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

A separate, smaller model called an **autoencoder** is trained first. Its encoder half compresses an image into a much smaller grid of numbers, called the **latent**,
which keeps the image's content and structure but drops redundant pixel-level detail. Its decoder
half turns a latent back into a full image. In Stable Diffusion the latent is one eighth the width and height of the image, with four values
per position instead of three colors. A 1024 by 1024 image becomes a 128 by 128 latent, which
holds 48 times fewer numbers. The diffusion model then does all its work in this compact latent space: the
static it starts from is latent-sized, every denoising step runs on the latent, and only at the
very end does the decoder expand the final latent into pixels. The images look just as detailed,
because the decoder restores the fine texture, while each denoising step handles far fewer numbers.

![Text to image with latent diffusion: the prompt "a lighthouse at sunset" goes through a TEXT ENCODER once and becomes a row of blue prompt vectors, which feed into a DENOISER box; a small grid of random latent noise enters the denoiser, an amber loop beneath it says repeat for every step on the same small latent, and the finished small latent goes through a DECODER that turns it into the full-size lighthouse painting](../assets/figures/primer3-d2-latent.png)

Most widely used image models today, including the transformer-based ones, are latent diffusion
models in this sense. The canvas row in the generation figure above is exactly this latent, run
through the decoder at each step so that it can be seen.

## Fewer steps

Because every step runs the whole model, the number of steps sets the cost of an image, and much
of the work on diffusion since 2020 has gone into needing fewer of them.

One line of work improves the procedure for stepping. The original method took small, partly random
steps and needed hundreds or even a thousand of them. Methods such as
[DDIM](https://arxiv.org/abs/2010.02502) showed that the same trained model could take larger,
more deliberate steps and reach a good image in far fewer. These stepping procedures are the
samplers mentioned earlier, and image tools usually let you choose among them. Even with a good sampler, too few
steps leaves the job unfinished, as the same prompt and seed run for different step counts show.

![The lighthouse painting from the same seed with 2, 5, 10, and 30 steps: at 2 steps the image is a mosaic of meaningless texture; at 5 a soft, fog-bound cliff with a small dark lighthouse; at 10 a clear painting close to the final one; at 30 the finished painting with full detail](../assets/figures/primer3-steps.jpg)

A second line changes what the model learns. [Flow matching](https://arxiv.org/abs/2210.02747) and the closely related [rectified
flow](https://arxiv.org/abs/2209.03003) train the model to move from noise to image along paths
that are as straight as possible. A straight path can be followed in a few large steps, where the
winding paths of the original method needed many small ones. Many recent image models, including
Stable Diffusion 3 and FLUX, are trained this way.

A third line trains a fast student from a slow teacher. [Consistency
models](https://arxiv.org/abs/2303.01469) and adversarial distillation, the method behind
[SDXL Turbo](https://arxiv.org/abs/2311.17042), teach a model to jump from any noise level
directly to the final image, so that it can generate in a handful of steps or even one. These fast
models usually trade some variety or fine detail for the speed, and they are what make real-time,
type-and-watch image generation possible.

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

Every model in this series does two kinds of work on the GPU: it reads its weights from memory, and
it does arithmetic with them. A GPU can do far more arithmetic than its memory can feed. A modern
data-center GPU performs a few hundred operations in the time it takes to read one byte from its
memory, and that ratio is the GPU's balance point. Whether a step is limited by memory or by
arithmetic depends on how many operations it does for each byte it reads, often called its
arithmetic intensity. A step below the balance point leaves the arithmetic units waiting for data
and is **memory-bound**. A step above it keeps them busy while memory waits, and is
**compute-bound**.

A language model writing one token at a time sits far below that line. It multiplies each weight
matrix by a single vector, the new token, so each two-byte weight is read from memory to take part
in one multiply and one add, about one operation per byte. The arithmetic units are idle almost all
of the time, which is why the rest of the series measures everything in bytes moved per token, and
why batching many users into one step is nearly free. Prefill, the step in which
[the first primer]({{ '/articles/primer/' | relative_url }}) reads a whole prompt, multiplies the
same weights by a matrix with one row per prompt token. A 2,000-token prompt does roughly 2,000
operations per byte, well past the balance point, so prefill is compute-bound.

A diffusion step is in the same position as prefill, and often further past the line, because each
weight is applied at every position of the latent. In the U-Net used here, a convolution at full
resolution applies each of its weights at all 16,384 positions of the 128 by 128 grid, and even the
smallest 32 by 32 stage applies them at 1,024 positions. A transformer-based model applies each
weight to 4,096 patch tokens for a 1024-pixel image. Every one of these is several times past the
balance point, so a diffusion step is compute-bound even for a single image for a single user, and
a 30-step image is 30 such passes in a row.

![A horizontal bar chart on a log scale of operations per byte of weights read, with a shaded band marking a GPU's balance point at about 150 to 400. A language model writing one token sits at 1, far to the left in the memory-bound region. Prefill of a 2,000-token prompt sits at 2,000, and the diffusion steps sit at 1,024 for the U-Net's smallest stage, 4,096 for a transformer model at 1024 pixels, and 16,384 for the U-Net's full-resolution stage, all to the right in the compute-bound region](../assets/figures/primer3-d5-ops-per-byte.png)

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
  position, so a 12-billion-parameter transformer such as FLUX does much more work per step than
  the 2.6-billion-parameter U-Net used here.

### What it means for serving

The same fact turns several habits from language model serving around.

- Batching helps much less. A language model server adds requests to a decode step almost for free,
  because the weights are read once anyway and the arithmetic units were idle, as
  [Part 3]({{ '/articles/part-3/' | relative_url }}) measured. A diffusion step has no idle
  arithmetic to fill, so four images at once take close to four times as long as one, and the cost
  per image barely falls. Diffusion servers therefore tend to keep batches small to protect latency,
  and add GPUs to add capacity.
- The GPU to buy is the one with the most arithmetic. Language model decode is priced by memory
  bandwidth, which is why [Part 9]({{ '/articles/part-9/' | relative_url }}) found that a CPU with
  fast memory can rival a GPU. Diffusion is priced by the arithmetic throughput of the GPU,
  especially in the low-precision formats the model can use.
- Smaller number formats help only if the arithmetic runs in them.
  [Part 6]({{ '/articles/part-6/' | relative_url }}) compressed a language model's weights so that
  each token moved fewer bytes, which speeds up a memory-bound step. A compute-bound step gains
  little from smaller weights alone, which save memory but are expanded back before the arithmetic.
  What speeds it up is doing the matrix multiplies themselves in a smaller format, such as 8-bit,
  on GPUs with hardware support for it.
- Per-step overheads matter less. [Part 11]({{ '/articles/part-11/' | relative_url }}) showed that
  the CPU's cost of launching kernels is a large share of a small decode step. A diffusion step's
  kernels are large and long-running, so launch overhead is a small share of the step, while
  efficient attention kernels such as the [FlashAttention]({{ '/articles/part-8/' | relative_url }})
  family matter more as resolution grows.
- Memory use is fixed per image. A diffusion model has no cache that grows during generation the
  way a language model's KV cache does. Memory holds the weights, the text encoders, and the
  activations of one step, which grow with resolution. In some recent models the text encoder is as
  large as the denoiser, even though it runs only once per image, so servers often move it off the
  GPU after use. The decoder needs a burst of extra memory at the end, when it expands the latent to
  full size, which is why very large images are often decoded in tiles.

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
gains speed by writing many words per step and loses quality when too many are chosen at once. A
future post will cover text diffusion and what it means for serving.

## Key takeaways

1. **A diffusion model learns to undo a little damage, and generation repeats that many times.**
   Training corrupts real images by a random amount and asks the model to predict the corruption;
   generation starts from pure noise and removes it a step at a time.
2. **Images form coarse to fine.** Early steps decide the composition and late steps add the
   detail, and the starting noise, set by the seed, decides which of the many possible images
   appears.
3. **The denoiser must see local texture and the whole picture.** U-Nets do it by shrinking and
   expanding the image, and the newer transformer models, which most new models use, do it with
   attention between every pair of patches.
4. **The prompt steers every step.** A text encoder turns the prompt into vectors, attention lets
   each part of the image draw on the relevant words, and guidance pushes the result further toward
   the prompt by running the model twice per step.
5. **Most image models work on a small compressed latent and need far fewer steps than they once
   did**, thanks to better samplers, straighter paths, and distilled fast models. Video is the same
   recipe with time added.
6. **Every diffusion step is compute-bound, like a prefill.** Each weight read is applied at
   thousands of positions, far past a GPU's balance point, so the arithmetic units are the
   bottleneck even for a single image.
7. **The cost of an image is set by steps, resolution, guidance, and model size**, and serving
   follows from that: batching helps little, GPUs are chosen for arithmetic throughput, and faster
   arithmetic formats help where smaller weights alone do not.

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

**Text, for the future post**

- Sahoo et al., 2024, [Simple and Effective Masked Diffusion Language Models](https://arxiv.org/abs/2406.07524) (MDLM).
- Nie et al., 2025, [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) (LLaDA), with [code](https://github.com/ML-GSAI/LLaDA) and [weights](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct).
- Inception Labs, 2025, [Mercury](https://arxiv.org/abs/2506.17298), and Google DeepMind's [Gemini Diffusion](https://deepmind.google/models/gemini-diffusion/).

**Background from other fields**

- Ronneberger et al., 2015, [U-Net](https://arxiv.org/abs/1505.04597); Radford et al., 2021, [CLIP](https://arxiv.org/abs/2103.00020); Raffel et al., 2020, [T5](https://arxiv.org/abs/1910.10683); Goodfellow et al., 2014, [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661).

---

## Glossary

| Term | Meaning |
|---|---|
| **Diffusion model** | a generator that learns to reverse a gradual corruption process, producing an output by starting from pure noise and cleaning it up over many steps. |
| **Noise level** | how much corruption has been applied, from barely any to pure noise; the model is always told the current level. |
| **Denoising step** | one run of the whole model over the whole output, which estimates the noise and removes part of it. |
| **Seed** | the starting value of the random number generator that draws the starting noise; the same seed and settings reproduce the same image. |
| **U-Net** | the design used by most early diffusion models, which shrinks the image to reason about its layout and expands it back, with shortcuts that preserve fine detail. |
| **Diffusion Transformer** | a denoising model that cuts the image into patches and treats them like tokens in a transformer. |
| **Text encoder** | a language model, such as CLIP's text half or T5, that turns the prompt into vectors the denoiser can attend to. |
| **Classifier-free guidance** | running the model with and without the prompt and moving further in the direction the prompt adds; the guidance scale sets how far. |
| **Latent diffusion** | doing the denoising in a compressed latent space produced by an autoencoder, and decoding to pixels only at the end. |
| **Sampler** | the loop that steps from noise to image, deciding how much estimated noise to remove at each step; better samplers reach a good image in fewer steps. |
| **Distillation** | training a fast student model to reproduce a slow teacher's results in a few steps or one. |
| **Memory-bound / compute-bound** | whether a step's speed is limited by reading weights from memory, as in token-by-token decode, or by the arithmetic itself, as in prefill and every diffusion step. |
| **Masked diffusion** | diffusion for text, where corruption means blanking out tokens and generation fills the blanks in over several steps. |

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
