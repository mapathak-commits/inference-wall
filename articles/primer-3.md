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
no picture in it at all, makes a guess about what image might be hidden underneath, removes a
little of the noise in that direction, and looks again. After thirty rounds the static has become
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
model at work here was generated for this primer on one GPU, the images with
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
randomness over time; the noising process does that to an image, and the model learns to run it
backward. The modern form of the method
was laid out in [a 2020 paper by Ho, et al.](https://arxiv.org/abs/2006.11239), building on
[earlier work by Sohl-Dickstein, et al.](https://arxiv.org/abs/1503.03585), and within a year
[diffusion models were producing better images than the previous best methods](https://arxiv.org/abs/2105.05233).

## Training: teaching a model to remove noise

Training a diffusion model needs a large collection of images, and every training example is
made the same way. Take a real image, pick a noise level at random, anywhere from barely grainy to
almost pure static, and add that much random Gaussian noise. Give the noisy image and the noise
level to the model and ask it to predict the noise that was added. The training code drew that
noise itself, so the target is known exactly, and the loss is simply how far the predicted noise
is from the real noise, measured pixel by pixel as a mean squared error. Some methods ask the
model to predict the clean image instead, or a blend of the two, but these are different ways of
asking the same question: which part of this image is noise?

![One training example as a pipeline: a real image and a patch of random noise go into an ADD box, producing a noisy image; the noisy image goes into a DENOISING MODEL box, which is also told the noise level, and out comes its guess of the noise; a COMPARE box checks that guess against the noise really added, and an amber arrow back to the model says adjust the weights to shrink the error](../assets/figures/primer3-d1-training.png)

Repeated over hundreds of millions of images and every noise level, this teaches the model what
real images look like at every stage of corruption. At low noise levels it learns fine detail,
such as the texture of skin, the edges of letters, and the way light falls on metal. At high noise
levels, where almost everything is hidden, it learns the large structures, such as where a horizon
usually sits, how a face is laid out, and that the sky is usually at the top.

This recipe is a large part of diffusion's success. Every example is a simple prediction with a
known right answer, so training is stable, without the delicate balancing between two competing
networks that the earlier image generators called [GANs](https://arxiv.org/abs/1406.2661) needed,
and the model never has to produce a whole image from nothing, only to make one slightly cleaner.

## Generating: from static to a picture

<!-- C1 cartoon (the restorer's row of easels) goes here once generated: /assets/diagrams/primer3-c1-restorer.jpg -->

Generation runs the process in reverse, in a loop. Draw a grid of pure random noise the size of
the image you want, and run the model on it with the noise level set to the maximum; it returns its
estimate of the noise in the grid. Subtract part of that estimate, which leaves a slightly less
noisy grid, lower the noise level, and run the model again. Each pass through the loop is one
**step**, and each step runs the entire model once over the entire image. The code that runs this
loop and decides how much noise to remove at each step is called the **sampler**.

The first steps are where the composition gets decided. With so much noise, the model's best
guess about the clean image is a blurry average of everything that could plausibly be there, and
removing a little noise in that direction nudges the static toward a rough layout of light and
dark. Once a layout appears, the guesses become more specific, and the last steps only sharpen
texture and fine detail.

![Two rows of seven images for steps 1, 3, 6, 12, 20, 25, and 30 of a 30-step run. Top row, the canvas: colored static that only begins to show a cliff and lighthouse around step 20 and is clean at step 30. Bottom row, the model's guess of the finished image: a dark blob with an orange glow at step 1, a gray blurred cliff at step 3, a recognizable lighthouse on a cliff by step 6, and a nearly finished painting from step 12 on](../assets/figures/primer3-generation.jpg)

The figure shows both sides of one run. The top row is the canvas itself, the noisy grid the
model is working on, and the bottom row is the model's guess, at that moment, of what the finished
image will be. After the first step the guess is just a dark mass with an orange glow where the
sunset will be. By the sixth of thirty steps a lighthouse stands on a cliff, and from about the
twelfth step on the guess barely changes except in its detail, even though the canvas still looks
like static until about step 20, so the picture is decided long before it becomes visible.

This is why generation takes many small steps. Jumping straight from static to the first guess
would give that blurry average of all possible pictures, the dark blob in the first column, while
a small step followed by a fresh guess lets the model make one decision at a time, each based on a
picture a little clearer than the last.

The starting static determines which picture comes out. Run the same prompt from two different
grids of noise and you get two different images; run it from the same grid with the same settings
and you get the same image again. The starting grid comes from a random number generator, and its
starting value is the **seed**, which is why image tools let you fix the seed to reproduce or tweak
a result.

![Four lighthouse paintings from the same prompt with seeds 7, 11, 23, and 42: each has a lighthouse on a rocky cliff at sunset with crashing waves, but the lighthouse sits on the left in one, the right in two others, and the center in another, with different rock shapes, skies, and wave patterns](../assets/figures/primer3-seeds.jpg)

## Inside the denoising model

The denoising model takes a noisy image and a noise level and returns a noise estimate of exactly
the same shape as the image. For the first several years most diffusion models used a
[U-Net](https://arxiv.org/abs/1505.04597), an architecture first designed for medical image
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
descriptions, and the version of Stable Diffusion used here combines two CLIP text encoders. Later
models add or substitute larger language encoders such as [T5](https://arxiv.org/abs/1910.10683),
which handle long and detailed prompts better. The text encoder runs once per image, since the prompt does not change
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

A separate, smaller model called an **autoencoder** is trained first. Its encoder half compresses an image
into a much smaller grid of numbers, called the **latent**, that keeps the image's content and
structure while discarding redundant pixel-level detail, and its decoder half turns a latent back
into a full image. In Stable Diffusion the latent is one eighth the width and height of the image,
with four values per position instead of three colors, so a 1024 by 1024 image becomes a 128 by 128
latent holding 48 times fewer numbers. The diffusion model then does all its work in this compact latent space: the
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

## Video: the same idea with time added

A video is a stack of images, and the best-known video generators, including OpenAI's
[Sora](https://openai.com/index/video-generation-models-as-world-simulators/), Google's
[Veo](https://deepmind.google/models/veo/), and open models such as Alibaba's
[Wan](https://github.com/Wan-Video/Wan2.1), are built on the same recipe, with a latent that gains a
dimension for time. The autoencoder compresses a clip across neighboring frames as well as within
each frame, since consecutive frames are nearly identical, and the model starts from static that
fills every frame of a short clip and denoises the whole clip at once. Sora's report describes
cutting this latent into patches that span a small region of the picture and a few frames, so that
a transformer's attention can let a patch in one frame look at patches in every other frame.

Denoising every frame together is what keeps a video consistent. A face that settles in the early
steps settles in every frame at the same moment, so it does not drift or flicker as the clip
plays, and motion is decided the way composition is for a single image, roughly in the first steps
and in detail by the last. Prompts, guidance, and the methods for using fewer steps all carry over
unchanged.

The cost is why generated clips are short. Every extra second adds frames to the latent, every
step has to process all of them, and attention compares patches across the whole clip, so its
work grows much faster than the clip's length. A few seconds of video means a latent many times
larger than one image's, which is why a clip often takes minutes where an image takes seconds, and why
the next section matters even more for video than for images.

## Why diffusion keeps a GPU busy

Every model in this series does two kinds of work on the GPU: it reads its weights from memory,
and it does arithmetic with them. Which one sets the pace depends on how many operations the model
does for each byte it reads, often called its arithmetic intensity. A language model writing one
token at a time multiplies each weight matrix by a single vector, the new token, so every weight is
read from memory to take part in one multiply and add. The arithmetic units finish almost at once
and wait for the next weights to arrive. That makes decode **memory-bound**, which is why the rest
of the series measures everything in bytes moved per token. When the same model reads a prompt,
the step [the first primer]({{ '/articles/primer/' | relative_url }}) calls prefill, each weight
matrix multiplies a matrix with one row per prompt token. Every weight read now feeds thousands of
operations, the arithmetic units become the bottleneck, and prefill is **compute-bound**.

Every step of a diffusion model looks like a prefill. Its weight matrices multiply a matrix with
one row per position of the latent, and there are many positions: for Stable Diffusion at 1024 by
1024 pixels, more than sixteen thousand at the full-resolution layers, while transformer-based
models cut the same latent into roughly four thousand patches. A 30-step image is like prefilling
a prompt thousands of tokens long, 30 times in a row. Even for a single image for a single user,
the arithmetic units are the busy part of the GPU and memory has bandwidth to spare.

![Two panels. Left, writing one token at a time: four rows, each showing the full stack of the model's weights feeding a single new amber token at the end of a growing row of earlier tokens. Right, one diffusion step: the same stack of weights read once, with arrows fanning out to a six-by-six grid of amber cells, every patch or position updated at once](../assets/figures/primer3-d3-gpu.png)

Being compute-bound from the first image changes what makes diffusion cheap or expensive:

- Batching helps much less. A language model server can add requests to a decode step almost for
  free, because the weights are read once anyway and the arithmetic units were idle, as
  [Part 3]({{ '/articles/part-3/' | relative_url }}) measured. A diffusion step has no idle
  arithmetic to fill, so four images at once take close to four times as long as one, and the cost
  per image barely falls.
- Guidance doubles the arithmetic. Running the model with and without the prompt usually happens as
  one batch of two, and for the same reason that batch takes nearly twice as long as a single pass.
  Some recent models are trained with guidance built in so that they need only one pass.
- Resolution costs more than it looks. Doubling the width and height quadruples the number of
  positions, so most layers do four times the work, and attention, which compares every position
  with every other, does about sixteen times as much. Models are trained at a native size and
  usually generate there, with a separate upscaling step for larger pictures.
- Steps are the biggest multiplier. The total cost is the number of steps times the cost of one
  step, so the samplers, straighter paths, and distilled models described above cut the cost
  directly: an image made in four steps does a small fraction of the work of one made in thirty.
- Smaller number formats help only if the arithmetic runs in them.
  [Part 6]({{ '/articles/part-6/' | relative_url }}) compressed a language model's weights so that
  each token moved fewer bytes, which helps a memory-bound step. A compute-bound step gains little
  from smaller weights alone, which save memory but are expanded back before the arithmetic. What
  speeds it up is doing the matrix multiplies themselves in a smaller format, such as 8-bit, on GPUs
  with hardware support for it.
- Memory use is fixed per image. A diffusion model has no cache that grows during generation the way
  a language model's KV cache does. Memory holds the weights, the text encoders, and the activations
  of one step, which grow with resolution, and the decoder needs a burst of extra memory at the end
  when it expands the latent to full size.

Video pushes all of this further. Its latent multiplies the positions of an image by the number of
latent frames, so each step does the arithmetic of a prefill tens of thousands of tokens long, and
attention, which grows with the square of the positions, takes a larger share of the work.

## A brief look at text

Text is harder to diffuse than images because it is made of discrete tokens: a pixel can be a
little brighter, but no word is ten percent noisier than "lighthouse". The approach that works,
called **masked diffusion**, replaces adding noise with hiding. Training blanks out a random
fraction of a real passage and asks the model to fill in the blanks, and the fully corrupted state,
the equivalent of pure static, is a passage that is entirely blank. To generate, the model starts
from a blank response of a chosen length, predicts a word for every blank at once, keeps the
predictions it is most confident about, and repeats until no blanks remain. Because it works on
every position together, each position may look at every other, unlike a language model that only
ever looks back at the words before it.

![Eight snapshots of a 48-position response being filled over 24 steps. Step 1: all blank except two end-of-response markers at the very end. Step 4: the opening words "The lighthouse stands tall against" and a final period. Step 8: "the sky, its" and, near the end, "across the sea." Later steps fill the middle, "hues of the setting. As the sun dips below the horizon", and by step 24 every position holds a word](../assets/figures/primer3-text-unmask.png)

In this run of [LLaDA](https://github.com/ML-GSAI/LLaDA), an open text diffusion model, asked to
describe a lighthouse at sunset, the model first decided where the response would end, then wrote
the opening words and the closing phrase, and filled the middle last, two positions per step. The
appeal is speed and flexibility: filling many words per run of the model needs fewer runs than
writing one word at a time, and editing or filling in the middle of a passage comes naturally. The
catch is that words filled in the same step are chosen without seeing each other. Asked to fill
twenty-four positions per step instead of two, the same request collapsed into "The lighthouse
stands, the the the the". Commercial models such as Inception Labs'
[Mercury](https://arxiv.org/abs/2506.17298) and Google DeepMind's experimental
[Gemini Diffusion](https://deepmind.google/models/gemini-diffusion/) show the approach working at
scale, and a future post in this series will look at text diffusion and what it means for serving
in detail.

## Key takeaways

1. **A diffusion model learns to undo a little damage, and generation repeats that many times.**
   Training corrupts real images by a random amount and asks the model to predict the corruption;
   generation starts from pure noise and removes it a step at a time.
2. **Images form coarse to fine.** Early steps decide the composition and late steps add the
   detail, and the starting noise, set by the seed, decides which of the many possible images
   appears.
3. **The prompt steers every step.** A text encoder turns the prompt into vectors, attention lets
   each part of the image draw on the relevant words, and guidance pushes the result further toward
   the prompt by running the model twice per step.
4. **Most image models work on a small compressed latent and need far fewer steps than they once
   did**, thanks to better samplers, straighter paths, and distilled fast models.
5. **Video is the same recipe with time added.** Denoising every frame together keeps a clip
   consistent, and the cost grows quickly with the clip's length.
6. **Every diffusion step is compute-bound, like a prefill.** Each weight read is applied to
   thousands of positions, so the arithmetic units are the bottleneck even for a single image; the
   cost is set by steps, resolution, and guidance, and batching helps far less than it does for a
   language model.
7. **Text diffusion replaces noise with blanks** and fills many words per step, faster but prone to
   clashes between words chosen together; a future post picks it up.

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
- Nie et al., 2025, [Large Language Diffusion Models](https://arxiv.org/abs/2502.09992) (LLaDA), with [code](https://github.com/ML-GSAI/LLaDA) and [weights](https://huggingface.co/GSAI-ML/LLaDA-8B-Instruct): the model that wrote the text example here.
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
latent. The text example comes from LLaDA-8B-Instruct with its reference sampler. Both ran on one
A10G. The scripts, the raw text traces, and the figure renderer are in
[`experiments/primer-3-diffusion/`](https://github.com/mapathak-commits/inference-wall/tree/main/experiments/primer-3-diffusion).*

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
