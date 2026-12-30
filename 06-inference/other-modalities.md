---
id: inference.other-modalities
title: "Other Modalities: Vision, Speech, Images and Video"
layer: 06-inference
pathways: [builder, practitioner]
level: intermediate
prereqs: [inference.fundamentals]
status: evolving
last_reviewed: 2026-12-15
review_every_days: 90
---

# Other Modalities: Vision, Speech, Images and Video

## TL;DR

Most non-text models reuse the LLM recipe by turning everything into tokens: image patches, audio spectrograms, codec codes. So the usual inference tricks apply, and the cost question becomes *how many tokens does this input or output become?* Image and video **generation** is the exception: it cleans up noise over a fixed number of steps, is compute-bound like prefill, and costs roughly steps × cost per step.

## Intuition

A language model only knows how to read and write a sequence of tokens. The cheapest way to make it see or hear is to turn pictures and sound into tokens too, so attention, the KV cache and batching all work unchanged. Generating pictures is different: instead of writing one token at a time, the model starts from static and sharpens the whole picture a little at each step, like a photo slowly developing.

## How it works

### Vision language models (book section 6.1)

An image is cut into small square **patches** (the original Vision Transformer used 16 × 16 pixels, [Dosovitskiy et al., 2020](https://arxiv.org/abs/2010.11929)). A **vision encoder** turns each patch into a vector, and a small **projector** maps those into the language model's token space ([LLaVA, Liu et al., 2023](https://arxiv.org/abs/2304.08485)). Patches, not pixels, because a photo has around a million pixels; patches cut that to hundreds of tokens, and the encoder turns each into something meaningful ("edge of a cat's ear") rather than raw colours.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  IMG["Image<br/>e.g. 336 × 336 px"]:::neutral --> P["Cut into patches<br/>14 × 14 px each"]:::neutral --> VE["Vision encoder<br/>one vector per patch"]:::compute --> PR["Projector<br/>into the LLM's<br/>token space"]:::compute --> IT["~576 image tokens"]:::memory
  TXT["Text prompt"]:::neutral --> TT["Text tokens"]:::memory
  IT --> LLM["Language model<br/>one sequence, as if<br/>image tokens were words"]:::compute
  TT --> LLM
  LLM --> OUT["Text answer"]:::neutral
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#59636e,stroke-dasharray:4 3
```

*A vision language model turns an image into tokens, then the language model reads them alongside the text. Images make prefill heavier and take KV-cache space.*

The inference catch: one image becomes hundreds to thousands of tokens (a 336 × 336 image with 14-pixel patches is 576), so images make **prefill** heavier and take **KV-cache** space. Some models merge neighbouring patch tokens to cut the count.

**Video** is many images in a row, so systems sample only a few frames per second and shrink each frame. Even then a minute of video can be tens of thousands of tokens. **Omni models** take text, images and audio in one shared sequence, and some also speak (for example [Qwen2.5-Omni](https://arxiv.org/abs/2503.20215)).

### Embedding models (6.2)

An embedding model reads text and returns **one vector** that captures its meaning, so similar meanings land close together even with different words ([Sentence-BERT, Reimers & Gurevych, 2019](https://arxiv.org/abs/1908.10084)). "I forgot my login" ends up near "how to reset your password".

In practice this powers search and **RAG**: embed every document once and store the vectors; at query time embed the question, find the nearest documents and paste them into the chat model's prompt. Older keyword search (TF-IDF, BM25) matches words, not meaning, so many systems combine both. See [RAG basics](../07-applications/rag.md).

For inference it is the easy case: **no decode**, just one prefill-like pass per input. It is compute-bound, so batch many inputs together; the models are small, so several fit on one GPU (MIG slices help).

### Speech recognition (6.3)

[Whisper (Radford et al., 2022)](https://arxiv.org/abs/2212.04356) is an encoder-decoder transformer: audio is split into 30-second chunks and turned into a log-Mel spectrogram, the encoder reads it, and the decoder writes the text ([OpenAI](https://openai.com/index/whisper/)). It is the original transformer design; chat models are decoder-only. Some newer speech models instead attach an audio encoder to a decoder-only LLM, the way vision models do.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  A["Audio"]:::neutral --> C["30-second chunks"]:::neutral --> S["Log-Mel spectrogram<br/>a picture of which<br/>pitches are loud when"]:::memory
  S --> E["Encoder<br/>reads the whole chunk at once<br/><i>like prefill</i>"]:::compute
  E -- "cross-attention" --> D["Decoder<br/>writes text token by token<br/><i>like decode</i>"]:::compute
  D --> T["Transcript"]:::neutral
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#59636e,stroke-dasharray:4 3
```

*Whisper is an encoder-decoder transformer: the encoder reads a 30-second spectrogram in one pass, and the decoder writes the text while attending back to it.*

The book splits serving into three problems:

- **Live speech** (a voice assistant): transcribe each short chunk as fast as possible. Fast kernels, quantization, a smaller decoder.
- **Long files** (an hour-long meeting): cut the audio into chunks, ideally at pauses, transcribe them in parallel as one batch, then stitch the text back together. An hour is 120 chunks of 30 seconds.
- **Diarization** (who said what): a separate model labels the speakers and the labels are lined up with the text (for example [pyannote.audio](https://github.com/pyannote/pyannote-audio)).

### Text to speech (6.4)

Two families:

- **Classic:** text → **mel spectrogram** → **vocoder** → waveform. [Tacotron 2](https://arxiv.org/abs/1712.05884) draws the spectrogram; a vocoder such as [HiFi-GAN](https://arxiv.org/abs/2010.05646) turns it into sound.
- **LLM-style:** a **neural audio codec** (for example [EnCodec](https://arxiv.org/abs/2210.13438)) learns to squeeze recordings into a short stream of discrete codes and rebuild sound from them. The speech model then predicts those codes token by token, like an LLM: text → codes → waveform ([VALL-E, Wang et al., 2023](https://arxiv.org/abs/2301.02111)).

Tone and stress are mostly learned from data: question marks lift the pitch at the end, commas add pauses, and reading the whole sentence lets the model pick which word to stress. The **voice** comes from a short reference clip squeezed into a speaker fingerprint (VALL-E needs only about three seconds), and newer models also take instructions like "say this excitedly".

For inference the key is **streaming**: play the first clip as soon as it's ready and keep generation ahead of playback.

```mermaid
%%{init: {'sequence': {'wrap': true, 'width': 170, 'actorMargin': 40, 'messageFontSize': 15, 'noteFontSize': 14, 'actorFontSize': 15}}}%%
sequenceDiagram
  participant M as TTS model
  participant C as Codec decoder
  participant S as Speaker
  M->>C: first few audio tokens
  C->>S: clip 1 (~0.2 s), starts playing
  Note over S: time to first audio
  M->>C: next tokens, written while clip 1 plays
  C->>S: clip 2 arrives before clip 1 ends
  M->>C: next tokens
  C->>S: clip 3
  Note over M,S: smooth if each clip is made faster than it plays (real-time factor < 1)
```

*Streaming text to speech: audio plays as soon as the first clip is ready, and generation stays ahead of playback.*

**Speech-to-speech.** Most voice apps today chain separate models: voice-activity detection, ASR, an LLM and TTS. Speech-to-speech models fold that into one model. At publication the book judged open speech-to-speech models not yet commercially viable and closed ones costlier and weaker than a good cascade; this is moving fast.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph CAS["Cascade (most voice apps today)"]
    direction TB
    u1["User speaks"]:::neutral --> v1["VAD<br/>detects speech"]:::idle --> a1["ASR<br/>speech → text"]:::compute --> l1["LLM<br/>thinks"]:::compute --> t1["TTS<br/>text → speech"]:::compute --> r1["Reply plays"]:::neutral
  end
  subgraph S2S["Speech-to-speech (emerging)"]
    direction TB
    u2["User speaks"]:::neutral --> m2["One model<br/>audio in, audio out"]:::compute --> r2["Reply plays"]:::neutral
  end
  CAS ~~~ S2S
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#59636e,stroke-dasharray:4 3
  style CAS fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
  style S2S fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Voice agents: a cascade of separate models is the norm; speech-to-speech models fold it into one.*

### Image generation (6.5)

**Diffusion** in one line: training adds noise to real images, step by step, and the model learns to predict the noise that was added; generation starts from pure noise and removes a little at each step, guided by the prompt ([DDPM, Ho et al., 2020](https://arxiv.org/abs/2006.11239)). The model is trained on billions of image-caption pairs, which is how it links words to looks. It doesn't store the training images; it learns patterns in its weights.

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart TB
  PR["Prompt"]:::neutral --> TE["Text encoder<br/>prompt → numbers"]:::compute
  N["Pure noise<br/>in latent space"]:::idle --> DN["Denoiser<br/>remove a little noise"]:::compute
  TE --> DN
  DN -- "repeat for N steps<br/>(~20–50, or 1–4 distilled)" --> DN
  DN --> VAE["VAE decoder<br/>latent → full image"]:::memory --> IMG["Image"]:::neutral
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#59636e,stroke-dasharray:4 3
```

*Latent diffusion: start from noise in a small latent space, let the denoiser clean it a little each step, guided by the prompt, then decode to pixels. Cost ≈ steps × cost per step.*

Three pieces work together:

- **Text encoder:** turns the prompt into numbers the denoiser reads at every step (the same idea as embeddings).
- **Latent space:** a VAE squeezes the image into a much smaller latent and the cleaning happens there ([Latent Diffusion, Rombach et al., 2021](https://arxiv.org/abs/2112.10752)). With an 8× downsampling and 4 latent channels, a 512 × 512 RGB image becomes 48 times fewer numbers.
- **Fixed step count:** you (or the app) choose the number of steps up front, typically 20 to 50; there is no "I'm done" token. Writing "use 50 steps" in the prompt does nothing, because the prompt only becomes the meaning vector. Closed apps set it for you; open models (Stable Diffusion, Flux) expose it as a setting.

**Diffusion versus GANs:** a GAN draws the image in one pass and is trained as a contest between a generator and a judge ([Goodfellow et al., 2014](https://arxiv.org/abs/1406.2661)). Diffusion takes many small cleaning steps: slower to run, but easier to train and more varied. The two meet again in fast diffusion: [Adversarial Diffusion Distillation](https://arxiv.org/abs/2311.17042) (SDXL Turbo) uses a GAN-style judge to get good images in 1 to 4 steps.

**Inference.** There's no decode and no KV cache. Each step processes the whole latent at once, so the weights fetched are reused across every position: the work is **compute-bound**, like prefill. Image models are also far smaller than frontier LLMs (the book says ten to twenty times). Cost is roughly steps × cost per step, so the book's main levers are:

- **Fewer steps:** distilled few-step models.
- **Kernels:** a good attention kernel (FlashAttention 3 on Hopper, 4 on Blackwell), fused small ops like RMSNorm, FP8 matrix multiplies, and `torch.compile`, or ready-made engines (SGLang Diffusion, TensorRT).
- **The guidance trick:** with [classifier-free guidance](https://arxiv.org/abs/2207.12598) each step runs twice, with and without the prompt, and blends them. The outline is fixed in the early steps, so turning guidance off for the last steps saves passes: skipping it for the last 20 of 50 steps means 80 passes instead of 100, usually with little quality loss.

Quality is hard to score automatically; image evals still lean on human preference.

Not every image model is diffusion. Some generate image tokens like an LLM, and closed models often don't say. Google's Gemini 2.5 Flash Image ("nano-banana") is part of the Gemini model family ([Google, Aug 2025](https://developers.googleblog.com/en/introducing-gemini-2-5-flash-image/)) and is priced per output token (1,290 tokens per image), but Google hasn't published how it draws pixels.

### Video generation (6.6)

The same denoising, but the latent covers width, height **and time**, and all frames are cleaned together so objects stay consistent instead of flickering. Roughly the same number of steps as images (about 50), with far more data per step, so a short clip takes minutes. From the book:

- **Batch size one on a whole node:** batching doesn't help a compute-bound job, so eight GPUs work on one video, and the only way to cut cost is to make the model itself faster.
- **Attention is 70–80% of the time**, so it is what gets optimised: kernel choice, **caching** (reusing outputs of some steps or layers, 30–40% faster when it doesn't hurt quality) and **attention quantization** (MXFP8, keeping early steps and the first and last layers at higher precision, for example [SageAttention](https://arxiv.org/abs/2410.02367)).
- **Context parallelism** rather than tensor parallelism: each GPU holds the whole model and a slice of the latent, and attention pieces circulate round a ring ([Ring Attention, Liu et al., 2023](https://arxiv.org/abs/2310.01889)).

```mermaid
%%{init: {'flowchart': {'curve': 'basis'}}}%%
flowchart LR
  subgraph NODE["One 8-GPU node, batch size 1"]
    direction LR
    g1["GPU 1<br/>full weights<br/>latent slice 1"]:::compute --> g2["GPU 2<br/>full weights<br/>latent slice 2"]:::compute --> g3["…"]:::idle --> g8["GPU 8<br/>full weights<br/>latent slice 8"]:::compute
    g8 -- "ring: pass attention<br/>pieces round" --> g1
  end
  classDef compute fill:#dbe7ff,stroke:#2f6feb,stroke-width:1px,rx:12,ry:12,color:#0b1f44
  classDef memory fill:#fff1c2,stroke:#bf8700,stroke-width:1px,rx:12,ry:12,color:#3d2b00
  classDef cache fill:#d8f5df,stroke:#1a7f37,stroke-width:1px,rx:12,ry:12,color:#0b2e16
  classDef net fill:#ece2ff,stroke:#8250df,stroke-width:1px,rx:12,ry:12,color:#2a124f
  classDef neutral fill:#eef1f4,stroke:#8c959f,stroke-width:1px,rx:12,ry:12,color:#1f2328
  classDef idle fill:#f6f8fa,stroke:#c1c8cf,stroke-width:1px,rx:12,ry:12,color:#59636e,stroke-dasharray:4 3
  style NODE fill:#f6f8fa,stroke:#d1d9e0,color:#59636e,rx:16,ry:16
```

*Context parallelism for video: every GPU holds the whole (smallish) model and a slice of the video latent; attention pieces pass round a ring so all eight GPUs work on one video.*

## Code

[`s2a.modalities`](../src/s2a/modalities.py): token counts for images and video, audio chunking and real-time factor, latent compression and diffusion time.

```python
from s2a.modalities import image_tokens, video_tokens, audio_chunks, latent_compression, diffusion_seconds

image_tokens(336, 336, patch=14)        # 576 tokens for one image
video_tokens(60, 2, 256)                # 30,720 tokens for a minute at 2 fps
audio_chunks(3600)                      # 120 Whisper chunks for an hour
latent_compression(512, 512)            # 48x fewer numbers in latent space
diffusion_seconds(30, 0.1), diffusion_seconds(4, 0.1)   # 3.0 s vs 0.4 s
```

## Numbers that matter

| What | Number | Where from |
|---|---|---|
| Tokens for a 336 × 336 image, 14-px patches | 576 | `image_tokens` |
| Tokens for one minute of video at 2 fps, 256 per frame | 30,720 | `video_tokens` |
| Whisper chunk length | 30 s | [OpenAI](https://openai.com/index/whisper/) |
| Latent vs pixels, 512 × 512, f = 8 | 48× fewer numbers | `latent_compression` |
| Steps: standard vs distilled | ~20–50 vs 1–4 | [ADD paper](https://arxiv.org/abs/2311.17042) |
| Share of video-model time in attention | 70–80% | Kiely (2026), 6.6 |

## Current consensus (as of 2026-12)

- Multimodal understanding (vision, audio input) is done by turning inputs into tokens for a decoder-only LLM; serving engines treat them as extra prefill.
- Voice agents mostly use a cascade of ASR, LLM and TTS; speech-to-speech models are improving fast.
- Image and video generation is mostly latent diffusion (or flow-based variants) served with few-step distillation, tuned kernels and, for video, multi-GPU context parallelism.

## What changed

- 2026-12: First version, written from study sessions on *Inference Engineering* (Kiely, 2026), chapter 6, with gaps filled in: how patches, spectrograms and codecs become tokens, embeddings and RAG, classic vs codec TTS, diffusion from first principles, diffusion vs GANs.

## Open questions

- Will native token-based image generation (like LLMs) replace diffusion, or will they keep coexisting?
- When will open speech-to-speech models beat a well-tuned cascade on latency and quality?

## Resources

- Philip Kiely, *Inference Engineering* (Baseten Books, 2026), chapter 6 (B, P)
- Dosovitskiy et al., [*An Image is Worth 16x16 Words*](https://arxiv.org/abs/2010.11929) (2020) (F)
- Radford et al., [*Robust Speech Recognition via Large-Scale Weak Supervision*](https://arxiv.org/abs/2212.04356) (Whisper, 2022) (B)
- Wang et al., [*Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers*](https://arxiv.org/abs/2301.02111) (VALL-E, 2023) (P)
- Ho, Jain & Abbeel, [*Denoising Diffusion Probabilistic Models*](https://arxiv.org/abs/2006.11239) (2020) (F)
- Rombach et al., [*High-Resolution Image Synthesis with Latent Diffusion Models*](https://arxiv.org/abs/2112.10752) (2021) (B)
- Sauer et al., [*Adversarial Diffusion Distillation*](https://arxiv.org/abs/2311.17042) (2023) (P)

## Check yourself

Try each one before opening the answer.

**1. Why does adding one image to a chat make the first token noticeably slower?**

<details>
<summary>Answer</summary>

The image becomes hundreds or thousands of tokens (576 for a 336 × 336 image with 14-pixel patches), plus a vision-encoder pass. All of those tokens go through prefill before the first output token, and they also take KV-cache space for the rest of the conversation.

</details>

**2. Why is an image diffusion model compute-bound while LLM decode is memory-bound?**

<details>
<summary>Answer</summary>

Both fetch the weights every step. In decode, each fetch produces one token per sequence, so fetching dominates. In diffusion, each fetch is applied to every position of the whole latent image at once, so there is far more arithmetic per byte fetched, and the maths, not the memory, is the bottleneck. That's why fewer steps and faster kernels are the main levers.

</details>

**3. You need to transcribe an hour-long meeting quickly. How would you serve it, and what else would you need for a usable transcript?**

<details>
<summary>Answer</summary>

Split the audio into chunks (ideally at pauses), run them through the ASR model in parallel as one batch, then stitch the text back together; an hour is about 120 chunks of 30 seconds and can finish in seconds on a GPU. For a usable meeting transcript you also need diarization, a separate model that labels who spoke when, aligned with the text.

</details>

**4. Writing "use 50 steps" in an image prompt doesn't change anything. Why?**

<details>
<summary>Answer</summary>

The prompt only goes through the text encoder and becomes a meaning vector that steers each step. The number of steps is a separate setting chosen before generation starts (by the app, or by you in open-model tools), and nothing in the prompt reaches it.

</details>
