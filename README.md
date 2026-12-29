# Ulmium

**A fast inference engine for Apple silicon, with its own Metal kernels.**

Ulmium runs language models on your Mac and serves many requests at once, as vLLM and SGLang
do on servers. It has an OpenAI-compatible server and a Python API. Everything from the
matrix kernels to the scheduler is written for Apple GPUs, without MLX, PyTorch or llama.cpp.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Ulmium/ulmium/main/docs/charts/total-4b-dark.svg">
  <img alt="Seconds to finish 1, 8 and 16 requests with Qwen3-4B. Ulmium: 2.39, 5.33, 8.65. mlx-lm: 2.56, 7.13, 12.38. llama.cpp: 3.05, 9.16, 17.69." src="https://raw.githubusercontent.com/Ulmium/ulmium/main/docs/charts/total-4b-light.svg">
</picture>

## Why Ulmium

- **It finishes first.** On our test Mac, Ulmium had the lowest total time in all 12 text
  generation tests against mlx-lm and llama.cpp, and in all 18 server tests against vLLM with its
  Metal plugin.
- **It reads prompts fast.** Prompts to Qwen3-4B are read 1.6 to 2 times as fast as with vLLM,
  so the first token arrives sooner.
- **It gets better with load.** Prompts and answers from different requests share each step
  without padding, and requests that start with the same text share that work.
- **It fits what you have.** It works with the OpenAI client and loads 4-bit and 8-bit MLX
  checkpoints straight from Hugging Face.

### Against vLLM, as a server

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Ulmium/ulmium/main/docs/charts/first-token-4b-dark.svg">
  <img alt="Average seconds to the first token with 1, 8 and 16 requests to Qwen3-4B. Ulmium: 0.28, 1.39, 2.61. vLLM: 0.48, 3.20, 6.00." src="https://raw.githubusercontent.com/Ulmium/ulmium/main/docs/charts/first-token-4b-light.svg">
</picture>

### Generating text

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Ulmium/ulmium/main/docs/charts/generation-4b-dark.svg">
  <img alt="Tokens per second with 1, 8 and 16 requests to Qwen3-4B. Ulmium: 63.2, 455, 803. mlx-lm: 62.7, 385, 635. llama.cpp: 55.9, 321, 392." src="https://raw.githubusercontent.com/Ulmium/ulmium/main/docs/charts/generation-4b-light.svg">
</picture>

### Larger models

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Ulmium/ulmium/main/docs/charts/larger-models-dark.svg">
  <img alt="Seconds to finish 16 requests of 1,024 prompt tokens. Qwen3-30B-A3B: Ulmium 12.0, mlx-lm 19.9, llama.cpp 22.7. Qwen3.6-35B-A3B: 13.2, 17.7, 24.1. Gemma 4 26B-A4B: 14.0, 20.6, 25.4. Qwen3.8-27B: 47.3, 69.2, 99.4." src="https://raw.githubusercontent.com/Ulmium/ulmium/main/docs/charts/larger-models-light.svg">
</picture>

### Images and videos

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Ulmium/ulmium/main/docs/charts/images-and-videos-dark.svg">
  <img alt="Seconds to make an image of 1024 x 1024 or 4 seconds of video with sound. FLUX.2 klein 4B: Ulmium 6.6, MLX 10.7. Z-Image-Turbo: 22.5, 29.4. LTX-2.3: 51.1, 83.4." src="https://raw.githubusercontent.com/Ulmium/ulmium/main/docs/charts/images-and-videos-light.svg">
</picture>

### How we measured

All numbers come from one Mac with an Apple M6 (12 GPU cores) and 32 GB of memory, with 4-bit
weights. mlx-lm is shown in the faster of its two modes, with or without 8-bit prompts. The vLLM
runs were made separately on a warm chip, so don't compare them with the other charts. Other
Macs can give a different order.

For images and videos, MLX means mflux and ltx-2-mlx, with 8-bit weights and in the fastest mode
we found. That needs a newer MLX than mflux installs.

With the larger models, mlx-lm and llama.cpp ran once per row and Ulmium two or three times, so
small gaps mean little there. With Qwen3.8-27B in this chart, mlx-lm ran out of memory at its
default settings and used smaller prompt steps. The 4-bit formats of llama.cpp differ from the
other two engines'.

Ulmium is not ahead everywhere:

- With images of 512 x 512, Z-Image-Turbo is only 8% faster than with MLX.
- With a single request to Qwen3-4B, generation is a tie with mlx-lm and vLLM, and with a single
  request to Qwen3.8-27B it is a tie with mlx-lm. All of them mostly wait for memory.
- Qwen3.6-35B-A3B and Qwen3.8-27B take 21 to 24 GB of memory in Ulmium, which is close to the limit
  of a Mac with 32 GB.
- With a draft model, Ulmium is about 10% faster than mlx-lm at its best setting over all our
  prompts, but slower for maths and, with Qwen3-32B, for changing given code.
- With a trained guesser for Qwen3.8-27B, Ulmium is only about 3% faster than mlx-dspark over all
  our prompts. Maths and changing given code are level, and lists and summaries 1 to 3% slower.
- With several requests to gpt-oss-20b, mlx-lm reads prompts 17 to 20% faster. Ulmium still finishes
  first, as it generates about twice as fast.
- With a single request to Gemma 3 12B, mlx-lm needs less memory: 8.1 GB against 9.2.

[docs/benchmarks.md](https://github.com/Ulmium/ulmium/blob/main/docs/benchmarks.md) has every
table, version, setting and command, and a comparison of embedding speed with llama.cpp and
text-embeddings-inference.

## Install

You need a Mac with Apple silicon, macOS 14 or later, and Python 3.11 or later.

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install ulmium
```

The package has the engine ready to run, so you need no compiler. To install the newest code from
GitHub instead, get the Xcode Command Line Tools (`xcode-select --install`) and run
`pip install git+https://github.com/Ulmium/ulmium`.

The fastest kernels use the neural accelerators in the GPU, which came with the M5, and need
macOS 26.4 or later. Other Macs use a second set of kernels. We have tested those only on an M6
with the accelerators switched off, so reports from older Macs are welcome.
Images and videos need the accelerators.

## Use

```sh
ulmium generate mlx-community/Qwen3-0.6B-4bit "Why is the sky blue?"
ulmium serve mlx-community/Qwen3-0.6B-4bit --port 8000
```

The server speaks the OpenAI API at `/v1/chat/completions`, `/v1/completions` and
`/v1/embeddings`, with streaming:

```sh
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "messages": [{"role": "user", "content": "Why is the sky blue?"}]
}'
```

From Python:

```python
from ulmium import LLM

llm = LLM("mlx-community/Qwen3-0.6B-4bit")
print(llm.generate(["The capital of France is"], max_tokens=16))
```

### Faster single answers

A large model can answer one person faster with the help of a small one:

```sh
ulmium serve mlx-community/Qwen3-14B-4bit --draft mlx-community/Qwen3-0.6B-4bit
```

The small model guesses the next tokens, and the large one checks several of them in the time it
takes to make one. Words that repeat an earlier part of the text are guessed from there. On our
Mac, this made Qwen3-14B and Qwen3-32B 2.2 times as fast, from 1.5 times for stories to 3.7 times
for changing given code. The large model still decides every token, and checking a few at
once rounds exactly like making them one by one, so the answers stay the same.

Qwen3.8-27B can use a guesser that was trained for it, which reads along inside the large model:

```sh
ulmium serve mlx-community/Qwen3.8-27B-4bit --draft incoai/Qwen3.8-27B-DFlash2
```

This made it 2.9 times as fast on our Mac, from twice for stories and lists to 5.7 times for
changing given code, and needs about 0.7 GB more memory. It guesses 7 tokens at a time, and all 13
answers in our test were still the same as without it.

`--guesses 7` lets a small model go on past 4 guesses where it is sure of itself. Changing given
code was then about 1.4 times as fast again with Qwen3-14B, maths 1.2 times and other texts up to
1.1 times, but explanations and lists were slightly slower. Models such as Qwen3-14B round
differently in these longer steps, so answers can differ. Most of ours were worded differently.

A small model needs the same tokens as the large one, as those of the Qwen3 family have. Guessing
pauses while several requests run. For Qwen3.6, Ulmium has no guesser yet.

### Embeddings

Embedding models that use the last token of a text, such as Qwen3-Embedding, work
through `/v1/embeddings` or from Python:

```python
llm = LLM("mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ")
vectors = llm.embed(["What is the capital of China?", "Beijing is the capital of China."])
```

Vectors have unit length. `dimensions` shortens them, which only keeps its quality in
models trained for it, as Qwen3-Embedding is. Ulmium adds no instructions to your
texts. For search, the Qwen3-Embedding authors recommend writing queries as
`Instruct: <task>\nQuery:<query>` and leaving documents as they are.

### Hidden states

Models such as LTX-2 use a language model to read their prompts, and want what each of its
layers made of them. `llm.hidden_states(text)` returns that as an array
`[layers + 1][tokens][dim]`, from the embeddings to the output of the last layer, before the
final norm.

### Images

```sh
ulmium image mflux-community/flux2-klein-4b-mflux-q8 "a red fox in fresh snow" -o fox.png
```

```python
from ulmium.images import ImageModel, write_png

model = ImageModel("Tongyi-MAI/Z-Image-Turbo")
write_png("fox.png", model.generate("a red fox in fresh snow", height=1024, width=1024, seed=1))
```

Z-Image-Turbo is published with 32-bit weights, a download of 33 GB. Ulmium rounds them to 8
bits while it loads them, so it needs about 13 GB of memory.

### Videos with sound

```sh
ulmium video dgrauet/ltx-2.3-mlx-q8 "waves break on a beach at sunset" --size 768x512 --frames 97
```

This writes an MP4 file with the video encoder of macOS. The prompt is read by Gemma 3 12B
(`mlx-community/gemma-3-12b-it-4bit`), which is downloaded too. The parts of the model take
turns in memory, as they don't fit in 32 GB together.

## Models

Ulmium loads 4-bit and 8-bit MLX checkpoints of these families of language models.

| Family | Run on our Mac |
|---|---|
| Qwen3 | 0.6B, 4B, 14B, 32B |
| Qwen3 mixture of experts | 30B-A3B |
| Qwen3.5, 3.6 and 3.8 | Qwen3.8-27B, Qwen3.6-35B-A3B |
| Qwen4 mixture of experts | Qwen4-35B-A3B |
| Gemma 3 | 12B |
| Gemma 4 | 26B-A4B |
| gpt-oss, with experts in MXFP4 | gpt-oss-20b |
| Qwen2 and 2.5 | Qwen2.5-0.5B, Qwen2.5-Coder-7B |
| Mistral | Mistral-7B-Instruct-v0.3 |
| Mistral Small 3 | tested with small random models only |
| Llama | Llama-3.2-1B |
| Qwen3-Embedding | 0.6B |

And these models for images and videos:

| Model | Checkpoint | Makes |
|---|---|---|
| FLUX.2 klein 4B | `mflux-community/flux2-klein-4b-mflux-q8` | images |
| Z-Image-Turbo | `Tongyi-MAI/Z-Image-Turbo` | images |
| LTX-2.3, distilled | `dgrauet/ltx-2.3-mlx-q8` | videos with sound |

Read the licenses of the models before you use them: that of LTX-2.3 has conditions for companies.

## How it works

- **Kernels fitted to the model.** The Metal source is compiled when a model
  loads, with the model's sizes and types fixed as constants.
- **Packed steps.** A step is a flat list of tokens from any mix of requests.
  Prompt and decode tokens run together without padding.
- **Paged KV cache.** KV memory is split into 32-token blocks. Requests that start
  with the same text share blocks, so a repeated system prompt is computed once. The cache
  starts small and grows when requests need it. `--kv-gb` gives it a fixed size instead.
  Linear attention, as in Qwen3.5, has a state per request. Copies of it are kept at the
  end of prompts and after common starts, if there is memory for them.
- **8-bit prompt math.** On chips with neural accelerators, prompts to 4-bit models are
  read with activations rounded to 8 bits. The weights stay exact. In our tests this made
  perplexity 0.1 to 0.2% worse. `--no-int8` turns it off.
- **No waiting between steps.** The GPU passes each sampled token straight to the
  next step, which is already queued.
- **Mapped weights.** The GPU reads a safetensors file from mapped memory if its data
  starts at a multiple of 4 bytes. MLX does not align its files, so many have to be copied
  into memory instead.
- **Lookup tables on the SSD.** Qwen4 looks up the last few tokens in large tables, 11.5 GB in
  the 4-bit Qwen4-35B-A3B. They stay in the file, and every step reads only the rows it needs.

## Not done yet

Ulmium is at version 0.1 and changes quickly. These are missing:

- GGUF files. For those, use llama.cpp.
- Prompts with images or sound
- Changing images, starting videos from an image, and LoRAs
- Images and videos through the server
- Structured output and tool call parsing
- Reranking models, and embedding models that average their tokens
- The smallest Gemma 4 models (E2B and E4B)

## Develop

This needs the Xcode Command Line Tools, but not full Xcode.

```sh
git clone https://github.com/Ulmium/ulmium && cd ulmium
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                          # Metal tests run only on a Mac
ulmium bench mlx-community/Qwen3-0.6B-4bit      # speed at batch 1, 8 and 16
```

`csrc/` holds the kernels and the Objective-C++ core. `python/ulmium/` holds the scheduler, the
block pool, the tokenizer and the server. Run the install again after changing anything in
`csrc/`. The Metal tests compare logits with a plain NumPy version of the model.
`python docs/charts.py` draws the charts again.

The name stands for Unified-memory Language Model Inference Using Metal.

## License

[Apache 2.0](https://github.com/Ulmium/ulmium/blob/main/LICENSE)
