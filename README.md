# Ulmium

Unified-memory Language Model Inference Using Metal.

Ulmium is an LLM inference engine for Apple silicon, with its own Metal kernels. It serves
many requests at once like vLLM and SGLang, and it does not use MLX, PyTorch or
llama.cpp.

Version 0.1 is an early build. It runs Llama, Qwen3, Qwen3.5 (also 3.6 and 3.8) and Gemma 4
text models, mixtures of experts among them, and Qwen3 embedding models, from 4-bit and
8-bit MLX checkpoints.

## How it works

- **Kernels fitted to the model.** The Metal source is compiled when a model
  loads, with the model's sizes and types fixed as constants.
- **Packed steps.** A step is a flat list of tokens from any mix of requests.
  Prompt and decode tokens run together without padding.
- **Paged KV cache.** KV memory is split into 32-token blocks. Requests that start
  with the same text share blocks, so a repeated system prompt is computed once. Linear
  attention, as in Qwen3.5, has a state per request instead. Copies of it are kept at the
  end of prompts and after common starts, if there is memory for them.
- **8-bit prompt math.** On chips with neural accelerators, prompts to 4-bit models are
  read with activations rounded to 8 bits. The weights stay exact. In our tests this made
  perplexity 0.1 to 0.2% worse. `--no-int8` turns it off.
- **No waiting between steps.** The GPU passes each sampled token straight to the
  next step, which is already queued.
- **Mapped weights.** The GPU reads a safetensors file from mapped memory if its data
  starts at a multiple of 4 bytes. MLX does not align its files, so many have to be copied
  into memory instead.

`csrc/` holds the kernels and the Objective-C++ core. `python/ulmium/` holds
the scheduler, the block pool, the tokenizer and the server.

## Install

You need a Mac with Apple silicon, Python 3.11 or later, and the Xcode Command
Line Tools (`xcode-select --install`). Full Xcode is not needed.

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

Run the install again after changing anything in `csrc/`.

## Use

```sh
ulmium generate mlx-community/Qwen3-0.6B-4bit "Why is the sky blue?"
ulmium serve mlx-community/Qwen3-0.6B-4bit --port 8000
```

The server speaks the OpenAI API at `/v1/chat/completions` and `/v1/completions`,
with streaming. From Python:

```python
from ulmium import LLM

llm = LLM("mlx-community/Qwen3-0.6B-4bit")
print(llm.generate(["The capital of France is"], max_tokens=16))
```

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

## Test and measure

```sh
pytest                                              # Metal tests run only on a Mac
ulmium bench mlx-community/Qwen3-0.6B-4bit      # speed at batch 1, 8 and 16
```

The Metal tests compare logits with a plain NumPy version of the model.

[docs/benchmarks.md](docs/benchmarks.md) compares Ulmium with vLLM, mlx-lm, llama.cpp
and text-embeddings-inference.

## Not done yet

- Reranking models, and embedding models that average their tokens
- The smallest Gemma 4 models (E2B and E4B), and images and sound
- GGUF files
- Structured output and tool call parsing
