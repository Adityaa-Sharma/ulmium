# metal-vllm

An LLM inference engine for Apple silicon, with its own Metal kernels. It serves
many requests at once like vLLM and SGLang, and it does not use MLX, PyTorch or
llama.cpp.

Version 0.1 is an early build. It runs Llama and Qwen3 text models from 4-bit and
8-bit MLX checkpoints.

## How it works

- **Kernels fitted to the model.** The Metal source is compiled when a model
  loads, with the model's sizes and types fixed as constants.
- **Packed steps.** A step is a flat list of tokens from any mix of requests.
  Prompt and decode tokens run together without padding.
- **Paged KV cache.** KV memory is split into 32-token blocks. Requests that start
  with the same text share blocks, so a repeated system prompt is computed once.
- **No waiting between steps.** The GPU passes each sampled token straight to the
  next step, which is already queued.
- **No copying of weights.** The GPU reads the safetensors file from mapped memory.

`csrc/` holds the kernels and the Objective-C++ core. `python/metal_vllm/` holds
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
metal-vllm generate mlx-community/Qwen3-0.6B-4bit "Why is the sky blue?"
metal-vllm serve mlx-community/Qwen3-0.6B-4bit --port 8000
```

The server speaks the OpenAI API at `/v1/chat/completions` and `/v1/completions`,
with streaming. From Python:

```python
from metal_vllm import LLM

llm = LLM("mlx-community/Qwen3-0.6B-4bit")
print(llm.generate(["The capital of France is"], max_tokens=16))
```

## Test and measure

```sh
pytest                                              # Metal tests run only on a Mac
metal-vllm bench mlx-community/Qwen3-0.6B-4bit      # speed at batch 1, 8 and 16
```

The Metal tests compare logits with a plain NumPy version of the model.

## Not done yet

- Matrix kernels for the GPU's neural accelerators (M5 and later)
- A matrix attention kernel for long prompts
- Embedding and reranking models
- Mixture-of-experts models, Gemma, and GGUF files
- Structured output and tool call parsing
