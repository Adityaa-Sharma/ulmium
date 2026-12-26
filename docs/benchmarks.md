# Benchmarks

Measured on 25 and 26 December 2026 on one machine: a Mac with an Apple M6 (12 GPU cores), 32 GB
of memory and macOS 27.3. It was on AC power with low power mode off.

| Engine | Version |
|---|---|
| Ulmium | commit `fd51421` |
| mlx-lm | 0.32.2, with MLX 0.33.0 |
| vLLM | 0.35.0, with vllm-metal 0.35.0 and MLX 0.32.5 |
| llama.cpp | b13712, the official macOS arm64 release |
| text-embeddings-inference (TEI) | 1.10.0, the Homebrew build |

Except for vLLM, every number is the median of three rounds, and the chip rested before each
engine's turn. Ulmium's text numbers were measured last. The mlx-lm, llama.cpp and TEI numbers
and Ulmium's embedding numbers (commit `6a68c52`) come from earlier sessions with the same
settings and rests. **Bold** marks the best in a row.

## Text generation

Qwen3 with 4-bit weights and 128 generated tokens per request. "Batch" is the number of
requests running together, each with its own random prompt. Prefill and decode are tokens
per second over the whole batch, and total is the time for the whole batch.

Each cell lists **Ulmium / mlx-lm / mlx-lm with 8-bit prompts / llama.cpp**. The third is
mlx-lm with `MLX_ENABLE_INT8_QMM=1`, an MLX option that is off by default. Ulmium also reads
prompts with 8-bit activations, and does so by default.

| Model | Batch | Prompt | Prefill, tok/s | Decode, tok/s | Total, s (lower is better) |
|---|---|---|---|---|---|
| 0.6B | 1 | 128 | **17204** / 8504 / 9430 / 7991 | **351** / 335 / 333 / 277 | **0.37** / 0.40 / 0.40 / 0.48 |
| 0.6B | 1 | 1024 | **20650** / 14107 / 14882 / 9631 | **302** / 273 / 274 / 227 | **0.47** / 0.54 / 0.54 / 0.67 |
| 0.6B | 8 | 128 | **26206** / 16404 / 17547 / 11462 | **1950** / 1653 / 1652 / 1464 | **0.56** / 0.69 / 0.68 / 0.79 |
| 0.6B | 8 | 1024 | **17731** / 13279 / 14675 / 9739 | **813** / 780 / 782 / 705 | **1.64** / 1.93 / 1.87 / 2.29 |
| 0.6B | 16 | 128 | **22582** / 16187 / 17219 / 11415 | **2989** / 2277 / 2286 / 1445 | **0.76** / 1.03 / 1.01 / 1.60 |
| 0.6B | 16 | 1024 | **15941** / 13206 / 14592 / 9590 | **972** / 872 / 871 / 611 | **2.87** / 3.59 / 3.48 / 5.14 |
| 4B | 1 | 128 | **3232** / 1591 / 1876 / 1620 | **63.1** / 62.7 / 62.7 / 55.9 | **2.05** / 2.13 / 2.12 / 2.37 |
| 4B | 1 | 1024 | **3571** / 2281 / 2820 / 1656 | **59.0** / 58.8 / 58.7 / 52.7 | **2.44** / 2.64 / 2.56 / 3.05 |
| 4B | 8 | 128 | **3946** / 2487 / 3152 / 1761 | **394** / 385 / 385 / 321 | **2.84** / 3.08 / 3.00 / 3.77 |
| 4B | 8 | 1024 | **3411** / 1937 / 2465 / 1639 | **282** / 270 / 270 / 246 | **5.80** / 8.04 / 7.13 / 9.16 |
| 4B | 16 | 128 | **3701** / 2296 / 2838 / 1776 | **724** / 635 / 634 / 392 | **3.31** / 4.11 / 3.95 / 6.38 |
| 4B | 16 | 1024 | **3308** / 1907 / 2411 / 1644 | **422** / 367 / 367 / 265 | **9.20** / 14.18 / 12.38 / 17.69 |

Ulmium is ahead in every row. At batch 1 with the 4B model the decode speeds are less than
2% apart, which is close enough to call a tie, and most of the total is decoding. vLLM is in
a table of its own below, where Ulmium loses some rows.

## vLLM

`ulmium serve` against `vllm serve` with the vllm-metal plugin, both driven by vLLM's own
client over HTTP. The model files and the 128 generated tokens per request are the same as
above. Each cell lists **Ulmium / vLLM**.

| Model | Requests | Prompt | Prompt, tok/s | Mean time to first token, ms | Generation, tok/s | Total, s |
|---|---|---|---|---|---|---|
| 0.6B | 1 | 128 | **7308** / 4951 | **18** / 26 | **336** / 320 | **0.40** / 0.42 |
| 0.6B | 1 | 1024 | **17002** / 11917 | **60** / 86 | **295** / 253 | **0.49** / 0.59 |
| 0.6B | 1 | 7000 | **8931** / 8564 | **784** / 818 | **128** / 111 | **1.77** / 1.96 |
| 0.6B | 8 | 128 | **16584** / 11458 | **49** / 89 | **1839** / 1737 | **0.61** / 0.67 |
| 0.6B | 8 | 200 | **17669** / 12329 | **66** / 123 | **1650** / 1565 | **0.70** / 0.77 |
| 0.6B | 8 | 1024 | **17054** / 12570 | **283** / 475 | **788** / 714 | **1.70** / 2.04 |
| 0.6B | 8 | 1500 | **15627** / 12062 | **426** / 645 | **610** / 511 | **2.30** / 2.90 |
| 0.6B | 16 | 128 | **18754** / 12966 | **76** / 151 | **2868** / 2644 | **0.81** / 0.92 |
| 0.6B | 16 | 1024 | **15610** / 12039 | **553** / 831 | **951** / 784 | **2.93** / 3.80 |
| 4B | 1 | 128 | **2572** / 1492 | **50** / 86 | **61.5** / 60.7 | **2.11** / 2.18 |
| 4B | 1 | 1024 | **3436** / 2171 | **298** / 472 | 57.5 / **59.0** | **2.51** / 2.63 |
| 4B | 1 | 7000 | **2128** / 1639 | **3290** / 4272 | 41.9 / **43.2** | **6.32** / 7.21 |
| 4B | 8 | 128 | **3236** / 2094 | **239** / 487 | 354 / **399** | 3.17 / **3.04** |
| 4B | 8 | 200 | **3300** / 1953 | **326** / 781 | 342 / **386** | **3.42** / 3.44 |
| 4B | 8 | 1024 | **3354** / 1937 | **1464** / 3107 | 264 / **288** | **6.08** / 7.66 |
| 4B | 8 | 1500 | **3176** / 1867 | **2130** / 4201 | 230 / **252** | **7.83** / 10.30 |
| 4B | 16 | 128 | **3486** / 1954 | **389** / 1009 | 647 / **714** | **3.69** / 3.88 |
| 4B | 16 | 1024 | **3263** / 1742 | **2724** / 5885 | 396 / **426** | **9.55** / 13.90 |

- **Prompts.** Ulmium reads them faster in every row, by 1.3 to 1.9 times in most. Part of
  that comes from 8-bit prompts. This version of vllm-metal is tied to an MLX version that
  has no 8-bit option.
- **Generation.** vLLM is faster with the 4B model in every row but one: by 7 to 13% with several
  requests, and by about 3% with one longer prompt.
- **Heat.** There were no rests between these runs, so the chip was warm, as on a busy
  server. That slowed Ulmium's 4B generation: in its own benchmark, 8 requests with
  128-token prompts ran at 363 tokens per second warm and 389 after a rest. The table above
  has rests, so don't compare the two tables with each other.

## 8-bit prompts

In steps of more than 32 tokens, Ulmium rounds the activations of 4-bit models to 8 bits,
because the neural accelerators multiply 8-bit integers faster. `--no-int8` turns it off.

| Model | Batch | Prompt | Prefill, 16-bit | Prefill, 8-bit | Change | Total, 16-bit | Total, 8-bit |
|---|---|---|---|---|---|---|---|
| 0.6B | 1 | 128 | 14087 | 17204 | +22% | 0.37 | 0.37 |
| 0.6B | 1 | 1024 | 14866 | 20650 | +39% | 0.49 | 0.47 |
| 0.6B | 8 | 128 | 17559 | 26206 | +49% | 0.58 | 0.56 |
| 0.6B | 8 | 1024 | 13383 | 17731 | +32% | 1.79 | 1.64 |
| 0.6B | 16 | 128 | 15864 | 22582 | +42% | 0.80 | 0.76 |
| 0.6B | 16 | 1024 | 12323 | 15941 | +29% | 3.17 | 2.87 |
| 4B | 1 | 128 | 2229 | 3232 | +45% | 2.07 | 2.05 |
| 4B | 1 | 1024 | 2200 | 3571 | +62% | 2.62 | 2.44 |
| 4B | 8 | 128 | 2335 | 3946 | +69% | 3.01 | 2.84 |
| 4B | 8 | 1024 | 2163 | 3411 | +58% | 7.19 | 5.80 |
| 4B | 16 | 128 | 2251 | 3701 | +64% | 3.68 | 3.31 |
| 4B | 16 | 1024 | 2117 | 3308 | +56% | 11.99 | 9.20 |

What it costs:

- **Quality.** Perplexity over 16,000 tokens of prose and 16,000 of code rose by 0.12%
  for the 0.6B model and 0.17% for the 4B model, with a standard error of about 0.1%. The
  largest change was 0.35%, for prose with the 4B model. The weights are not rounded.
- **Memory.** 33 MB more for the 0.6B model and 237 MB more for the 4B model.
- **Repeatability.** Steps of up to 32 tokens are not rounded. So an answer at temperature 0
  can differ a little depending on how many tokens of other requests share its steps.
- **Embeddings.** On the texts below, vectors made with and without it had an average cosine
  similarity of 0.999. The lowest of 1056 was 0.998.

## Embeddings

Qwen3-Embedding-0.6B over HTTP, through each server's `/v1/embeddings`. The texts are
sentences and passages from *Pride and Prejudice*. Numbers are tokens per second.

| Texts | Ulmium, 4-bit | llama.cpp, Q4_0 | llama.cpp, 16-bit | TEI, 16-bit |
|---|---|---|---|---|
| 256 single sentences, 5-112 tokens | **21773** | 10058 | 8590 | 833 |
| 32 passages, 474-533 tokens | **22222** | 9645 | 8078 | 1042 |
| 64 passages, 20-1025 tokens | **21960** | 9559 | 7926 | 1017 |

**The weights are not the same.** TEI has no 4-bit version of this model, so it runs the
original 16-bit weights, which are more than three times the size. Compare it with the
16-bit llama.cpp column, which runs the same weights. 4-bit vectors also differ slightly
from the original ones: the average cosine similarity to TEI's vectors was 0.96 for
Ulmium's 4-bit file (measured before 8-bit prompts) and 0.92 to 0.94 for llama.cpp's Q4_0 file. llama.cpp's 16-bit vectors
matched TEI's.

TEI is built mainly for NVIDIA GPUs and CPUs. On this Mac it was fastest with one text per
batch, because larger batches made it slower.

## Settings

For text generation, Ulmium and mlx-lm ran at their default settings, apart from the 8-bit
option where it is named, and llama.cpp at the
fastest `-ub` value. For embeddings, every server got the fastest settings found in a
separate sweep, on texts that were not used for the results.

- **Models.** Ulmium and mlx-lm used the same files, `mlx-community/Qwen3-0.6B-4bit` and
  `Qwen3-4B-4bit`. llama.cpp used Q4_0 files from `unsloth/Qwen3-0.6B-GGUF` and
  `unsloth/Qwen3-4B-GGUF`. Both formats take about 4.5 bits per weight.
- **vLLM.** `--max-num-batched-tokens 1024` gave the best total time of 1024, 2048 and 4096
  with the 4B model and 8 prompts of 1500 tokens. `VLLM_METAL_COMPILED_MLP=1` made no
  difference, so it stayed off. The numbers are medians of four runs in two rounds, with the
  order of the servers swapped between rounds. Each server was warmed up first. Ulmium was at commit
  `be318d0`, which has the same kernels as `fd51421`.
- **Embedding models.** Ulmium used `mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ`, TEI
  used `Qwen/Qwen3-Embedding-0.6B`, and llama.cpp used the 16-bit file from
  `Qwen/Qwen3-Embedding-0.6B-GGUF`. The Q4_0 file was made from it with `llama-quantize`.
- **llama.cpp, text.** `-ub 512` was the fastest of 512, 1024 and 2048 for both models.
  Its Metal tensor kernels were in use.
- **llama.cpp, embeddings.** `-kvu` matters: without it, short texts ran at about a
  quarter of the speed.
- **TEI.** `--max-batch-tokens 2048` is above the longest text, so nothing was cut.
- **Clients.** Four connections sending 32 texts each for the sentences (16 connections
  sending one text each for TEI), and 64 connections sending one text each for the rest.

```sh
# Text generation. $M is 0.6B or 4B.
ulmium bench mlx-community/Qwen3-$M-4bit --repeat 1 --json
mlx_lm.benchmark --model mlx-community/Qwen3-$M-4bit -p $PROMPT -g 128 -b $BATCH -n 1
MLX_ENABLE_INT8_QMM=1 mlx_lm.benchmark ...  # the same, with 8-bit prompts
llama-batched-bench -m Qwen3-$M-Q4_0.gguf -c 18432 -b 2048 -ub 512 -ngl 99 -fa on \
    -npp 128,1024 -ntg 128 -npl 1,8,16

# vLLM. $N requests with $PROMPT tokens, and a new $SEED for every run.
ulmium serve mlx-community/Qwen3-$M-4bit --name bench --max-context 8192 --kv-gb 4
vllm serve mlx-community/Qwen3-$M-4bit --served-model-name bench --max-model-len 8192 \
    --kv-cache-memory-bytes 4294967296 --max-num-batched-tokens 1024 \
    --no-enable-prefix-caching --generation-config vllm
vllm bench serve --model mlx-community/Qwen3-$M-4bit --served-model-name bench \
    --backend openai --endpoint /v1/completions --dataset-name random \
    --random-input-len $PROMPT --random-output-len 128 --random-range-ratio 0 \
    --num-prompts $N --max-concurrency $N --request-rate inf --ignore-eos --temperature 0 \
    --num-warmups 0 --ready-check-timeout-sec 0 --seed $SEED

# Embeddings
ulmium serve mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ --max-tokens-per-step 1024
llama-server -m Qwen3-Embedding-0.6B-Q4_0.gguf --embedding --pooling last -ngl 99 \
    -fa on -c 32768 -b 2048 -ub 2048 -np 256 -kvu
text-embeddings-router --model-id Qwen/Qwen3-Embedding-0.6B --dtype float16 \
    --max-batch-requests 1 --max-batch-tokens 2048 --max-client-batch-size 256
```

## Caveats

- **Heat.** This chip slowed by about 20% after a few minutes of steady work. Before each
  engine's turn, the test waited until a short reference run was back at full speed. For
  the 4B model, batch 8 with 1024-token prompts and both batch 16 rows were measured with
  that wait before every single run, and with `--delay 60` for mlx-lm, because its extra
  warm-up had been heating the chip. Ulmium runs slower than these numbers under steady work.
  vLLM kept its generation speed in the comparison above. The others were not tested warm.
- **Caches.** Ulmium reuses work for texts that start the same way. Every embedding
  measurement used a fresh server and new texts, so this did not help it here. In the vLLM
  comparison every prompt was new, and Ulmium reported no cached tokens in any response.
- **Prompts** for text generation are random tokens, and each engine's own benchmark tool
  makes them. The tools also split prefill and decode at slightly different points, so the
  total is the safest number to compare.
- This is one chip and two model sizes. Other Macs can give a different order.
