# Benchmarks

Measured on 25 and 26 December 2026 on one machine: a Mac with an Apple M6 (12 GPU cores), 32 GB
of memory and macOS 27.3. It was on AC power with low power mode off.

| Engine | Version |
|---|---|
| Ulmium | commit `6a68c52` |
| mlx-lm | 0.32.2, with MLX 0.33.0 |
| llama.cpp | b13712, the official macOS arm64 release |
| text-embeddings-inference (TEI) | 1.10.0, the Homebrew build |

Every number is the median of three rounds. The order of the engines changed from round
to round, except that the llama.cpp text numbers and the llama.cpp and TEI embedding numbers come from an earlier session, with the same settings, texts and heat control. **Bold** marks the best in a row.

## Text generation

Qwen3 with 4-bit weights and 128 generated tokens per request. "Batch" is the number of
requests running together, each with its own random prompt. Prefill and decode are tokens
per second over the whole batch, and total is the time for the whole batch.

Each cell lists **Ulmium / mlx-lm / mlx-lm with 8-bit prompts / llama.cpp**. The third is
mlx-lm with `MLX_ENABLE_INT8_QMM=1`, an MLX option that is off by default. Ulmium also reads
prompts with 8-bit activations, and does so by default.

| Model | Batch | Prompt | Prefill, tok/s | Decode, tok/s | Total, s (lower is better) |
|---|---|---|---|---|---|
| 0.6B | 1 | 128 | **16333** / 8504 / 9430 / 7991 | **347** / 335 / 333 / 277 | **0.37** / 0.40 / 0.40 / 0.48 |
| 0.6B | 1 | 1024 | **19607** / 14107 / 14882 / 9631 | **300** / 273 / 274 / 227 | **0.48** / 0.54 / 0.54 / 0.67 |
| 0.6B | 8 | 128 | **24587** / 16404 / 17547 / 11462 | **1909** / 1653 / 1652 / 1464 | **0.57** / 0.69 / 0.68 / 0.79 |
| 0.6B | 8 | 1024 | **16979** / 13279 / 14675 / 9739 | **804** / 780 / 782 / 705 | **1.67** / 1.93 / 1.87 / 2.29 |
| 0.6B | 16 | 128 | **21233** / 16187 / 17219 / 11415 | **2933** / 2277 / 2286 / 1445 | **0.78** / 1.03 / 1.01 / 1.60 |
| 0.6B | 16 | 1024 | **15330** / 13206 / 14592 / 9590 | **963** / 872 / 871 / 611 | **2.93** / 3.59 / 3.48 / 5.14 |
| 4B | 1 | 128 | **3138** / 1591 / 1876 / 1620 | **63.0** / 62.7 / 62.7 / 55.9 | **2.06** / 2.13 / 2.12 / 2.37 |
| 4B | 1 | 1024 | **3371** / 2281 / 2820 / 1656 | **59.0** / 58.8 / 58.7 / 52.7 | **2.46** / 2.64 / 2.56 / 3.05 |
| 4B | 8 | 128 | **3709** / 2487 / 3152 / 1761 | **393** / 385 / 385 / 321 | **2.86** / 3.08 / 3.00 / 3.77 |
| 4B | 8 | 1024 | **3265** / 1937 / 2465 / 1639 | **282** / 270 / 270 / 246 | **5.91** / 8.04 / 7.13 / 9.16 |
| 4B | 16 | 128 | **3475** / 2296 / 2838 / 1776 | **724** / 635 / 634 / 392 | **3.35** / 4.11 / 3.95 / 6.38 |
| 4B | 16 | 1024 | **3160** / 1907 / 2411 / 1644 | **415** / 367 / 367 / 265 | **9.49** / 14.18 / 12.38 / 17.69 |

Ulmium is ahead in every row. At batch 1 with the 4B model the decode speeds are less than
2% apart, which is close enough to call a tie, and most of the total is decoding.

## 8-bit prompts

In steps of more than 32 tokens, Ulmium rounds the activations of 4-bit models to 8 bits,
because the neural accelerators multiply 8-bit integers faster. `--no-int8` turns it off.

| Model | Batch | Prompt | Prefill, 16-bit | Prefill, 8-bit | Change | Total, 16-bit | Total, 8-bit |
|---|---|---|---|---|---|---|---|
| 0.6B | 1 | 128 | 14093 | 16333 | +16% | 0.38 | 0.37 |
| 0.6B | 1 | 1024 | 14856 | 19607 | +32% | 0.49 | 0.48 |
| 0.6B | 8 | 128 | 17549 | 24587 | +40% | 0.59 | 0.57 |
| 0.6B | 8 | 1024 | 13384 | 16979 | +27% | 1.80 | 1.67 |
| 0.6B | 16 | 128 | 15835 | 21233 | +34% | 0.81 | 0.78 |
| 0.6B | 16 | 1024 | 12327 | 15330 | +24% | 3.19 | 2.93 |
| 4B | 1 | 128 | 2229 | 3138 | +41% | 2.07 | 2.06 |
| 4B | 1 | 1024 | 2200 | 3371 | +53% | 2.62 | 2.46 |
| 4B | 8 | 128 | 2335 | 3709 | +59% | 3.02 | 2.86 |
| 4B | 8 | 1024 | 2163 | 3265 | +51% | 7.18 | 5.91 |
| 4B | 16 | 128 | 2250 | 3475 | +54% | 3.68 | 3.35 |
| 4B | 16 | 1024 | 2117 | 3160 | +49% | 12.03 | 9.49 |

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
  warm-up had been heating the chip. Long jobs will run slower than these numbers on every engine.
- **Caches.** Ulmium reuses work for texts that start the same way. Every embedding
  measurement used a fresh server and new texts, so this did not help it here.
- **Prompts** for text generation are random tokens, and each engine's own benchmark tool
  makes them. The tools also split prefill and decode at slightly different points, so the
  total is the safest number to compare.
- This is one chip and two model sizes. Other Macs can give a different order.
