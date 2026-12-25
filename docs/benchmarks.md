# Benchmarks

Measured on 25 December 2026 on one machine: a Mac with an Apple M6 (12 GPU cores), 32 GB
of memory and macOS 27.3. It was on AC power with low power mode off.

| Engine | Version |
|---|---|
| Ulmium | commit `137b501` |
| mlx-lm | 0.32.2, with MLX 0.33.0 |
| llama.cpp | b13712, the official macOS arm64 release |
| text-embeddings-inference (TEI) | 1.10.0, the Homebrew build |

Every number is the median of three rounds. The order of the engines changed from round
to round. **Bold** marks the best in a row.

## Text generation

Qwen3 with 4-bit weights and 128 generated tokens per request. "Batch" is the number of
requests running together, each with its own random prompt. Prefill and decode are tokens
per second over the whole batch, and total is the time for the whole batch.

Each cell lists **Ulmium / mlx-lm / llama.cpp**.

| Model | Batch | Prompt | Prefill, tok/s | Decode, tok/s | Total, s (lower is better) |
|---|---|---|---|---|---|
| 0.6B | 1 | 128 | **13891** / 8487 / 7991 | **345** / 328 / 277 | **0.38** / 0.41 / 0.48 |
| 0.6B | 1 | 1024 | **14703** / 13946 / 9631 | **297** / 270 / 227 | **0.50** / 0.55 / 0.67 |
| 0.6B | 8 | 128 | 15731 / **16243** / 11462 | **1843** / 1627 / 1464 | **0.61** / 0.70 / 0.79 |
| 0.6B | 8 | 1024 | **13322** / 13132 / 9739 | **791** / 771 / 705 | **1.83** / 1.96 / 2.29 |
| 0.6B | 16 | 128 | 15460 / **15985** / 11415 | **2871** / 2260 / 1445 | **0.83** / 1.03 / 1.60 |
| 0.6B | 16 | 1024 | 12290 / **12961** / 9590 | **948** / 862 / 611 | **3.22** / 3.63 / 5.14 |
| 4B | 1 | 128 | **2231** / 1575 / 1620 | **61.8** / 61.3 / 55.9 | **2.11** / 2.18 / 2.37 |
| 4B | 1 | 1024 | 2221 / **2268** / 1656 | **58.0** / 57.3 / 52.7 | **2.65** / 2.70 / 3.05 |
| 4B | 8 | 128 | 2215 / **2484** / 1761 | **365** / 364 / 321 | **3.22** / 3.24 / 3.77 |
| 4B | 8 | 1024 | **2162** / 1921 / 1639 | **282** / 271 / 246 | **7.20** / 8.05 / 9.16 |
| 4B | 16 | 128 | 2250 / **2320** / 1776 | **729** / 640 / 392 | **3.66** / 4.08 / 6.38 |
| 4B | 16 | 1024 | **2114** / 1863 / 1644 | **424** / 366 / 265 | **11.96** / 14.39 / 17.69 |

Ulmium has the lowest total in every row, but for the 4B model its lead over mlx-lm is only
1 to 3% at batch 1 and at batch 8 with short prompts. mlx-lm reads prompts faster in six
rows, by 2 to 12%. A likely reason is that it reads up to 2048 prompt tokens in one pass,
while Ulmium's default is 512.

## Embeddings

Qwen3-Embedding-0.6B over HTTP, through each server's `/v1/embeddings`. The texts are
sentences and passages from *Pride and Prejudice*. Numbers are tokens per second.

| Texts | Ulmium, 4-bit | llama.cpp, Q4_0 | llama.cpp, 16-bit | TEI, 16-bit |
|---|---|---|---|---|
| 256 single sentences, 5-112 tokens | **16508** | 10058 | 8590 | 833 |
| 32 passages, 474-533 tokens | **16443** | 9645 | 8078 | 1042 |
| 64 passages, 20-1025 tokens | **16326** | 9559 | 7926 | 1017 |

**The weights are not the same.** TEI has no 4-bit version of this model, so it runs the
original 16-bit weights, which are more than three times the size. Compare it with the
16-bit llama.cpp column, which runs the same weights. 4-bit vectors also differ slightly
from the original ones: the average cosine similarity to TEI's vectors was 0.96 for
Ulmium's 4-bit file and 0.92 to 0.94 for llama.cpp's Q4_0 file. llama.cpp's 16-bit vectors
matched TEI's.

TEI is built mainly for NVIDIA GPUs and CPUs. On this Mac it was fastest with one text per
batch, because larger batches made it slower.

## Settings

For text generation, Ulmium and mlx-lm ran at their default settings and llama.cpp at the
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
