# Benchmarks

Measured on 25 and 26 December 2026 on one machine: a Mac with an Apple M6 (12 GPU cores), 32 GB
of memory and macOS 27.3. It was on AC power with low power mode off.

| Engine | Version |
|---|---|
| Ulmium | text: commit `d686614`, embeddings: commit `137b501` |
| mlx-lm | 0.32.2, with MLX 0.33.0 |
| llama.cpp | b13712, the official macOS arm64 release |
| text-embeddings-inference (TEI) | 1.10.0, the Homebrew build |

Every number is the median of three rounds. The order of the engines changed from round
to round, except that the llama.cpp text numbers come from an earlier session, with the same settings and heat control. **Bold** marks the best in a row.

## Text generation

Qwen3 with 4-bit weights and 128 generated tokens per request. "Batch" is the number of
requests running together, each with its own random prompt. Prefill and decode are tokens
per second over the whole batch, and total is the time for the whole batch.

Each cell lists **Ulmium / mlx-lm / llama.cpp**.

| Model | Batch | Prompt | Prefill, tok/s | Decode, tok/s | Total, s (lower is better) |
|---|---|---|---|---|---|
| 0.6B | 1 | 128 | **14074** / 8488 / 7991 | **346** / 331 / 277 | **0.38** / 0.40 / 0.48 |
| 0.6B | 1 | 1024 | **14793** / 14025 / 9631 | **299** / 272 / 227 | **0.49** / 0.55 / 0.67 |
| 0.6B | 8 | 128 | **17496** / 16333 / 11462 | **1880** / 1641 / 1464 | **0.60** / 0.69 / 0.79 |
| 0.6B | 8 | 1024 | **13335** / 13043 / 9739 | **798** / 772 / 705 | **1.82** / 1.96 / 2.29 |
| 0.6B | 16 | 128 | 15792 / **16090** / 11415 | **2899** / 2276 / 1445 | **0.82** / 1.03 / 1.60 |
| 0.6B | 16 | 1024 | 12279 / **13147** / 9590 | **958** / 863 / 611 | **3.21** / 3.62 / 5.14 |
| 4B | 1 | 128 | **2229** / 1587 / 1620 | **62.6** / 62.2 / 55.9 | **2.08** / 2.15 / 2.37 |
| 4B | 1 | 1024 | 2192 / **2263** / 1656 | **58.7** / 58.5 / 52.7 | **2.63** / 2.65 / 3.05 |
| 4B | 8 | 128 | 2323 / **2487** / 1761 | **384** / 383 / 321 | **3.09** / 3.09 / 3.77 |
| 4B | 8 | 1024 | **2157** / 1896 / 1639 | **280** / 268 / 246 | **7.22** / 8.15 / 9.16 |
| 4B | 16 | 128 | 2248 / **2313** / 1776 | **720** / 628 / 392 | **3.69** / 4.14 / 6.38 |
| 4B | 16 | 1024 | **2108** / 1900 / 1644 | **417** / 363 / 265 | **12.06** / 14.26 / 17.69 |

Ulmium has the lowest total in every row, but for the 4B model its lead over mlx-lm is only
0 to 3% at batch 1 and at batch 8 with short prompts, and two of those three rows are close
enough to call a tie. mlx-lm reads prompts faster in five rows, by 2 to 7%.

MLX 0.33.0 also has an 8-bit path for prompts, which is off unless
`MLX_ENABLE_INT8_QMM=1` is set. It was off here.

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
