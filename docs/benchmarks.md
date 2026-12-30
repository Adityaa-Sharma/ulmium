# Benchmarks

Measured from 25 to 30 December 2026 on one machine: a Mac with an Apple M6 (12 GPU cores), 32 GB
of memory and macOS 27.3. It was on AC power with low power mode off.

| Engine | Version |
|---|---|
| Ulmium | commit `e0bce11` for text with Qwen3-0.6B and 4B, `11fa6ff` for Gemma 4, Qwen3-30B-A3B, Qwen3.6 and Qwen3.8, `e724a9e` for Gemma 3, `30d2015` for a draft model, `2858cb1` for a trained guesser, `5629370` for more guesses, `6600be2` for gpt-oss, Mistral, Qwen2.5, Llama and Qwen4, `1b7ec16` for Gemma 4 E2B and E4B |
| mlx-lm | 0.32.2, with MLX 0.33.0 |
| vLLM | 0.35.0, with vllm-metal 0.35.0 and MLX 0.32.5 |
| llama.cpp | b13712, the official macOS arm64 release |
| text-embeddings-inference (TEI) | 1.10.0, the Homebrew build |

Except for vLLM and the larger models, every number is the median of three rounds, and the chip rested before each
engine's turn. Ulmium's text numbers were measured last. The mlx-lm, llama.cpp and TEI numbers
and Ulmium's embedding numbers (commit `9f6179e`) come from earlier sessions with the same
settings and rests. **Bold** marks the best in a row.

## Where Ulmium is not ahead

- With images of 512 x 512, Z-Image-Turbo is only 8% faster than with MLX.
- With a single request to Qwen3-4B, generation is a tie with mlx-lm and vLLM, and with a single
  request to Qwen3.8-27B it is a tie with mlx-lm. All of them mostly wait for memory.
- Qwen3.6-35B-A3B and Qwen3.8-27B take 21 to 24 GB of memory in Ulmium, which is close to the limit
  of a Mac with 32 GB.
- In a steady stream with 16 requests to Qwen3.6-35B-A3B at a time, the slowest 1% take about as long
  as with mlx-lm.
- With a draft model, Ulmium is about 10% faster than mlx-lm at its best setting over all our
  prompts, but slower for maths and, with Qwen3-32B, for changing given code.
- With a trained guesser for Qwen3.8-27B, Ulmium is only about 3% faster than mlx-dspark over all
  our prompts. Maths and changing given code are level, and lists and summaries 1 to 3% slower.
- With several requests to gpt-oss-20b, mlx-lm reads prompts 17 to 20% faster. Ulmium still finishes
  first, as it generates about twice as fast.
- With a single request to Gemma 3 12B, mlx-lm needs less memory: 8.1 GB against 9.2.
- With a single request to Gemma 4 E4B, generation is a tie with mlx-lm.

## Text generation

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/total-4b-dark.svg">
  <img alt="Seconds to finish 1, 8 and 16 requests with Qwen3-4B. Ulmium: 2.39, 5.33, 8.65. mlx-lm: 2.56, 7.13, 12.38. llama.cpp: 3.05, 9.16, 17.69." src="charts/total-4b-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/generation-4b-dark.svg">
  <img alt="Tokens per second with 1, 8 and 16 requests to Qwen3-4B. Ulmium: 63.2, 455, 803. mlx-lm: 62.7, 385, 635. llama.cpp: 55.9, 321, 392." src="charts/generation-4b-light.svg">
</picture>

Qwen3 with 4-bit weights and 128 generated tokens per request. "Batch" is the number of
requests running together, each with its own random prompt. Prefill and decode are tokens
per second over the whole batch, and total is the time for the whole batch.

Each cell lists **Ulmium / mlx-lm / mlx-lm with 8-bit prompts / llama.cpp**. The third is
mlx-lm with `MLX_ENABLE_INT8_QMM=1`, an MLX option that is off by default. Ulmium also reads
prompts with 8-bit activations, and does so by default.

| Model | Batch | Prompt | Prefill, tok/s | Decode, tok/s | Total, s (lower is better) |
|---|---|---|---|---|---|
| 0.6B | 1 | 128 | **17777** / 8504 / 9430 / 7991 | **348** / 335 / 333 / 277 | **0.37** / 0.40 / 0.40 / 0.48 |
| 0.6B | 1 | 1024 | **23359** / 14107 / 14882 / 9631 | **301** / 273 / 274 / 227 | **0.47** / 0.54 / 0.54 / 0.67 |
| 0.6B | 8 | 128 | **27099** / 16404 / 17547 / 11462 | **2009** / 1653 / 1652 / 1464 | **0.54** / 0.69 / 0.68 / 0.79 |
| 0.6B | 8 | 1024 | **19417** / 13279 / 14675 / 9739 | **834** / 780 / 782 / 705 | **1.57** / 1.93 / 1.87 / 2.29 |
| 0.6B | 16 | 128 | **23278** / 16187 / 17219 / 11415 | **3039** / 2277 / 2286 / 1445 | **0.75** / 1.03 / 1.01 / 1.60 |
| 0.6B | 16 | 1024 | **17237** / 13206 / 14592 / 9590 | **986** / 872 / 871 / 611 | **2.77** / 3.59 / 3.48 / 5.14 |
| 4B | 1 | 128 | **3296** / 1591 / 1876 / 1620 | **63.2** / 62.7 / 62.7 / 55.9 | **2.05** / 2.13 / 2.12 / 2.37 |
| 4B | 1 | 1024 | **3782** / 2281 / 2820 / 1656 | **59.9** / 58.8 / 58.7 / 52.7 | **2.39** / 2.64 / 2.56 / 3.05 |
| 4B | 8 | 128 | **3991** / 2487 / 3152 / 1761 | **455** / 385 / 385 / 321 | **2.49** / 3.08 / 3.00 / 3.77 |
| 4B | 8 | 1024 | **3589** / 1937 / 2465 / 1639 | **315** / 270 / 270 / 246 | **5.33** / 8.04 / 7.13 / 9.16 |
| 4B | 16 | 128 | **3754** / 2296 / 2838 / 1776 | **803** / 635 / 634 / 392 | **3.04** / 4.11 / 3.95 / 6.38 |
| 4B | 16 | 1024 | **3476** / 1907 / 2411 / 1644 | **455** / 367 / 367 / 265 | **8.65** / 14.18 / 12.38 / 17.69 |

Ulmium is ahead in every row. At batch 1 with the 4B model the decode speeds are less than
2% apart, which is close enough to call a tie, and most of the total is decoding. vLLM is in
a table of its own below.

## vLLM

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/first-token-4b-dark.svg">
  <img alt="Average seconds to the first token with 1, 8 and 16 requests to Qwen3-4B. Ulmium: 0.28, 1.39, 2.61. vLLM: 0.48, 3.20, 6.00." src="charts/first-token-4b-light.svg">
</picture>

`ulmium serve` against `vllm serve` with the vllm-metal plugin, both driven by vLLM's own
client over HTTP. The model files and the 128 generated tokens per request are the same as
above. Each cell lists **Ulmium / vLLM**.

| Model | Requests | Prompt | Prompt, tok/s | Mean time to first token, ms | Generation, tok/s | Total, s |
|---|---|---|---|---|---|---|
| 0.6B | 1 | 128 | **7424** / 4953 | **17** / 26 | **335** / 323 | **0.40** / 0.42 |
| 0.6B | 1 | 1024 | **18870** / 11943 | **54** / 86 | **296** / 255 | **0.48** / 0.58 |
| 0.6B | 1 | 7000 | **11243** / 8875 | **623** / 789 | **129** / 113 | **1.61** / 1.91 |
| 0.6B | 8 | 128 | **16789** / 11481 | **47** / 88 | **1934** / 1752 | **0.58** / 0.67 |
| 0.6B | 8 | 200 | **17138** / 12345 | **64** / 123 | **1741** / 1583 | **0.66** / 0.77 |
| 0.6B | 8 | 1024 | **18565** / 12555 | **261** / 475 | **817** / 715 | **1.61** / 2.03 |
| 0.6B | 8 | 1500 | **17183** / 12075 | **386** / 645 | **626** / 513 | **2.19** / 2.90 |
| 0.6B | 16 | 128 | **19364** / 12946 | **74** / 151 | **2939** / 2664 | **0.78** / 0.92 |
| 0.6B | 16 | 1024 | **16852** / 12019 | **506** / 832 | **970** / 771 | **2.82** / 3.84 |
| 4B | 1 | 128 | **2608** / 1489 | **49** / 86 | **62.1** / 60.9 | **2.09** / 2.17 |
| 4B | 1 | 1024 | **3634** / 2136 | **282** / 480 | 58.9 / **59.1** | **2.44** / 2.63 |
| 4B | 1 | 7000 | **2542** / 1533 | **2757** / 4566 | **44.1** / 43.2 | **5.64** / 7.51 |
| 4B | 8 | 128 | **3270** / 2088 | **236** / 488 | **446** / 401 | **2.58** / 3.02 |
| 4B | 8 | 200 | **3372** / 1935 | **321** / 789 | **427** / 386 | **2.83** / 3.44 |
| 4B | 8 | 1024 | **3523** / 1882 | **1394** / 3196 | **309** / 289 | **5.42** / 7.76 |
| 4B | 8 | 1500 | **3296** / 1852 | **2046** / 4247 | **262** / 253 | **7.20** / 10.33 |
| 4B | 16 | 128 | **3544** / 1919 | **382** / 1028 | **788** / 716 | **3.13** / 3.89 |
| 4B | 16 | 1024 | **3415** / 1714 | **2609** / 5996 | **441** / 426 | **8.87** / 14.04 |

- **Prompts.** Ulmium reads them faster in every row, by 1.3 to 2 times. Part of
  that comes from 8-bit prompts. This version of vllm-metal is tied to an MLX version that
  has no 8-bit option.
- **Generation.** Ulmium is 3 to 11% faster with the 4B model and several requests, and
  4 to 26% faster with the 0.6B model. With one request and the 4B model the two are within
  2% of each other, and vLLM is slightly ahead with a prompt of 1024 tokens. There, both
  mostly wait for memory to deliver the weights.
- **Heat.** There were no rests between these runs, so the chip was warm, as on a busy
  server. The table above has rests, so don't compare the two tables with each other.

## Larger models

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/larger-models-dark.svg">
  <img alt="Seconds to finish 16 requests of 1,024 prompt tokens. Qwen3-30B-A3B: Ulmium 12.0, mlx-lm 19.9, llama.cpp 22.7. Qwen3.6-35B-A3B: 13.2, 17.7, 24.1. Gemma 4 26B-A4B: 14.0, 20.6, 25.4. Qwen3.8-27B: 47.3, 69.2, 99.4." src="charts/larger-models-light.svg">
</picture>

Total seconds for the whole batch, lower is better, with 4-bit weights and 128 generated tokens
per request. Measured on 26 December 2026, with the chip rested before each run. Ulmium's numbers
are the median of two or three runs. **The other engines ran once per row**, so gaps of a few
percent mean little.

| Model | Requests | Prompt | Ulmium | mlx-lm | mlx-lm, 8-bit prompts | llama.cpp |
|---|---|---|---|---|---|---|
| Gemma 4 26B-A4B | 1 | 128 | **2.06** | 2.25 | 2.26 | 2.44 |
| | 1 | 1024 | **2.50** | 2.99 | 2.94 | 3.21 |
| | 8 | 128 | **4.27** | 6.13 | 6.06 | 6.42 |
| | 8 | 1024 | **8.12** | 11.27 | 10.99 | 12.98 |
| | 16 | 128 | **6.31** | 9.97 | 9.70 | 11.69 |
| | 16 | 1024 | **13.96** | 20.66 | 20.56 | 25.39 |
| Qwen3.6-35B-A3B | 1 | 128 | **1.73** | 2.05 | 2.05 | 2.85 |
| | 1 | 1024 | **1.99** | 2.41 | 2.37 | 3.45 |
| | 8 | 128 | **5.07** | 5.91 | 6.25 | 7.22 |
| | 8 | 1024 | **7.78** | 10.15 | 9.94 | 13.22 |
| | 16 | 128 | **7.79** | 9.97 | 9.85 | 12.35 |
| | 16 | 1024 | **13.18** | 17.89 | 17.67 | 24.10 |
| Qwen3.8-27B | 1 | 128 | **12.96** | 13.46 | 13.41 | 14.31 |
| | 1 | 1024 | **14.54** | 16.29 | 15.40 | 17.89 |
| | 8 | 128 | **16.49** | 20.89 | 20.12 | 23.11 |
| | 8 | 1024 | **29.55** | 55.42 | 43.89 | 54.18 |
| | 16 | 128 | **20.17** | 28.14 | 25.88 | 39.82 |
| | 16 | 1024 | **47.28** | 88.95 \* | 69.19 \* | 99.37 |
| Qwen3-30B-A3B | 1 | 128 | **1.70** | 2.13 | 1.88 | 2.06 |
| | 1 | 1024 | **2.03** | 2.45 | 2.43 | 2.67 |
| | 8 | 128 | **5.24** | 6.86 | 6.77 | 6.10 |
| | 8 | 1024 | **6.55** | 11.45 | 11.22 | 11.87 |
| | 16 | 128 | **7.16** | 11.09 | 10.95 | 10.81 |
| | 16 | 1024 | **11.97** | 19.86 | 20.25 | 22.74 |

\* mlx-lm ran out of GPU memory here with its default settings, so these two runs used
`--prefill-step-size 512`.

The first three models in tokens per second, as prompt reading / generation:

| Model | Requests | Prompt | Ulmium | mlx-lm | mlx-lm, 8-bit prompts | llama.cpp |
|---|---|---|---|---|---|---|
| Gemma 4 26B-A4B | 1 | 128 | 1546 / 64 | 915 / 61 | 960 / 60 | 920 / 56 |
| | 1 | 1024 | 3031 / 59 | 1650 / 54 | 1724 / 55 | 1389 / 52 |
| | 8 | 128 | 3357 / 256 | 1792 / 184 | 1881 / 185 | 1434 / 180 |
| | 8 | 1024 | 2669 / 190 | 1847 / 150 | 1958 / 150 | 1408 / 143 |
| | 16 | 128 | 2895 / 357 | 1778 / 232 | 1881 / 238 | 1436 / 200 |
| | 16 | 1024 | 2567 / 236 | 1800 / 177 | 1869 / 174 | 1388 / 151 |
| Qwen3.6-35B-A3B | 1 | 128 | 1270 / 78 | 476 / 72 | 488 / 72 | 409 / 51 |
| | 1 | 1024 | 3045 / 77 | 1770 / 70 | 1842 / 71 | 1123 / 50 |
| | 8 | 128 | 3093 / 214 | 1613 / 194 | 1677 / 182 | 1104 / 163 |
| | 8 | 1024 | 2411 / 219 | 1838 / 180 | 1931 / 180 | 1204 / 159 |
| | 16 | 128 | 2484 / 287 | 1612 / 235 | 1684 / 237 | 1148 / 194 |
| | 16 | 1024 | 2312 / 294 | 1837 / 228 | 1928 / 223 | 1237 / 189 |
| Qwen3.8-27B | 1 | 128 | 542 / 10.0 | 236 / 9.9 | 274 / 9.9 | 209 / 9.3 |
| | 1 | 1024 | 585 / 9.9 | 312 / 9.9 | 430 / 9.8 | 250 / 9.3 |
| | 8 | 128 | 594 / 69 | 307 / 58 | 426 / 58 | 246 / 54 |
| | 8 | 1024 | 571 / 63 | 223 / 55 | 332 / 53 | 241 / 51 |
| | 16 | 128 | 560 / 121 | 285 / 98 | 427 / 97 | 249 / 65 |
| | 16 | 1024 | 549 / 103 | 245 / 93 \* | 349 / 92 \* | 245 / 63 |

- **Close calls.** With one request to Qwen3.8-27B, generation is a tie with mlx-lm: the speeds
  are less than 1% apart. Both mostly wait for memory there. Ulmium's lower totals come from
  reading prompts faster.
- **Prompts.** All but Qwen3.8-27B are mixtures of experts. The text of a prompt decides how
  many different experts a step needs, and each engine's own benchmark makes its prompts. That
  makes this comparison less exact than the others.
- **Memory.** In these runs, Ulmium still reserved its whole KV cache when it started. Since commit
  `d9691d0` the cache grows when requests need it. Measured again with `e724a9e`, one request with
  128 tokens and 16 with 1024 took at most 16.8 and 19.1 GB for Gemma 4 (two runs each), 20.6 and
  21.7 for Qwen3.8-27B, and 23.4 and 23.5 for Qwen3.6-35B-A3B (one run each). mlx-lm took 15.4 to
  27.1 GB for these models, depending on the row. They are close to the limit of 32 GB. In the runs
  of the table, macOS swapped 0.5 to 1.6 GB in five of Ulmium's 15 runs of Qwen3.6-35B-A3B, which
  slowed one of them by 9%, and up to 1.2 GB in one row of Gemma 4 while mlx-lm ran. In the new
  runs it swapped 1.8 GB in one of Qwen3.6-35B-A3B.
- **Quality.** Perplexity on 8,176 tokens of English text, Ulmium against MLX: 4.896 and 4.895
  for Qwen3-30B-A3B, 3.135 and 3.141 for Qwen3.6-35B-A3B, 3.626 and 3.622 for Qwen3.8-27B. For
  Gemma 4 on text in its chat format it was 7.29 and 7.33.

### A stream of requests

Averages hide the slowest requests. This test sent a steady stream to `ulmium serve` 0.2.0 and to
`mlx_lm.server`, with the same client over HTTP on 30 December 2026. As soon as one request was
done, the next one started, so 16 were always running. Each percentile comes from 320 requests, in
two streams of 160 with the order of the servers swapped. p95 is the time that 95% of the requests
stayed within.

| Model | Server | First token, s: p50 | p95 | p99 | Whole request, s: p50 | p95 | p99 |
|---|---|---|---|---|---|---|---|
| Gemma 4 26B-A4B | Ulmium | **1.1** | **3.6** | **6.4** | **15.0** | **17.4** | **20.5** |
| | mlx-lm | 9.1 | 10.2 | 11.3 | 21.2 | 26.4 | 28.3 |
| Qwen3.6-35B-A3B | Ulmium | **1.3** | **4.1** | **7.4** | **15.5** | **17.9** | 21.0 |
| | mlx-lm | 9.0 | 9.7 | 9.8 | 19.1 | 20.2 | **20.8** |

| Model | Server | Generation, tok/s | Peak memory, GB | Growth of swap in use, GB |
|---|---|---|---|---|
| Gemma 4 26B-A4B | Ulmium | **132, 137** | **17.9, 18.0** | 0, 0 |
| | mlx-lm | 96, 93 | 24.6, 24.5 | 0.7, 1.0 |
| Qwen3.6-35B-A3B | Ulmium | **131, 132** | **22.7, 22.8** | 0, 0 |
| | mlx-lm | 104, 107 | 25.5, 25.3 | 1.0, 0.9 |

- **Where Ulmium is behind.** The slowest 1% of the requests to Qwen3.6-35B-A3B took about as long
  as with mlx-lm. After its first token, an answer was usually done sooner with mlx-lm: the median
  was 10.2 seconds against 14.1 for Qwen3.6-35B-A3B, and 12.3 against 13.8 for Gemma 4.
- **Settings.** Ulmium ran at its defaults. With its own defaults, mlx-lm's server ran out of GPU
  memory with both models in every try, so it ran with `--prompt-cache-size 1` instead of 10, and
  with 8-bit prompts.
- **Swap.** The second table lists both streams. Swap was measured for the whole Mac. Other apps
  were open, and 5 to 8.5 GB of swap was in use before the streams started. The little that was
  added for mlx-lm caused no long tail: its p95 was within 25% of its median.
- **Prompts** were different pieces of English manuals with 1024 tokens, and answers had up to 128
  tokens. The table above uses random tokens and rests, so don't compare the two. No response
  reported cached tokens.

### gpt-oss, Mistral, Qwen2.5, Llama and Qwen4

Measured on 29 December 2026 at commit `6600be2`, with 128 generated tokens per request. The
engines took turns, in another order every round, and the chip rested before every run. Numbers
are the median of three rounds for gpt-oss-20b, Llama and Qwen2.5-0.5B, and of two for the others.

| Model | Requests | Prompt | Total, s: Ulmium | mlx-lm | mlx-lm, 8-bit prompts | Prompt / generation, tok/s: Ulmium | mlx-lm | mlx-lm, 8-bit prompts |
|---|---|---|---|---|---|---|---|---|
| gpt-oss-20b | 1 | 128 | **2.39** | 2.78 | 2.78 | 1158 / 55.8 | 876 / 50.8 | 884 / 50.7 |
| | 1 | 1024 | **2.84** | 3.20 | 3.18 | 1969 / 54.7 | 1998 / 49.9 | 2031 / 49.9 |
| | 8 | 128 | **6.08** | 11.03 | 11.05 | 1890 / 183 | 2190 / 98.0 | 2204 / 97.8 |
| | 8 | 1024 | **10.05** | 14.64 | 14.58 | 1958 / 164 | 2252 / 94.2 | 2317 / 94.0 |
| | 16 | 128 | **7.96** | 15.88 | 15.81 | 1903 / 290 | 2201 / 138 | 2222 / 139 |
| | 16 | 1024 | **15.63** | 23.01 | 22.90 | 1926 / 251 | 2252 / 131 | 2319 / 130 |
| Mistral-7B | 1 | 128 | **3.48** | 3.63 | 3.60 | 1613 / 37.3 | 838 / 37.4 | 1013 / 37.4 |
| | 1 | 1024 | **4.07** | 4.49 | 4.25 | 1844 / 36.2 | 1187 / 35.9 | 1649 / 36.0 |
| | 8 | 128 | **4.36** | 5.39 | 5.08 | 1796 / 268 | 1280 / 226 | 1808 / 230 |
| | 8 | 1024 | **8.51** | 13.98 | 11.32 | 2043 / 213 | 985 / 183 | 1414 / 187 |
| | 16 | 128 | **4.93** | 6.79 | 6.18 | 2080 / 506 | 1253 / 400 | 1809 / 409 |
| | 16 | 1024 | **13.26** | 24.10 | 18.96 | 2052 / 339 | 970 / 287 | 1388 / 289 |
| Qwen2.5-Coder-7B | 1 | 128 | **3.46** | 3.67 | 3.65 | 1701 / 37.5 | 898 / 36.9 | 1022 / 36.9 |
| | 1 | 1024 | **4.01** | 4.43 | 4.22 | 2080 / 36.1 | 1253 / 36.0 | 1697 / 35.9 |
| | 8 | 128 | **4.25** | 5.18 | 4.89 | 2057 / 270 | 1311 / 236 | 1846 / 239 |
| | 8 | 1024 | **8.09** | 13.22 | 10.34 | 2227 / 217 | 1007 / 203 | 1536 / 207 |
| | 16 | 128 | **4.93** | 6.35 | 5.81 | 2241 / 497 | 1298 / 432 | 1844 / 440 |
| | 16 | 1024 | **12.65** | 22.70 | 16.91 | 2208 / 342 | 988 / 336 | 1512 / 340 |
| Llama-3.2-1B | 1 | 128 | **0.63** | 0.69 | 0.69 | 5411 / 209 | 3736 / 201 | 3825 / 201 |
| | 1 | 1024 | **0.75** | 0.87 | 0.85 | 9627 / 197 | 8009 / 178 | 9649 / 178 |
| | 8 | 128 | **0.82** | 1.06 | 1.04 | 9066 / 1428 | 8536 / 1113 | 10503 / 1121 |
| | 8 | 1024 | **1.56** | 2.44 | 2.21 | 12313 / 1077 | 7756 / 757 | 9689 / 770 |
| | 16 | 128 | **0.91** | 1.41 | 1.36 | 12928 / 2668 | 8925 / 1759 | 11076 / 1780 |
| | 16 | 1024 | **2.35** | 3.65 | 3.22 | 12956 / 1650 | 7830 / 1337 | 9739 / 1359 |
| Qwen2.5-0.5B | 1 | 128 | **0.31** | 0.36 | 0.36 | 6875 / 436 | 4894 / 401 | 4698 / 402 |
| | 1 | 1024 | **0.39** | 0.42 | 0.42 | 17664 / 384 | 14800 / 379 | 15521 / 378 |
| | 8 | 128 | **0.41** | 0.61 | 0.60 | 16234 / 2906 | 16661 / 1929 | 16408 / 1946 |
| | 8 | 1024 | **0.89** | 1.17 | 1.12 | 24774 / 1708 | 18210 / 1455 | 20477 / 1468 |
| | 16 | 128 | **0.48** | 0.78 | 0.77 | 25724 / 4990 | 18600 / 3130 | 18870 / 3165 |
| | 16 | 1024 | **1.43** | 1.88 | 1.78 | 26004 / 2229 | 18429 / 2097 | 20782 / 2113 |
| Qwen4-35B-A3B | 1 | 128 | 2.17 | – | – | 776 / 63.4 | – | – |
| | 1 | 1024 | 2.74 | – | – | 1472 / 62.2 | – | – |
| | 8 | 128 | 5.03 | – | – | 1616 / 231 | – | – |
| | 8 | 1024 | 10.02 | – | – | 1506 / 209 | – | – |
| | 16 | 128 | 7.67 | – | – | 1454 / 319 | – | – |
| | 16 | 1024 | 17.77 | – | – | 1493 / 264 | – | – |

- **Reading prompts.** With several requests to gpt-oss-20b, mlx-lm's better mode reads prompts 17
  to 20% faster than Ulmium, and with 8 requests of 128 tokens to Llama-3.2-1B 16% faster. Ulmium's
  lower totals come from generation there.
- **Close calls.** With one request, generation is a tie for Mistral-7B, Qwen2.5-Coder-7B and, with
  1024 prompt tokens, Qwen2.5-0.5B: the speeds are less than 2% apart. So it is for
  Qwen2.5-Coder-7B with 16 requests of 1024 tokens.
- **mlx-lm with 8-bit prompts.** That option only has an effect on weights in `bfloat16`. The
  Mistral, Llama and Qwen2.5 files are in `float16`, so they were converted to `bfloat16` when they
  were loaded for this mode. The other mode used the files as they are.
- **Qwen4.** mlx-lm 0.32.2 cannot run it, so there is nothing to compare with.
- **Repeated runs.** The first runs of gpt-oss-20b and Qwen2.5-0.5B were replaced as a whole. Other
  work on the Mac had slowed all engines during the first, and it was on battery for a minute
  during the second.
- **Quality.** On 8,192 tokens of text, perplexity differs from mlx-lm's by +0.32% for Qwen2.5-0.5B,
  +0.18% for Qwen2.5-Coder-7B, +0.06% for Llama-3.2-1B and -0.07% for Mistral-7B. Without 8-bit
  prompts it is within 0.03% for all four. For gpt-oss-20b, both engines were compared with mlx-lm
  in 32-bit floats on two chats of 1,024 tokens: the mean KL divergence was 0.0067 for Ulmium and
  0.0076 for mlx-lm.

### Gemma 4 E2B and E4B

Measured on 30 December 2026 at commit `1b7ec16`, with `mlx-community/gemma-4-e2b-it-4bit` and
`gemma-4-e4b-it-4bit`, and 128 generated tokens per request. Numbers are the median of three rounds,
with the same rest before every run of either engine.

| Model | Requests | Prompt | Total, s: Ulmium | mlx-lm | mlx-lm, 8-bit prompts | Prompt / generation, tok/s: Ulmium | mlx-lm | mlx-lm, 8-bit prompts |
|---|---|---|---|---|---|---|---|---|
| Gemma 4 E2B | 1 | 128 | **1.26** | 1.38 | 1.38 | 4674 / 103.0 | 3246 / 98.8 | 3393 / 98.8 |
| | 1 | 1024 | **1.40** | 1.50 | 1.47 | 11923 / 96.9 | 8765 / 95.9 | 9649 / 95.8 |
| | 8 | 128 | **1.44** | 1.82 | 1.83 | 11499 / 750 | 11107 / 601 | 12566 / 599 |
| | 8 | 1024 | **2.21** | 2.83 | 2.71 | 13849 / 592 | 10335 / 515 | 11880 / 516 |
| | 16 | 128 | **1.75** | 2.22 | 2.19 | 14663 / 1237 | 11512 / 1025 | 13074 / 1029 |
| | 16 | 1024 | **3.21** | 4.23 | 4.02 | 13903 / 884 | 10249 / 786 | 11849 / 789 |
| Gemma 4 E4B | 1 | 128 | **2.45** | 2.57 | 2.58 | 2650 / 53.0 | 1553 / 52.6 | 1714 / 52.1 |
| | 1 | 1024 | **2.72** | 2.88 | 2.84 | 4452 / 51.1 | 3007 / 51.6 | 3517 / 51.5 |
| | 8 | 128 | **2.89** | 3.41 | 3.36 | 4226 / 382 | 3452 / 334 | 4185 / 333 |
| | 8 | 1024 | **4.71** | 6.42 | 5.88 | 4982 / 312 | 2837 / 293 | 3497 / 292 |
| | 16 | 128 | **3.40** | 4.15 | 4.06 | 5122 / 666 | 3501 / 581 | 4245 / 581 |
| | 16 | 1024 | **7.03** | 10.32 | 9.08 | 4966 / 480 | 2778 / 472 | 3496 / 472 |

- **Close calls.** With one request to E4B, generation is a tie: the speeds are about 1% apart. So
  it is for E2B with 1024 prompt tokens. The lower totals there come from reading the prompt faster.
- **Reading prompts.** With 8 requests of 128 tokens to E2B, mlx-lm's 8-bit mode reads prompts 9%
  faster than Ulmium.
- **Not the same hour.** The engines ran in separate blocks between 11:40 and 16:01. Other programs
  were open, and macOS had 7 to 11 GB of swap in use. Two of Ulmium's three runs of a row agree
  within 3%, but in two rows of E4B the third took 11 to 15% longer.
- **Quality.** On 2,044 tokens of text, perplexity differs from mlx-lm's by -0.01% for E2B and +0.26%
  for E4B. The standard errors are 0.96% and 0.80%, so this shows no difference.

### Gemma 3 12B

Measured on 27 December 2026 with `mlx-community/gemma-3-12b-it-4bit`. Each number is the mean of
two runs of either engine. mlx-lm is shown with 8-bit prompts, its faster mode in every row. We
have not run llama.cpp with this model.

| Requests | Prompt | Total, s: Ulmium | mlx-lm | Prompt / generation, tok/s: Ulmium | mlx-lm | Peak memory, GB: Ulmium | mlx-lm |
|---|---|---|---|---|---|---|---|
| 1 | 128 | **5.92** | 6.20 | 1180 / 21.9 | 608 / 21.4 | 9.2 | **8.1** |
| 1 | 1024 | **6.99** | 7.37 | 1217 / 20.7 | 929 / 20.5 | 9.2 | **8.8** |
| 8 | 128 | **7.49** | 8.66 | 1278 / 152 | 1009 / 134 | 10.0 | 10.0 |
| 8 | 1024 | **15.71** | 20.21 | 1167 / 110 | 796 / 103 | **12.1** | 16.3 |
| 16 | 128 | **9.09** | 10.64 | 1189 / 271 | 1001 / 238 | **10.1** | 13.9 |
| 16 | 1024 | **25.73** | 35.00 | 1125 / 160 | 767 / 150 | **15.7** | 26.2 |

- **Close calls.** With one request, generation is only 1 to 2% faster, which is a tie. The lower
  totals there come from reading the prompt faster.
- **Not the same hour.** mlx-lm ran early in the morning, when nobody used the Mac. Ulmium ran
  around noon, when the Mac was also used for other things, which probably slowed it down a little.
- **Quality.** On nine texts of 3,072 tokens, perplexity was compared with mlx-lm running the
  same 4-bit weights in 32-bit floats. Ulmium was off by -0.10% with its 8-bit prompts and by
  0.00% without them, and mlx-lm by +0.12% without 8-bit prompts. The standard errors are 0.03
  to 0.08%.

### Qwen3-14B

With 16 requests of 1024 prompt tokens, Ulmium took 25.6 and 25.4 seconds in two
runs. In one run each, mlx-lm took 39.2 in its best mode, and llama.cpp 53.0.

## With a draft model

With `--draft`, a small model guesses the next tokens of a single answer, up to 4, and the large
one checks them in one step. Here Qwen3-0.6B guesses for Qwen3-14B and 32B. The numbers are tokens
per second after the first one, over 13 prompts one after the other, with answers of up to 256
tokens at temperature 0 and thinking off. All runs were on AC power, with 8-bit prompts in both
engines. Ulmium ran at commit `30d2015`, three times with 14B and twice with 32B, once each without
the draft model. The mlx-lm numbers come from an earlier session, two runs each.

| Engine | 14B | 32B |
|---|---|---|
| Ulmium | 18.5 | 8.2 |
| Ulmium, with the draft model | **40.0** | **18.1** |
| mlx-lm | 18.1 | 8.0 |
| mlx-lm, with the draft model, 2 tokens | 32.8 | not run |
| mlx-lm, with the draft model, 3 tokens | 32.6 | 15.0 |
| mlx-lm, with the draft model, at its best | 36.4 (6 tokens) | 16.6 (7 tokens) |

We tried mlx-lm with 2 to 8 tokens on 14B and 3 to 9 on 32B, the settings missing here once or
twice. Its command line uses 3 by default, and its Python function 2. How much a draft model
helps depends on the text. This is Ulmium without it, Ulmium with it, and mlx-lm with it at its
best:

| Text | 14B | 32B |
|---|---|---|
| Writing code | 18.6 / **43.9** / 38.7 | 8.2 / **19.6** / 19.1 |
| Explanation | 18.7 / **35.7** / 32.6 | 8.2 / **14.9** / 12.2 |
| Story | 18.6 / **31.3** / 25.7 | 8.2 / **12.2** / 9.9 |
| List | 18.5 / **31.6** / 25.6 | 8.2 / **14.3** / 12.2 |
| Translation | 18.2 / **36.4** / 30.0 | 8.0 / **19.8** / 18.4 |
| Maths | 18.5 / 48.8 / **57.2** | 8.2 / 25.5 / **31.3** |
| Changing given code | 18.2 / **66.7** / 63.9 | 8.1 / 29.4 / **33.7** |
| Summary | 18.1 / 35.8 / **35.9** | 8.0 / **18.3** / 16.7 |

- **Where mlx-lm is faster.** Where nearly all guesses are right, more of them at a time are
  better. Ulmium stops at 4 by default, because its steps of more than 6 tokens round
  differently, which can change an answer, and those of 6 take the large models longer.
- **Same answers.** All 13 answers of both models were the same with and without the draft model.
  In mlx-lm at its best setting, 5 of 13 were.
- **Smaller models.** With Qwen3-4B, 4 guesses gave 104.7 tokens per second, 3 gave 105.7 and none
  63.5, two runs each. All answers were the same.
- **Several requests.** Ulmium guesses only while one request runs. Eight requests with 128 + 128
  tokens to Qwen3-14B took as long with the draft model loaded as without.
- **Memory.** The draft model added about 1 GB with 14B and 0.6 GB with 32B in earlier runs, which
  had room for 2,048 tokens per request. By default there is room for 8,192. With 32B and the
  draft model, a Mac with 32 GB lowers that to 7,680, and Ulmium says so when it starts.

### More guesses at a time

With `--guesses 7`, the draft model goes on while it is sure of its guesses, up to 7, and up to 7
tokens are guessed where the text repeats itself. Two runs each with commit `5629370`, in turns
with 3 guesses, which was the default then. With `30d2015`, 7 guesses gave 42.4 and 42.1 over all
prompts on 14B, against 40.0 with 4, and 6 of 13 answers were the same. mlx-lm's numbers are those from above, at its best setting.

| Text | 14B: 3 guesses / 7 / mlx-lm | 32B: 3 guesses / 7 / mlx-lm |
|---|---|---|
| Writing code | 42.4 / **46.8** / 38.7 | 19.8 / **22.1** / 19.1 |
| Explanation | **35.5** / 35.0 / 32.6 | **14.8** / 14.7 / 12.2 |
| Story | 29.4 / **30.0** / 25.7 | **12.0** / 11.7 / 9.9 |
| List | **31.7** / 30.4 / 25.6 | 14.0 / **14.1** / 12.2 |
| Translation | **37.7** / **37.7** / 30.0 | **19.9** / 18.5 / 18.4 |
| Maths | 43.6 / **57.9** / 57.2 | 22.8 / 28.8 / **31.3** |
| Changing given code | 53.5 / **92.3** / 63.9 | 24.8 / **37.8** / 33.7 |
| Summary | 35.4 / **41.7** / 35.9 | 16.9 / **18.0** / 16.7 |
| All 13 prompts | 38.0 / **41.9** / 36.4 | 17.3 / **18.8** / 16.6 |

It is off by default because it changes answers. Only 4 of 13 with 14B and 5 of 13 with 32B were
the same as without a draft model. Where they first differed, the two best tokens were always
nearly tied, at most 0.25 apart in the logits. We read all nine changed answers of 14B and found
no wrong code or maths, but two small slips of fact in the explanations. That is too little text
to say whether the quality differs.

## With a trained guesser

`--draft` also takes a DFlash 2 guesser, which was trained for one large model and reads what that
model makes of the text. Here `incoai/Qwen3.8-27B-DFlash2` guesses 7 tokens at a time for
Qwen3.8-27B, with the same 13 prompts as above, at temperature 0 and on AC power. The other tools
used the same files. "Same answers" compares each tool with its own answers without guessing.

| Engine | Tokens per second | Same answers |
|---|---|---|
| Ulmium | 9.7 | |
| Ulmium, 7 guesses (default) | **28.5** | **13 of 13** |
| mlx-lm | 9.8 | |
| mlx-dspark, 7 guesses (default) | 27.6 | 8 of 13 |
| dflash, 7 guesses (default) | 24.0 | 6 of 13 |

Ulmium and mlx-dspark ran three times each with guesses, in turns, on 28 December 2026: 28.6, 28.5
and 28.4 against 27.6 every time. The rows without guesses are one run each. dflash ran twice the
night before. A later single run of Ulmium gave 28.1. These are the averages of Ulmium and
mlx-dspark, both with the guesser. Without it, all texts run at about the same speed:

| Text | Tokens per second |
|---|---|
| Writing code | **32.4** / 31.6 |
| Explanation | **26.8** / 25.2 |
| Story | **19.4** / 16.9 |
| List | 19.7 / **20.3** |
| Translation | **20.0** / 19.4 |
| Maths | **44.3** / 43.7 |
| Changing given code | **55.4** / 54.8 |
| Summary | 26.1 / **26.5** |

- **Close to even.** Overall the lead is about 3%. It comes from stories, explanations,
  translations and code. Maths and changing given code are about 1% ahead, and lists and summaries
  1 to 3% behind. The two tools' answers differ in about half of the prompts, so a part of each
  difference is a different text. That matters most for the story, which is a single prompt.
- **Changed answers.** Where the other tools' answers first differed, the two words were nearly
  tied, so this is rounding and not a fault. Ulmium's steps of up to 8 tokens of this model add up
  integers, so they round exactly like single ones.
- **Accuracy.** That is as good as the rounding before it. Over nine texts of 3,072 tokens, the
  perplexity is 0.06% above that of a run in 32 bits with the same weights, and was 0.05% above it
  before, with a standard error of 0.03%.
- **Fewer guesses.** In an earlier session, 4, 5 and 6 guesses gave 23.5, 25.1 and 26.5 tokens per
  second and 7 gave 27.4, two runs each. They still included guesses from repeated text, which
  Ulmium now leaves to the trained guesser, because it is right more often.
- **Time per step.** On the GPU, a step of 1 token takes 101 ms, one of 4 takes 115 and one of 8
  takes 117. The guesser takes another 13.
- **Memory.** At its peak, Ulmium took 21.7 GB with the guesser and 21.0 without, with room for
  2,048 tokens per request. mlx-dspark took 23.7 GB, mlx-lm 16.4 and dflash 21.0.
- **Versions.** mlx-dspark 0.21.4 and dflash 0.1.1, called from Python with MLX 0.32.5, and
  mlx-lm 0.32.2.

## Images and videos

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/images-and-videos-dark.svg">
  <img alt="Seconds to make an image of 1024 x 1024 or 4 seconds of video with sound. FLUX.2 klein 4B: Ulmium 6.6, MLX 10.7. Z-Image-Turbo: 22.5, 29.4. LTX-2.3: 51.1, 83.4." src="charts/images-and-videos-light.svg">
</picture>

Seconds for one image or video, lower is better, measured on 27 December 2026 with Ulmium at
commit `fe62b9b`. The MLX programs are mflux 0.25.0 for images and ltx-2-mlx 0.19.1 (`09df30a`) for
videos, both with MLX 0.33.0 and in the fastest mode we found.

| Model | Size | Steps | Ulmium | MLX | MLX's time / Ulmium's |
|---|---|---|---|---|---|
| FLUX.2 klein 4B | 512 x 512 | 4 | **1.99** | 3.09 | 1.55 |
| | 1024 x 1024 | 4 | **6.55** | 10.65 | 1.63 |
| Z-Image-Turbo | 512 x 512 | 9 | **5.14** | 5.54 | 1.08 |
| | 1024 x 1024 | 9 | **22.5** | 29.4 | 1.31 |
| LTX-2.3, distilled | 768 x 512, 97 frames, with sound | 8 + 3 | **51.1** | 83.4 | 1.63 |

The parts of the video:

| Part | Ulmium | MLX |
|---|---|---|
| Reading the prompt with Gemma 3 12B, and loading the model | 9.5 | 8.8 |
| 8 steps at half the size | **14.3** | 23.2 |
| Making it larger | **0.5** | 1.3 |
| 3 steps at the full size | **22.2** | 34.7 |
| Turning the result into frames and sound | **4.9** | 16.0 |

- **Runs.** The numbers are medians. For images, each has 6 to 9 images from three or four
  processes, with 10 seconds of rest after each image and 45 after each process. The model was
  loaded, and the first image of a process did not count. Each image had a new prompt. For videos
  there were three runs of Ulmium and four of MLX, each in a new process, with loading included, as
  the parts of the model take turns in memory. Some of MLX's runs were made up to two hours before
  Ulmium's, with the same settings and rests.
- **MLX's modes.** We tried MLX with and without `MLX_ENABLE_INT8_QMM=1`, with bfloat16 and float16,
  and for videos also with float32. The 8-bit option with bfloat16 was the fastest every time. mflux
  0.25.0 asks for an older MLX that does not have the option, so we gave it a newer one. As it
  installs itself, it took 15 to 18 seconds for FLUX.2 and 39 to 41 for Z-Image-Turbo at 1024 x 1024.
  ltx-2-mlx took 126 seconds at its default settings.
- **8-bit activations.** Ulmium uses them by default, like MLX with that option. With `--no-int8` it
  took 9.6 seconds for FLUX.2, 37 for Z-Image-Turbo and 77 for the video, so Z-Image-Turbo is then
  slower than MLX with 8-bit activations.
- **Weights.** Both sides had the same 8-bit files for FLUX.2 and LTX-2.3. The files of
  Z-Image-Turbo have 32 bits, and both rounded them to 8 bits while they loaded.
- **Exactness.** We gave both the same noise. For FLUX.2, the image of Ulmium was closer to that of
  mflux with 32-bit floats (33 dB) than the image of mflux with bfloat16 and
  without the 8-bit option was (27 dB). For
  Z-Image-Turbo, the first step differed by 12% from one with 32-bit floats, and by 13% with mflux
  and 8-bit activations. For LTX-2.3, one step of the video differed by 1.8% from MLX with 32-bit
  floats. There MLX's 8-bit option was more exact, with 0.6%.
- **Left out.** Neither side's time for a video has the writing of the MP4 file in it. macOS's
  encoder does that for Ulmium, and ffmpeg for ltx-2-mlx.
- **Memory.** For the video, Ulmium's memory reached 27 GB, which is close to the limit of 32 GB.

```sh
ulmium image mflux-community/flux2-klein-4b-mflux-q8 "$PROMPT" --size 1024x1024
ulmium image Tongyi-MAI/Z-Image-Turbo "$PROMPT" --size 1024x1024
ulmium video dgrauet/ltx-2.3-mlx-q8 "$PROMPT" --size 768x512 --frames 97
```

These commands also load the model. For images, the runs above called `ImageModel.generate` and
mflux's `generate_image` from Python instead. The videos of MLX came from
`DistilledPipeline.generate_two_stage`, with `LTX2_COMPUTE_DTYPE=bfloat16`.

## 8-bit prompts

In steps of more than 32 tokens, Ulmium rounds the activations of 4-bit models to 8 bits,
because the neural accelerators multiply 8-bit integers faster. `--no-int8` turns it off.

| Model | Batch | Prompt | Prefill, 16-bit | Prefill, 8-bit | Change | Total, 16-bit | Total, 8-bit |
|---|---|---|---|---|---|---|---|
| 0.6B | 1 | 128 | 14427 | 17777 | +23% | 0.37 | 0.37 |
| 0.6B | 1 | 1024 | 16281 | 23359 | +43% | 0.48 | 0.47 |
| 0.6B | 8 | 128 | 18016 | 27099 | +50% | 0.56 | 0.54 |
| 0.6B | 8 | 1024 | 14318 | 19417 | +36% | 1.72 | 1.57 |
| 0.6B | 16 | 128 | 16239 | 23278 | +43% | 0.78 | 0.75 |
| 0.6B | 16 | 1024 | 13095 | 17237 | +32% | 3.07 | 2.77 |
| 4B | 1 | 128 | 2264 | 3296 | +46% | 2.07 | 2.05 |
| 4B | 1 | 1024 | 2278 | 3782 | +66% | 2.57 | 2.39 |
| 4B | 8 | 128 | 2355 | 3991 | +69% | 2.66 | 2.49 |
| 4B | 8 | 1024 | 2236 | 3589 | +61% | 6.71 | 5.33 |
| 4B | 16 | 128 | 2271 | 3754 | +65% | 3.39 | 3.04 |
| 4B | 16 | 1024 | 2186 | 3476 | +59% | 11.44 | 8.65 |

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
- **Larger models.** Ulmium and mlx-lm used `mlx-community/gemma-4-26b-a4b-it-4bit`,
  `Qwen3.6-35B-A3B-4bit` and `Qwen3.8-27B-4bit`. llama.cpp used Q4_0 files of Gemma 4 and
  Qwen3.8-27B, and `UD-Q4_K_S` for Qwen3.6-35B-A3B, which has no Q4_0. The Qwen files are from
  `unsloth`. The 4-bit formats differ, so llama.cpp doesn't run identical weights.
  gpt-oss, Mistral, Qwen2.5, Llama and Qwen4 used `gpt-oss-20b-MXFP4-Q8`,
  `Mistral-7B-Instruct-v0.3-4bit`, `Qwen2.5-Coder-7B-Instruct-4bit`, `Qwen2.5-0.5B-Instruct-4bit`,
  `Llama-3.2-1B-Instruct-4bit` and `Qwen4-35B-A3B-4bit-text` from `mlx-community`.
  With all of these models, Gemma 3 included, Ulmium ran with `--max-seqs 16
  --max-context 2048`.
- **vLLM.** `--max-num-batched-tokens 1024` gave the best total time of 1024, 2048 and 4096
  with the 4B model and 8 prompts of 1500 tokens. `VLLM_METAL_COMPILED_MLP=1` made no
  difference, so it stayed off. Each number is the median of four runs with several requests, or six with
  one, in two rounds with the order of the servers swapped. Each server was warmed up first.
  The rows with several requests ran at commit `4e876b7`, before the last change to attention.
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

# A stream of requests, 16 at a time
ulmium serve $MODEL
MLX_ENABLE_INT8_QMM=1 mlx_lm.server --model $MODEL --prompt-cache-size 1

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
  The vLLM comparison ran on a warm chip. The others were not tested warm.
- **Caches.** Ulmium reuses work for texts that start the same way. Every embedding
  measurement used a fresh server and new texts, so this did not help it here. In the vLLM
  comparison every prompt was new, and Ulmium reported no cached tokens in any response.
- **Prompts** for text generation are random tokens, and each engine's own benchmark tool
  makes them. The tools also split prefill and decode at slightly different points, so the
  total is the safest number to compare.
- This is one chip and a few models. Other Macs can give a different order.
