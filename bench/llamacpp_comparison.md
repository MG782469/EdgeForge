# EdgeForge vs llama.cpp: TinyLlama-1.1B-Chat-v1.0 on one laptop

```
date        : 2026-10-31T22:40:44+00:00
cpu         : AMD Ryzen 5 7530U with Radeon Graphics
threads     : 6
llama.cpp   : ddf48f85c
edgeforge   : EdgeForge 0.8.0 (stage 8) (bf9bd32)
text        : ~/edgeforge-data/compare-20261031-2240/wikitext-2-raw/wiki.test.raw (8 chunks x 512 tokens)
```

## Decode speed

6 threads; 32 decode steps after a 23-token context (llama-bench `tg32 @ d23`, EdgeForge `bench-decode`); mean ± standard deviation of 5 runs. Weight GB/s = weights read per token × tok/s.

| engine | weights | file | read / token | decode tok/s | weight GB/s | peak RSS |
|---|---|---|---|---|---|---|
| llama.cpp | BF16 GGUF (156 BF16, 45 F32 tensors; output BF16) | 2099.1 MiB | 1973.4 MiB | 9.35 ± 0.07 | 19.35 | 2127 MiB |
| llama.cpp | llama-quantize Q4_0 (155 Q4_0, 45 F32, 1 Q6_K tensors; output Q6_K) | 607.2 MiB | 571.4 MiB | 31.46 ± 1.42 | 18.85 | 1148 MiB |
| EdgeForge | BF16 safetensors | 2098.2 MiB | 1976.3 MiB | 9.28 ± 0.03 | 19.22 | 1999 MiB |
| EdgeForge | efq, policy tinyllama-1.1b-chat-v1.0: 148 Q4_0 + 7 Q8_0 matrices, embedding BF16 | 713.0 MiB | 588.0 MiB | 26.39 ± 0.58 | 16.27 | 602 MiB |

Prompt processing is not compared: llama.cpp batches the prompt (matrix-matrix), EdgeForge processes it one token at a time (matrix-vector).

## Quality: 8 chunks × 512 tokens of wiki.test.raw, llama-perplexity scheme

Each engine's quantized model is compared with its own BF16 model on the same scored positions (second half of each chunk).

```
token ids, 8 chunks x 512: identical 4095/4096; first difference at token 1
```

| engine | BF16 PPL | quantized PPL | PPL ratio | mean KL vs own BF16 | top-1 same as own BF16 |
|---|---|---|---|---|---|
| llama.cpp (Q4_0) | 9.141 | 9.385 | 1.0267 | 0.0413 | 90.0% |
| EdgeForge (.efq) | 9.136 | 9.402 | 1.0291 | 0.0375 | 90.5% (1846/2040) |

BF16 cross-check (two independent engines, same token ids and positions): perplexity 9.141 (llama.cpp) vs 9.136 (EdgeForge), -0.055%.

EdgeForge eval-quant verdict on this text (Stage 6 targets): PASS (5 passed, 0 failed)

Raw logs: llama-bench-*.log, ef-bench-*.log, ppl-*.log, ef-eval.log, token-check.txt.
