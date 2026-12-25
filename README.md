<div align="center">

# EdgeForge

**Run a 1.1-billion-parameter chat model on an ordinary laptop CPU. No GPU, no cloud, no ML libraries.**

A 4-bit LLM inference engine for TinyLlama-1.1B, written from scratch in C++20.

![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20WSL2-555)
![Runtime ML libraries](https://img.shields.io/badge/runtime%20ML%20libraries-none-2ea44f)

[Setup](#setup) · [Usage](#usage) · [Results](#results) · [How it works](#how-it-works) · [Troubleshooting](#troubleshooting)

<img src="docs/images/studio.png" alt="EdgeForge Studio: a prompt and its streamed answer on the left, live CPU and engine-thread load on the right" width="92%">

<sub>EdgeForge Studio, the optional browser UI. Screen capture was using the same CPU, so the live speed shown is below the benchmarks.</sub>

</div>

## At a glance

Measured on a Ryzen 5 7530U laptop (6 cores, WSL2) with 6 threads:

| | Original model (BF16) | EdgeForge 4-bit | Change |
|---|---|---|---|
| Model file | 2.05 GiB | **713 MiB** | 2.9× smaller |
| Decode speed | 9.28 tok/s | **26.39 tok/s** | 2.8× faster |
| Peak memory | 1999 MiB | **602 MiB** | 3.3× less |
| Perplexity (lower is better) | 9.136 | 9.402 | +2.9% |

Everything between the model file and the reply is implemented here: safetensors loader, tokenizer, quantizer,
AVX2 kernels, thread pool, KV cache, sampler and chat. The engine uses only the C++ standard library and OS APIs.

## Setup

**You need**
- Linux, or Windows with WSL2, on an x86-64 CPU. AVX2 is strongly recommended; without it the engine falls
  back to slower scalar code.
- About 3 GB of free disk space: a 2.2 GB download plus the 713 MiB file you create from it.
- A C++20 compiler and CMake 3.20 or newer (installed in step 1).

> **On Windows:** run `wsl --install -d Ubuntu` in PowerShell as administrator, restart if asked, open
> **Ubuntu**, and run every command below there. Keep the files in your Linux home folder (`~`), because
> reading the model through `/mnt/c` is slow.

### 1. Install the tools

```bash
sudo apt update
sudo apt install -y git curl build-essential cmake ninja-build
```

### 2. Build

```bash
git clone https://github.com/MG782469/EdgeForge.git ~/EdgeForge
cd ~/EdgeForge
cmake -S . -B ~/ef-build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build ~/ef-build
```

Check the build. This does not need the model and should end with `100% tests passed`:

```bash
ctest --test-dir ~/ef-build --output-on-failure
```

### 3. Download TinyLlama (2.2 GB)

No Hugging Face account is needed.

```bash
mkdir -p ~/edgeforge-data/tinyllama
cd ~/edgeforge-data/tinyllama
for f in config.json tokenizer.json model.safetensors; do
  curl -fL -o "$f" "https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0/resolve/main/$f"
done
echo "6e6001da2106d4757498752a021df6c2bdc332c650aae4bae6b0c004dcf14933  model.safetensors" | sha256sum -c
```

The last line must print `model.safetensors: OK`.

### 4. Create the 4-bit model

```bash
cd ~/EdgeForge
bash tools/quantize_tinyllama.sh ~/edgeforge-data/tinyllama ~/edgeforge-data/tinyllama-q4.efq
```

This compresses the weights and then verifies the result. It took 17 seconds on the test laptop and must print
`RESULT: PASS`.

### 5. Chat

```bash
~/ef-build/edgeforge chat --qmodel ~/edgeforge-data/tinyllama-q4.efq --tokenizer-dir ~/edgeforge-data/tinyllama
```

Type a message and press Enter. `/reset` clears the conversation and `/exit` quits. From now on, this is the
only command you need.

## Usage

The examples use these shortcuts. Set them once per terminal, and run from `~/EdgeForge`:

```bash
EF=~/ef-build/edgeforge
M=~/edgeforge-data/tinyllama
Q=~/edgeforge-data/tinyllama-q4.efq
```

| I want to... | Command |
|---|---|
| Ask one question | `$EF chat --qmodel $Q --tokenizer-dir $M --prompt "What is the capital of France?"` |
| Get more varied replies | `$EF chat --qmodel $Q --tokenizer-dir $M --temp 0.7 --top-p 0.9` |
| Set the system prompt | `$EF chat --qmodel $Q --tokenizer-dir $M --system "Answer in one sentence."` |
| Run the original, uncompressed model | `$EF chat --model-dir $M` |
| Measure speed on my machine | `$EF bench-decode --qmodel $Q` |
| See where the time goes | `$EF profile --qmodel $Q` |
| Run the guided demo | `bash tools/demo.sh $M $Q` |
| See every command and option | `$EF --help` |

Replies are deterministic by default. `--threads N` sets the thread count (default: one per physical core).

### Browser UI (optional)

EdgeForge Studio streams replies and shows what each engine thread is doing. It needs Node.js 18 or newer and
no `npm install`:

```bash
sudo apt install -y nodejs
bash studio/run.sh
```

Open <http://localhost:8790>. More in the [Studio guide](studio/README.md).

## Results

### Compared with llama.cpp

Same laptop, same source weights, 6 threads, mean of 5 runs:

| 4-bit engine | Decode speed | Peak memory | Model file | Perplexity vs its own BF16 |
|---|---|---|---|---|
| llama.cpp (Q4_0) | **31.46 ± 1.42 tok/s** | 1148 MiB | **607 MiB** | +2.7% |
| EdgeForge | 26.39 ± 0.58 tok/s | **602 MiB** | 713 MiB | +2.9% |

llama.cpp is faster. EdgeForge reaches 84% of its decode speed with about half the peak memory and similar
quality. The two use different 4-bit recipes, so this compares complete engines, not just kernels. Prompt
processing is not compared: llama.cpp batches the prompt, while EdgeForge reads it one token at a time.

As a correctness check, both engines ran the uncompressed model on the same text and their perplexities differ
by only 0.055%.

### Where the speed comes from

| Kernels | Threads | Decode speed | Speed-up |
|---|---|---|---|
| Scalar | 1 | 5.33 tok/s | 1.00× |
| AVX2 | 1 | 10.48 tok/s | 1.97× |
| AVX2 | 4 | 20.41 tok/s | 3.83× |
| AVX2 | 6 | **21.92 tok/s** | **4.12×** |
| AVX2 | 12 (SMT) | 19.36 tok/s | 3.64× |

This is a separate run from the table above. Laptop speed varies with power and temperature: 6-thread results
in the recorded benchmarks range from about 20 to 27.5 tok/s, and short chats on a warm or busy laptop can be slower.

Raw data: [llama.cpp comparison](bench/llamacpp_comparison.md) · [full benchmark report](bench/report_DESKTOP-IH5KR28.md)

## How it works

```mermaid
flowchart LR
    A["TinyLlama weights<br/>BF16, 2.05 GiB"] --> B["Quantizer<br/>and verifier"]
    B --> C[".efq file<br/>4-bit, 713 MiB"]
    P["Your message"] --> T["Tokenizer"]
    T --> E["22 transformer layers<br/>AVX2 + threads + KV cache"]
    C -->|memory-mapped| E
    E --> S["Sampler"]
    S --> R["Streamed reply"]
```

**The key idea:** producing each token means reading almost every weight from memory, so memory traffic matters
more than arithmetic. Storing weights in 4 bits cuts the data read per token from 1.93 GiB to 588 MiB.

- **Mixed precision, chosen by measurement.** 148 layer matrices use 4 bits. Six that failed the error limits at
  4 bits, plus the output layer, use 8 bits.
- **No unpacking step.** The file is memory-mapped, and the kernels compute directly on the packed weights.
- **Reproducible output.** For a given kernel, results are bit-identical at any thread count.

### How it is checked

| Check | Result |
|---|---|
| Tokenizer vs Hugging Face | 122/122 strings identical |
| Uncompressed engine vs Hugging Face chat replies | 28/28 identical |
| 4-bit file verification | 12/12 checks passed |
| 4-bit quality targets, set before the first real run | 5/5 met |

PyTorch is used only offline, to create reference data in `tests/golden`. It is never part of the engine.

## Limitations

- Only TinyLlama-1.1B-Chat has been tested, from a single `model.safetensors` file.
- It is a small model: it can ramble or state wrong facts. Do not rely on its answers.
- Long prompts are slow to start, because they are processed one token at a time.
- Tested on Linux under WSL2. The native Windows (MSVC) build is untested.

## Troubleshooting

| Problem | Fix |
|---|---|
| `edgeforge binary not found` | The scripts expect `~/ef-build/edgeforge`. If you built elsewhere, put `EF_BIN=/path/to/edgeforge` before the command. |
| CMake cannot find Ninja | Run `sudo apt install -y ninja-build`, or delete `~/ef-build` and configure again without `-G Ninja`. |
| `sha256sum` prints `FAILED` | The download is incomplete. Run step 3 again. |
| `Illegal instruction` | The binary was built for another CPU. Delete `~/ef-build` and build on this machine. |
| Much slower than the numbers above | Plug the laptop in, choose the *Best performance* power mode, close other apps, and check that `$EF sysinfo` lists AVX2. |
| Windows browser cannot open Studio | Start it with `HOST=0.0.0.0 bash studio/run.sh`. This also exposes it on WSL's network. |

## Project layout

| Path | Contents |
|---|---|
| `src/`, `include/ef/` | The engine and its command-line tool |
| `tests/` | Unit tests and PyTorch reference data |
| `tools/` | Quantize, benchmark, compare and demo scripts |
| `studio/` | Browser UI |
| `bench/` | Recorded measurements |
| `docs/` | [Architecture](docs/architecture.md) · [Development log](docs/development-log.md) · [Reference data format](docs/golden_format.md) |

The development log explains each stage, the quantization policy, the full test method, and how to regenerate the
reference data.

## Credits

- [TinyLlama](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) by the TinyLlama team (Apache-2.0).
  Its tokenizer files are included in `tests/fixtures`; the weights are downloaded separately.
- [llama.cpp](https://github.com/ggml-org/llama.cpp), whose Q4_0 format inspired the block layout used here, and
  which serves as the comparison baseline.

Built for BIOS V2, "Your Own Inference Engine" track.
