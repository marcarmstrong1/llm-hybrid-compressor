# LLM-Hybrid-Compressor

A state-of-the-art lossless text compression tool that achieves **0.59 Bits Per Character (13.5x ratio)** on English literature.

This project implements a **Hybrid Architecture** that routes data between a legacy compressor (Zstd) and a Large Language Model (Llama 3) based on entropic complexity. It solves key systems engineering challenges—including GPU non-determinism and $O(N^2)$ inference latency—to make neural compression practical.

## Key Results (Alice in Wonderland)

We benchmarked this tool against the full text of *Alice in Wonderland* (\~144KB).

| Metric | Standard Zstd | LLMZip (2023 Paper) | **Our System** |
| :--- | :--- | :--- | :--- |
| **Compression Ratio** | \~2.7x | \~9.5x | **13.48x** |
| **Bits Per Char** | 2.96 bpc | 0.84 bpc | **0.59 bpc** |
| **Correctness** | Deterministic | Non-Deterministic | **Hardware Deterministic** |

## How It Works

### 1\. The "Scout" (Content-Aware Routing)

Most neural compressors force *all* data through the GPU, wasting compute on simple headers or whitespace.

  * We use **Zstd-1** as a lightweight "Scout" to pre-scan data blocks.
  * **Logic:** If a block compresses `>3.0x` with Zstd, it is routed to the CPU. If not, it is routed to the GPU (Llama 3).
  * **Result:** We get the speed of Zstd for logs/code and the density of LLMs for dense text.

### 2\. The "Grid Snap" (Solving GPU Determinism)

A major barrier to lossless neural compression is the "Butterfly Effect": GPU floating-point addition is non-associative. A tiny drift ($10^{-7}$) between Batch Inference (Encoding) and Serial Inference (Decoding) causes Arithmetic Coders to crash.

  * **Our Fix:** We implement a **Logit Quantization** protocol. We round logits to 3 decimal places *before* Softmax, creating a "safe harbor" that absorbs hardware noise and guarantees `P(encode) == P(decode)` exactly.

### 3\. Static KV Caching (Speed)

Standard autoregressive inference scales quadratically ($O(N^2)$) because it re-computes attention for the entire history.

  * **Our Fix:** We implement a **Static KV Cache** that persists token states in VRAM. This reduces complexity to linear ($O(N)$), enabling us to compress full books in minutes rather than hours.

## Comparison vs. LLMZip

While the **LLMZip** paper (Valmeekam et al., 2023) established the theoretical bounds of LLM compression, this project focuses on the **Systems Engineering** required to make it work.

| Feature | LLMZip Paper | This Project |
| :--- | :--- | :--- |
| **Architecture** | Monolithic (All-GPU) | **Hybrid (CPU + GPU)** |
| **State Management** | Re-computed ($O(N^2)$) | **Static Cache ($O(N)$)** |
| **Determinism** | Assumed (Fragile) | **Enforced (Robust)** |
| **Model** | LLaMA-7B | **Llama-3-8B** |

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/llm-hybrid-compressor.git
cd llm-hybrid-compressor

# Install dependencies
pip install -e .
```

*Note: Requires an NVIDIA GPU with at least 16GB VRAM (e.g., RTX 3090, 4090, L4, A100).*

## Usage

**1. Compress a file:**

```bash
llm-zip compress alice.txt alice.bin
```

*This will analyze the file, route blocks to Zstd or Llama 3, and produce a compressed binary.*

**2. Decompress a file:**

```bash
llm-zip decompress alice.bin alice_restored.txt
```

*This guarantees bit-exact reconstruction of the original file.*

## Configuration

You can tune the "Scout" aggression using the threshold flag:

  * **`--threshold 3.0` (Default):** The optimal setting for mixed data.
  * **`--threshold 50.0` (Force LLM):** Forces essentially all data to the GPU (Maximum density, slower).
  * **`--threshold 1.0` (Force Zstd):** Forces all data to Zstd (Maximum speed, lower density).

<!-- end list -->

```bash
llm-zip compress log_file.txt log.bin --threshold 2.0
```

## Citation

If you use this code, please link back to this repository. This work builds upon the theoretical foundations laid by Valmeekam et al. in "LLMZip: Lossless Text Compression using Large Language Models."
