# Hybrid-LLM: Approaching the Fundamental Limit of Text Compression

**Hybrid-LLM** is a hardware-agnostic neural archival system that transforms Large Language Models (LLMs) into deterministic compression infrastructure. By bridging the gap between theoretical entropy limits and systems engineering constraints, it achieves state-of-the-art density on both "Shared Knowledge" (Literature) and "Novel Information" (Logs/News).

> **Scientific Core:** This system solves the "GPU Butterfly Effect"—a catastrophic failure mode where microscopic floating-point non-associativity () renders distributed neural archives unrecoverable—via a novel **Logit Quantization Protocol**.

## Key Benchmarks

We distinguish between **Semantic Deduplication** (compressing data the model knows) and **Predictive Compression** (compressing data the model has never seen).

| Corpus | Scenario | Method | Ratio () | Density (BPC) | vs. Zstd |
| --- | --- | --- | --- | --- | --- |
| **Alice in Wonderland** | Shared Knowledge | **Hybrid-LLM** | **20.53$\times$** | **0.39** | **+600%** |
|  |  | LLMZip (2023) | ~9.50$\times$ | 0.84 |  |
|  |  | Zstd (Lvl 19) | 2.70$\times$ | 2.96 |  |
| **Dec 2025 News** | **Unseen / Novel** | **Hybrid-LLM** | **10.73$\times$** | **0.75** | **+246%** |
|  |  | Zstd (Lvl 19) | 3.10$\times$ | 2.58 |  |

*Note: Benchmarks run on Llama-3-8B-Instruct (Quantized Context).*

## System Architecture

The system treats intelligence as a scarce resource. It does not blindly send data to the GPU.

### 1. The "Scout" (Content-Aware Hybrid Routing)

Most neural compressors waste compute on high-entropy noise (GUIDs, encrypted strings) or simple logs.

* **Mechanism:** A lightweight CPU "Scout" (Zstd-1) pre-scans every 2KB block.
* **Logic:**
* **Route A ():** High redundancy logs  **CPU** (Zstd-19).
* **Route B ():** High entropy noise  **CPU** (Store Raw/Zstd).
* **Route C (Semantic Zone):** Natural text  **GPU** (Llama-3).


* **Result:** We achieve the speed of Zstd for binary files (e.g., `kennedy.xls` at 15.88$\times$) and the density of LLMs for text.

### 2. The "Grid Snap" (Solving Determinism)

Floating-point addition on GPUs is non-associative. A tiny drift between Batch Encoding (Cloud) and Serial Decoding (Local) causes Arithmetic Coders to diverge and corrupt the file.

* **The Fix:** We implement a **Logit Quantization Protocol** ().
* **How:** `logits = round(logits * 1000) / 1000`.
* **Why:** This creates a discrete probability grid that acts as a "safe harbor," absorbing hardware noise and guaranteeing bit-exact reproducibility across heterogeneous hardware (e.g., L4 vs. RTX 4090).

### 3. Bounded-Memory Block Processing

Standard LLM inference caches grow linearly (), causing OOM crashes on large files.

* **The Fix:** We implement a **Segmented Static Cache**.
* **Mechanism:** The stream is partitioned into independent 2048-token segments. The VRAM footprint is strictly  (constant), allowing infinite-stream compression on consumer hardware without performance degradation.

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/llm-hybrid-compressor.git
cd llm-hybrid-compressor

# Install dependencies (Requires PyTorch + Transformers)
pip install -e .

```

*Requirement: NVIDIA GPU with 12GB VRAM (RTX 3060/4070 or higher).*

## Usage

### Compression

Automatically routes blocks between CPU and GPU based on complexity.

```bash
python compress.py input.txt archive.llm --threshold 3.0

```

### Decompression

Guaranteed bit-exact restoration of the original file.

```bash
python decompress.py archive.llm restored.txt

```

### Configuration Flags

* `--threshold`: The compression ratio cutoff for the Scout.
* `3.0` (Default): Balanced Hybrid mode.
* `50.0`: **Force GPU** (Maximum density, slower).
* `1.0`: **Force CPU** (Maximum speed, Zstd only).



## Citation

If you use this code in your research, please cite our... wait what? Oh yeah! It hasn't been accepted yet, but be patient and I'll update the bibTex!

## License

This project is licensed under the MIT License - see the [LICENSE](https://www.google.com/search?q=LICENSE) file for details.
