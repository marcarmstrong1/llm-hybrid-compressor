import argparse
import sys
import time
import os
from .core import OptimizedLLMCompressor
from .hybrid import HybridCompressor

def main():
    parser = argparse.ArgumentParser(description="LLM-Hybrid-Compressor CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Compress Command
    comp_parser = subparsers.add_parser("compress", help="Compress a text file")
    comp_parser.add_argument("input_file", help="Path to input text file")
    comp_parser.add_argument("output_file", help="Path to save compressed binary")
    comp_parser.add_argument("--threshold", type=float, default=3.0, help="Zstd/LLM ratio threshold (default: 3.0)")

    # Decompress Command
    decomp_parser = subparsers.add_parser("decompress", help="Decompress a binary file")
    decomp_parser.add_argument("input_file", help="Path to compressed binary")
    decomp_parser.add_argument("output_file", help="Path to save restored text")

    args = parser.parse_args()

    if not os.path.exists(args.input_file):
        print(f"Error: File {args.input_file} not found.")
        sys.exit(1)

    # Initialize Engine
    try:
        engine = OptimizedLLMCompressor()
        hybrid = HybridCompressor(engine, threshold=args.threshold if 'threshold' in args else 3.0)
    except Exception as e:
        print(f"Failed to initialize model: {e}")
        sys.exit(1)

    if args.command == "compress":
        with open(args.input_file, 'r', encoding='utf-8') as f:
            text = f.read()
        
        print(f"Original Size: {len(text):,} bytes")
        t0 = time.time()
        compressed, stats = hybrid.compress(text)
        t1 = time.time()
        
        with open(args.output_file, 'wb') as f:
            f.write(compressed)
            
        print(f"\nStats: {stats}")
        print(f"Compressed Size: {len(compressed):,} bytes")
        print(f"Ratio: {len(text)/len(compressed):.2f}x")
        print(f"Time: {t1-t0:.2f}s")

    elif args.command == "decompress":
        with open(args.input_file, 'rb') as f:
            data = f.read()
            
        t0 = time.time()
        text = hybrid.decompress(data)
        t1 = time.time()
        
        with open(args.output_file, 'w', encoding='utf-8') as f:
            f.write(text)
            
        print(f"\nDecompression complete. Time: {t1-t0:.2f}s")

if __name__ == "__main__":
    main()
