import struct
import zstd
from tqdm import tqdm

class HybridCompressor:
    HEADER_FORMAT = '>BII' # Flag (1), Length (4), Tokens (4)
    HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
    FLAG_ZSTD = 0
    FLAG_LLM = 1

    def __init__(self, llm_compressor, threshold=3.0, scout_block_size=2048, chunk_size=2048):
        self.llm = llm_compressor
        self.threshold = threshold
        self.scout_block_size = scout_block_size 
        self.chunk_size = chunk_size

    def compress(self, text: str):
        data_bytes = text.encode('utf-8')
        final_output = bytearray()
        
        # Chunking
        blocks = [data_bytes[i:i+self.scout_block_size] for i in range(0, len(data_bytes), self.scout_block_size)]
        stats = {"zstd": 0, "llm": 0}
        
        print(f"Compressing {len(data_bytes)} bytes in {len(blocks)} blocks...")
        
        for block in tqdm(blocks, desc="Processing"):
            # 1. The Scout (Zstd-1)
            zstd_test = zstd.compress(block, 1)
            ratio = len(block) / len(zstd_test) if len(zstd_test) > 0 else 0
            
            if ratio > self.threshold:
                # Route -> Zstd (Level 19)
                compressed = zstd.compress(block, 19)
                flag = self.FLAG_ZSTD
                aux = 0
                stats["zstd"] += 1
            else:
                # Route -> LLM
                try:
                    block_str = block.decode('utf-8')
                    compressed, tokens = self.llm.compress(block_str)
                    flag = self.FLAG_LLM
                    aux = tokens
                    stats["llm"] += 1
                except UnicodeDecodeError:
                    # Fallback for binary junk
                    compressed = zstd.compress(block, 19)
                    flag = self.FLAG_ZSTD
                    aux = 0
                    stats["zstd"] += 1

            header = struct.pack(self.HEADER_FORMAT, flag, len(compressed), aux)
            final_output.extend(header)
            final_output.extend(compressed)
            
        return bytes(final_output), stats

    def decompress(self, data: bytes):
        decoded_parts = []
        offset = 0
        
        # Peek at total size for progress bar (rough estimate)
        pbar = tqdm(total=len(data), desc="Decompressing", unit="B")
        
        while offset < len(data):
            flag, length, aux = struct.unpack_from(self.HEADER_FORMAT, data, offset)
            offset += self.HEADER_SIZE
            chunk_data = data[offset : offset+length]
            offset += length
            
            if flag == self.FLAG_ZSTD:
                text = zstd.decompress(chunk_data).decode('utf-8', errors='replace')
                decoded_parts.append(text)
            elif flag == self.FLAG_LLM:
                text = self.llm.decompress(chunk_data, aux)
                decoded_parts.append(text)
            
            pbar.update(self.HEADER_SIZE + length)
            
        pbar.close()
        return "".join(decoded_parts)
