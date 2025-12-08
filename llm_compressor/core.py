import struct
import torch
import numpy as np
import constriction
from transformers import AutoTokenizer, AutoModelForCausalLM, StaticCache

class OptimizedLLMCompressor:
    def __init__(self, model_name='meta-llama/Meta-Llama-3.1-8B-Instruct', device='cuda'):
        print(f"[Init] Loading {model_name} on {device}...")
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Load Model (FP16 + SDPA for speed)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map=device,
            attn_implementation="sdpa", 
        ).eval()

        # ENABLE TORCH.COMPILE
        # We use 'default' mode which is robust. 
        print("[Init] Compiling model kernels (this may take ~60s on first run)...")
        try:
            self.model.forward = torch.compile(self.model.forward, mode="default")
            print("[Init] Compilation complete.")
        except Exception as e:
            print(f"[Warn] Compilation failed: {e}. Running in eager mode (slower).")

        self.entropy_model = constriction.stream.model.Categorical(perfect=False)

    def get_robust_probs(self, logits):
        """
        The 'Grid Snap' Protocol:
        Rounds logits to 3 decimal places to eliminate GPU non-determinism 
        (The Butterfly Effect) between Batch and Serial inference modes.
        """
        logits_f32 = logits.float()
        logits_quantized = torch.round(logits_f32 * 1000) / 1000
        probs = torch.softmax(logits_quantized, dim=-1)
        # Cast to float64 for Rust bindings
        return np.ascontiguousarray(probs.cpu().numpy().astype(np.float64))

    def compress(self, text_data: str):
        token_ids = self.tokenizer.encode(text_data, add_special_tokens=False) 
        seq_len = len(token_ids)
        if seq_len == 0: return b'', 0

        # Static Cache setup (O(N) complexity)
        past_key_values = StaticCache(
            config=self.model.config,
            max_batch_size=1,
            max_cache_len=seq_len + 32,
            device=self.device,
            dtype=torch.float16
        )
        encoder = constriction.stream.queue.RangeEncoder()
        
        first_token = token_ids[0]
        current_token_id = first_token
        
        # Serial Loop 
        with torch.no_grad():
            for i in range(seq_len - 1):
                # Critical for torch.compile memory safety
                torch.compiler.cudagraph_mark_step_begin()
                
                input_tensor = torch.tensor([[current_token_id]], device=self.device)
                cache_position = torch.tensor([i], device=self.device)
                
                outputs = self.model(
                    input_tensor, 
                    past_key_values=past_key_values, 
                    cache_position=cache_position, 
                    use_cache=True
                )
                
                probs = self.get_robust_probs(outputs.logits[0, -1, :])
                target_token = token_ids[i + 1]
                
                encoder.encode(
                    np.array([target_token], dtype=np.int32), 
                    constriction.stream.model.Categorical(probs, perfect=False)
                )
                current_token_id = target_token

        return struct.pack('>I', first_token) + encoder.get_compressed().tobytes(), seq_len

    def decompress(self, compressed_bytes: bytes, num_tokens: int):
        if num_tokens == 0: return ""

        first_token = struct.unpack('>I', compressed_bytes[:4])[0]
        compressed_payload = compressed_bytes[4:]
        
        compressed_array = np.frombuffer(compressed_payload, dtype=np.uint32).copy()
        decoder = constriction.stream.queue.RangeDecoder(compressed_array)

        past_key_values = StaticCache(
            config=self.model.config,
            max_batch_size=1,
            max_cache_len=num_tokens + 32,
            device=self.device,
            dtype=torch.float16
        )

        decoded_ids = [first_token]
        current_token_id = first_token
        
        with torch.no_grad():
            for i in range(num_tokens - 1):
                torch.compiler.cudagraph_mark_step_begin()
                
                input_tensor = torch.tensor([[current_token_id]], device=self.device)
                cache_position = torch.tensor([i], device=self.device)
                
                outputs = self.model(
                    input_tensor, 
                    past_key_values=past_key_values, 
                    cache_position=cache_position, 
                    use_cache=True
                )
                
                prob = self.get_robust_probs(outputs.logits[0, -1, :])
                
                next_token = decoder.decode(constriction.stream.model.Categorical(prob, perfect=False))
                decoded_ids.append(next_token)
                current_token_id = next_token

        return self.tokenizer.decode(decoded_ids)
