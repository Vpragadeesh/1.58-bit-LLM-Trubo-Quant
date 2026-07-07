import time
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from turboquant.config import TurboQuantConfig
from turboquant.dynamic_cache import TurboQuantDynamicCache
from model.loader import load_bitnet
from .sampler import sample_next_token


class TurboQuantPipeline:
    """End-to-end inference pipeline with TurboQuant KV cache compression.

    Loads BitNet model and uses TurboQuantDynamicCache as the model's
    past_key_values on every forward pass.  The cache intercepts every
    key/value write, compresses it with the TurboQuant pipeline
    (Hadamard rotation → PolarQuant → QJL error correction), and returns
    the dequantized tensors to the attention mechanism transparently.

    Unlike the previous implementation, TurboQuant is now active during
    the full generation loop — not just populated and ignored after prefill.
    """

    def __init__(
        self,
        model_path: str = "microsoft/bitnet-b1.58-2B-4T",
        turboquant_config: TurboQuantConfig | None = None,
        device: str = "cpu",
        verbose: bool = True,
        load_in_8bit: bool = True,
    ):
        self.config = turboquant_config or TurboQuantConfig()
        self.model, self.tokenizer = load_bitnet(
            model_path, device, verbose=verbose, load_in_8bit=load_in_8bit
        )
        self._device = device
        # Resolve actual device after device_map='auto' (layers may land on cuda)
        try:
            self._model_device = next(self.model.parameters()).device
        except StopIteration:
            self._model_device = torch.device(device)
        self._num_layers = len(self.model.model.layers)

        # Keep a reference to the active cache so callers can inspect it
        self.tq_cache: TurboQuantDynamicCache | None = None

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 50,
        top_p: float = 0.9,
    ) -> dict:
        """Generate text using TurboQuant-compressed KV cache throughout.

        The cache is created fresh per call.  During prefill the model fills
        all layers of TurboQuantDynamicCache; on each subsequent step the
        model appends only the single new token's KV to the existing
        compressed cache.

        Args:
            prompt: input text.
            max_new_tokens: maximum tokens to generate.
            temperature: sampling temperature.
            top_k: top-k filtering.
            top_p: nucleus sampling threshold.

        Returns:
            dict with keys: text, prompt, generated, tokens_generated,
                           latency_ms, memory_stats.
        """
        # Fresh compressed cache for this generation call.
        # num_layers is taken from the actual model to stay in sync.
        cfg = TurboQuantConfig(
            num_bits=self.config.num_bits,
            polar_bits=self.config.polar_bits,
            qjl_bits=self.config.qjl_bits,
            rotation_type=self.config.rotation_type,
            rotation_seed=self.config.rotation_seed,
            group_size=self.config.group_size,
            codebook_size=self.config.codebook_size,
            num_layers=self._num_layers,          # actual layer count
            head_dim=self.config.head_dim,
            num_kv_heads=self.config.num_kv_heads,
            num_attn_heads=self.config.num_attn_heads,
            hidden_dim=self.config.hidden_dim,
        )
        tq_cache = TurboQuantDynamicCache(cfg)
        self.tq_cache = tq_cache

        # Tokenize and move to model device
        inputs = self.tokenizer(prompt, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self._model_device)
        prompt_len = input_ids.shape[-1]

        start_time = time.perf_counter()

        # ------------------------------------------------------------------ #
        # PREFILL — process all prompt tokens, writing into TurboQuantCache   #
        # ------------------------------------------------------------------ #
        with torch.no_grad():
            prompt_output = self.model(
                input_ids=input_ids,
                use_cache=True,
                past_key_values=tq_cache,        # writes compressed KV
            )
        logits = prompt_output.logits[:, -1, :]
        # past_key_values is updated in-place (tq_cache); the model returns the
        # same object, but we keep our reference to be explicit.

        # ------------------------------------------------------------------ #
        # GENERATION — append one token at a time, cache grows incrementally  #
        # ------------------------------------------------------------------ #
        generated: list[int] = []

        for step in range(max_new_tokens):
            # Sample next token from last logits
            next_token = sample_next_token(
                logits[0], temperature=temperature, top_k=top_k, top_p=top_p
            )
            generated.append(next_token)

            if next_token == self.tokenizer.eos_token_id:
                break

            # Build single-token input tensor on the correct device
            next_token_tensor = torch.tensor(
                [[next_token]], dtype=input_ids.dtype, device=self._model_device
            )

            # Position ID for correct RoPE embedding
            position_id = prompt_len + step
            position_ids = torch.tensor([[position_id]], dtype=torch.long, device=self._model_device)

            # Forward with compressed cache — model reads dequantized KV from
            # tq_cache and appends new token's KV into it (also compressed).
            with torch.no_grad():
                output = self.model(
                    input_ids=next_token_tensor,
                    position_ids=position_ids,
                    use_cache=True,
                    past_key_values=tq_cache,    # reads + appends
                )
            logits = output.logits[:, -1, :]

        latency_ms = (time.perf_counter() - start_time) * 1000

        generated_text = self.tokenizer.decode(generated, skip_special_tokens=True)
        full_text = prompt + generated_text

        return {
            "text": full_text,
            "prompt": prompt,
            "generated": generated_text,
            "tokens_generated": len(generated),
            "latency_ms": latency_ms,
            "memory_stats": tq_cache.get_memory_stats(),
        }

    def remove_hooks(self):
        """No-op — hook-based approach not used in this implementation."""
        pass

    def get_memory_stats(self) -> dict:
        """Get memory stats for the last generation's cache."""
        if self.tq_cache is None:
            return {}
        return self.tq_cache.get_memory_stats()
