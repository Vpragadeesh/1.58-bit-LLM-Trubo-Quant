import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

from turboquant import TurboQuantConfig, TurboQuantDynamicCache
from turboquant.polar_quant import PolarQuantizer
from .sampler import sample


class TurboQuantPipeline:
    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        config: TurboQuantConfig = None,
        device: str = "cuda",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        if config is None:
            h = model.config
            config = TurboQuantConfig(
                num_layers=h.num_hidden_layers,
                head_dim=h.hidden_size // h.num_attention_heads,
                num_kv_heads=h.num_key_value_heads,
                num_attn_heads=h.num_attention_heads,
                hidden_dim=h.hidden_size,
            )
        self.config = config
        self._polar = PolarQuantizer(
            group_size=config.group_size,
            polar_bits=config.polar_bits,
            codebook_size=config.codebook_size,
        )

    def _init_cache(self):
        cache = TurboQuantDynamicCache(self.config, device=self.device)
        # Copy the fitted centroids tensor (not the object reference) so the
        # newly created cache's PolarQuantizer actually has a trained codebook.
        if self._polar.codebook_learner.centroids is not None:
            cache._cache.polar.codebook_learner.centroids = (
                self._polar.codebook_learner.centroids.clone()
            )
        return cache

    def fit_codebook(self, data: torch.Tensor = None):
        if data is None:
            head_dim = self.config.head_dim
            data = torch.randn(500, head_dim)
        self._polar.fit_codebook(data)

    def calibrate_codebook(self, calibration_text: str = None):
        calibration_messages = [
            [{"role": "user", "content": "What is the capital of France?"},
             {"role": "assistant", "content": "The capital of France is Paris, which is also its largest city."}],
            [{"role": "user", "content": "Tell me about machine learning."},
             {"role": "assistant", "content": "Machine learning is a subset of artificial intelligence that enables computers to learn from data without being explicitly programmed."}],
            [{"role": "user", "content": "How does photosynthesis work?"},
             {"role": "assistant", "content": "Photosynthesis is the process by which plants use sunlight, water, and carbon dioxide to produce glucose and oxygen."}],
            [{"role": "user", "content": "What is Python used for?"},
             {"role": "assistant", "content": "Python is a versatile programming language used for web development, data science, AI, automation, and scientific computing."}],
        ]
        # Apply chat template and concatenate all calibration exchanges.
        calibration_parts = [
            self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            for msgs in calibration_messages
        ]
        calibration_text = " ".join(calibration_parts)
        inputs = self.tokenizer(calibration_text, return_tensors="pt").to(self.device)
        all_samples = []
        with torch.no_grad():
            out = self.model(**inputs, output_attentions=False, use_cache=True)
            pkv = out.past_key_values
            # DynamicCache.__iter__ yields (keys, values, [sliding_window]) per layer.
            for layer_kv in pkv:
                k, v = layer_kv[0], layer_kv[1]
                all_samples.append(k.flatten(0, 1))
                all_samples.append(v.flatten(0, 1))
        samples = torch.cat(all_samples, dim=0)
        self._polar.fit_codebook(samples.cpu())
        self._polar.codebook_learner.to(self.device)
        return len(samples)

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
    ):
        tokens = list(self.generate_stream(
            prompt, max_new_tokens, temperature, top_k, top_p
        ))
        return "".join(tokens)

    @torch.no_grad()
    def generate_stream(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
    ):
        cache = self._init_cache()
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_ids = inputs["input_ids"]          # [1, prompt_len] — full prompt for prefill
        past_length = input_ids.shape[-1]
        generated_ids = []  # track all generated tokens for repetition penalty

        for i in range(max_new_tokens):
            attn_mask = torch.ones(1, past_length, dtype=torch.long, device=self.device)
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attn_mask,
                past_key_values=cache,
                use_cache=True,
            )
            next_logits = outputs.logits[0, -1, :]
            next_id = sample(
                next_logits, temperature, top_k, top_p,
                repetition_penalty=repetition_penalty,
                generated_ids=generated_ids,
            )
            token_str = self.tokenizer.decode(next_id, skip_special_tokens=True)
            yield token_str
            generated_ids.append(next_id.item())
            # Pass ONLY the new token on every decode step.
            # TurboQuantDynamicCache *appends* compressed chunks, so if we pass
            # the full growing sequence the cache accumulates duplicate history
            # and attention sees total nonsense.  The model derives the correct
            # RoPE position from cache.get_seq_length() automatically.
            input_ids = next_id.view(1, 1)
            past_length += 1
            if next_id.item() == self.tokenizer.eos_token_id:
                break
