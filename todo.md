# Ternary Bonsai + TurboQuant
## Implementation Todo

- [ ] Phase 0 — Project setup
  - [ ] Set the project to Python 3.12
  - [ ] Standardize on `uv` or `pip` for dependency management
  - [ ] Verify CUDA and PyTorch are available
  - [ ] Install core runtime dependencies: `transformers`, `accelerate`, `flash-attn`
  - [ ] Establish a clean repository layout and a working bootstrap path
  - [ ] Confirm the project imports and starts successfully

- [ ] Phase 1 — Load Bonsai
  - [ ] Load the tokenizer with `AutoTokenizer`
  - [ ] Load the model with `AutoModelForCausalLM`
  - [ ] Run baseline text generation end to end
  - [ ] Confirm the model can answer a prompt without TurboQuant

- [ ] Phase 2 — Understand Transformers cache flow
  - [ ] Inspect `DynamicCache`
  - [ ] Inspect `Cache`
  - [ ] Trace `past_key_values` through generation
  - [ ] Document the cache lifecycle for implementation use

- [ ] Phase 3 — TurboQuant cache
  - [ ] Implement `TurboQuantCache(Cache)`
  - [ ] Implement `update()`
  - [ ] Implement `get_seq_length()`
  - [ ] Implement `reorder_cache()`
  - [ ] Implement `crop()`
  - [ ] Implement `reset()`
  - [ ] Verify the cache class compiles and instantiates

- [ ] Phase 4 — Hook cache into generation
  - [ ] Replace `DynamicCache` with `TurboQuantCache`
  - [ ] Keep model changes out of the critical path where possible
  - [ ] Verify `generate()` works with the new cache path

- [ ] Phase 5 — Compression
  - [ ] Implement rotation
  - [ ] Implement codebook support
  - [ ] Implement packing
  - [ ] Implement unpacking
  - [ ] Validate compressed KV behavior against baseline output

- [ ] Phase 6 — Benchmarking
  - [ ] Measure VRAM usage
  - [ ] Measure RAM usage
  - [ ] Measure tokens/sec
  - [ ] Measure TTFT
  - [ ] Measure compression ratio
  - [ ] Save benchmark results to CSV

- [ ] Phase 7 — FlashAttention2
  - [ ] Enable `attn_implementation="flash_attention_2"`
  - [ ] Re-run benchmarks with FlashAttention2 enabled
  - [ ] Compare results against the baseline path

- [ ] Phase 8 — `torch.compile`
  - [ ] Compile the attention path
  - [ ] Compile the decoder path
  - [ ] Re-run benchmarks
  - [ ] Record correctness and performance impact

- [ ] Phase 9 — Streaming
  - [ ] Implement a streamer abstraction
  - [ ] Add console streaming
  - [ ] Add WebSocket streaming
  - [ ] Add REST streaming

- [ ] Phase 10 — Chat
  - [ ] Add multi-turn conversation state
  - [ ] Implement persistent cache behavior
  - [ ] Implement context reset behavior

- [ ] Phase 11 — Long context
  - [ ] Benchmark 8K context
  - [ ] Benchmark 16K context
  - [ ] Benchmark 32K context
  - [ ] Benchmark 64K context
  - [ ] Benchmark 128K context

- [ ] Phase 12 — Memory monitor
  - [ ] Display weights memory
  - [ ] Display KV cache memory
  - [ ] Display activations memory
  - [ ] Display reserved memory
  - [ ] Display allocated memory

- [ ] Phase 13 — Profiler
  - [ ] Add `torch.profiler` support
  - [ ] Capture Nsight traces
  - [ ] Capture memory snapshots

- [ ] Phase 14 — Kernel optimization
  - [ ] Optimize packing
  - [ ] Optimize unpacking
  - [ ] Optimize rotation

- [ ] Phase 15 — Multi-GPU
  - [ ] Support `accelerate`
  - [ ] Support `device_map`
  - [ ] Evaluate FSDP support

- [ ] Phase 16 — Evaluation
  - [ ] Run MMLU
  - [ ] Run HumanEval
  - [ ] Run LongBench
  - [ ] Run MTBench

- [ ] Phase 17 — Packaging
  - [ ] Add a CLI entrypoint
  - [ ] Add a Python API
  - [ ] Add a REST API

- [ ] Phase 18 — Documentation
  - [ ] Document architecture
  - [ ] Document APIs
  - [ ] Document benchmarks
  - [ ] Add usage examples

- [ ] Phase 19 — Research paper
  - [ ] Draft the paper title: "Unified Runtime for Native Ternary Bonsai with TurboQuant KV Cache"
  - [ ] Outline background, method, experiments, results, and limitations
  - [ ] Collect benchmark tables and figures

