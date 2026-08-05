# Ternary Bonsai + TurboQuant

This repository now contains the first executable scaffold for the roadmap in `plan.md`.

What is in place:

- a Python package layout
- a custom `TurboQuantCache` compatible with Transformers cache semantics
- reversible rotation + 4-bit codebook packing helpers
- a small runtime wrapper for loading and generating with causal LMs
- benchmark and streaming scaffolding
- smoke tests that exercise the cache and a tiny local Llama model

Install for development:

```bash
python -m pip install -e .[dev]
```

Run the CLI:

```bash
tbq --help
```

This is the foundation for the rest of the roadmap. The later phases in `todo.md`
build on top of these interfaces.
