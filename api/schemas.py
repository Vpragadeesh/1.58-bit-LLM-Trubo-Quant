from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    """Request model for text generation."""

    prompt: str = Field(..., description="Input text prompt")
    max_new_tokens: int = Field(256, ge=1, le=4096, description="Max tokens to generate")
    temperature: float = Field(0.7, ge=0.0, le=2.0, description="Sampling temperature")
    top_k: int = Field(50, ge=0, description="Top-k filtering (0=disabled)")
    top_p: float = Field(0.9, ge=0.0, le=1.0, description="Nucleus sampling threshold")
    turboquant_bits: int = Field(3, ge=1, le=4, description="KV cache quantization bits")


class GenerateResponse(BaseModel):
    """Response model for text generation."""

    text: str
    prompt: str
    generated: str
    tokens_generated: int
    latency_ms: float
    memory_stats: dict


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    model_loaded: bool
    turboquant_enabled: bool
    model_path: str | None = None


class MemoryStatsResponse(BaseModel):
    """Memory statistics response."""

    total_elements: int
    uncompressed_bytes: float
    compressed_bytes: float
    compression_ratio: float
    bits_per_element: int
