import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from inference.pipeline import TurboQuantPipeline
from turboquant.config import TurboQuantConfig
from .schemas import (
    GenerateRequest,
    GenerateResponse,
    HealthResponse,
    MemoryStatsResponse,
)

app = FastAPI(
    title="TurboQuant BitNet API",
    description="Production API for TurboQuant KV cache compression with BitNet b1.58",
    version="1.0.0",
)

# Global pipeline instance (initialized on startup)
pipeline: TurboQuantPipeline | None = None


@app.on_event("startup")
async def startup_event():
    """Load model and initialize pipeline on server startup."""
    global pipeline

    model_path = os.environ.get("MODEL_PATH", "microsoft/bitnet-b1.58-2B-4T")
    device = os.environ.get("DEVICE", "cpu")
    bits = int(os.environ.get("TURBOQUANT_BITS", "3"))

    config = TurboQuantConfig(num_bits=bits)
    pipeline = TurboQuantPipeline(
        model_path=model_path,
        turboquant_config=config,
        device=device,
        verbose=True,
    )


@app.get("/health", response_model=HealthResponse)
async def health():
    """Check server and model status."""
    return HealthResponse(
        status="ok",
        model_loaded=pipeline is not None,
        turboquant_enabled=pipeline is not None,
        model_path=os.environ.get("MODEL_PATH"),
    )


@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    """Generate text with TurboQuant KV cache compression."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    try:
        result = pipeline.generate(
            prompt=req.prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
        )
        return GenerateResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/memory-stats", response_model=MemoryStatsResponse)
async def memory_stats():
    """Get current memory usage statistics."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    stats = pipeline.get_memory_stats()
    return MemoryStatsResponse(**stats)


@app.post("/cache/clear")
async def clear_cache():
    """Clear the TurboQuant KV cache."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    pipeline.tq_cache.clear()
    return {"status": "cache cleared"}


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))

    uvicorn.run(app, host=host, port=port)
