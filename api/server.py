import argparse
import os

import torch
import uvicorn
from fastapi import FastAPI

from api.schemas import GenerateRequest, GenerateResponse, HealthResponse
from inference.pipeline import TurboQuantPipeline
from model.loader import load_bitnet
from turboquant import TurboQuantConfig

app = FastAPI(title="TurboQuant API")
pipeline = None


def get_config():
    return TurboQuantConfig(
        num_bits=int(os.getenv("TURBOQUANT_NUM_BITS", "3")),
        polar_bits=int(os.getenv("TURBOQUANT_POLAR_BITS", "2")),
        qjl_bits=int(os.getenv("TURBOQUANT_QJL_BITS", "1")),
        group_size=int(os.getenv("TURBOQUANT_GROUP_SIZE", "4")),
        codebook_size=int(os.getenv("TURBOQUANT_CODEBOOK_SIZE", "256")),
        rotation_type=os.getenv("TURBOQUANT_ROTATION_TYPE", "hadamard"),
    )


@app.on_event("startup")
def startup():
    global pipeline
    model_name = os.getenv("MODEL_PATH", "microsoft/bitnet-b1.58-2B-4T-bf16")
    device = os.getenv("DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    config = get_config()
    model, tokenizer = load_bitnet(model_name, device=device)
    pipeline = TurboQuantPipeline(model, tokenizer, config, device=device)
    pipeline.fit_codebook()


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        model=os.getenv("MODEL_PATH", ""),
        device=os.getenv("DEVICE", "cpu"),
    )


@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    text = pipeline.generate(
        prompt=req.prompt,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
    )
    return GenerateResponse(text=text, tokens_generated=req.max_new_tokens)


def main():
    parser = argparse.ArgumentParser(description="TurboQuant API Server")
    parser.add_argument("--host", default=os.getenv("HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    parser.add_argument("--model", default=os.getenv("MODEL_PATH", ""))
    parser.add_argument("--device", default=os.getenv("DEVICE", ""))
    args = parser.parse_args()
    if args.model:
        os.environ["MODEL_PATH"] = args.model
    if args.device:
        os.environ["DEVICE"] = args.device
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
