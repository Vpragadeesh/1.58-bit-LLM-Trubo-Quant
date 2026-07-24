from pydantic import BaseModel


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 256
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.9


class GenerateResponse(BaseModel):
    text: str
    tokens_generated: int


class HealthResponse(BaseModel):
    status: str = "ok"
    model: str = ""
    device: str = ""
