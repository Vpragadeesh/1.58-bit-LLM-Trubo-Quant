from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from transformers import TextIteratorStreamer


@dataclass(slots=True)
class StreamChunk:
    text: str


def build_iterator_streamer(tokenizer) -> TextIteratorStreamer:
    return TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)


def stream_chunks(streamer: TextIteratorStreamer) -> Iterator[StreamChunk]:
    for text in streamer:
        yield StreamChunk(text=text)
