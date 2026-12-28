"""Asks Claude for a recipe and keeps the conversation and its cost. `Replay` answers from saved files instead, for free."""

from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

from PIL import Image

from scene_gen.photo.catalog import guide

MODEL = "claude-opus-5-6"
PRICES = {"claude-opus-5-6": (4.0, 20.0, 0.2)}  # dollars per million tokens: input, output, input read from the cache
DEAREST = (5.0, 25.0, 0.5)  # used for a model not listed, such as the one that steps in after a refusal
MAX_ANSWER, MIN_ANSWER = 64000, 6000


class Stopped(Exception):
    """No usable answer, and asking again would not help."""


def image_block(im: Image.Image) -> dict:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=90)
    return dict(type="image", source=dict(type="base64", media_type="image/jpeg", data=base64.standard_b64encode(buf.getvalue()).decode()))


def text_block(text: str) -> dict:
    return dict(type="text", text=text)


def tokens(blocks: list) -> int:
    """Rough upper estimate of what a message costs to read."""
    n = 0
    for b in blocks:
        if b["type"] == "image":
            w, h = Image.open(io.BytesIO(base64.b64decode(b["source"]["data"]))).size
            n += math.ceil(w / 28) * math.ceil(h / 28)
        else:
            n += len(b["text"]) // 2
    return n


class Claude:
    """One conversation that only ever grows, so that earlier parts are read from the cache. Never spends more than `budget` dollars."""

    def __init__(self, budget: float, effort: str = "high", client=None):
        if client is None:
            try:
                import anthropic
            except ImportError:
                raise SystemExit("The Anthropic SDK is not installed: .venv/Scripts/python -m pip install anthropic") from None
            client = anthropic.Anthropic()
        self.client, self.budget, self.effort = client, budget, effort
        self.messages: list = []
        self.spent, self.size, self.calls = 0.0, tokens([text_block(guide())]), []

    def ask(self, blocks: list) -> str:
        self.size += tokens(blocks)
        room = int((self.budget - self.spent - self.size * DEAREST[0] * 1.25 / 1e6) / DEAREST[1] * 1e6)
        if room < MIN_ANSWER:
            raise Stopped(f"the next answer could exceed the budget of ${self.budget:.2f} (spent ${self.spent:.2f})")
        self.messages.append(dict(role="user", content=blocks))
        with self.client.beta.messages.stream(
            model=MODEL, max_tokens=min(MAX_ANSWER, room), system=[text_block(guide())], messages=self.messages, thinking=dict(type="adaptive"),
            output_config=dict(effort=self.effort), cache_control=dict(type="ephemeral"), betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        ) as stream:
            r = stream.get_final_message()
        self.pay(r)
        if r.stop_reason == "refusal":
            raise Stopped("the model declined to work on this photo")
        if r.stop_reason == "max_tokens":
            raise Stopped("the answer was cut off; raise --budget")
        self.messages.append(dict(role="assistant", content=r.content))
        return "".join(b.text for b in r.content if b.type == "text")

    def pay(self, r) -> None:
        u, (cost_in, cost_out, cost_cached) = r.usage, PRICES.get(r.model, DEAREST)
        read, wrote = u.cache_read_input_tokens or 0, u.cache_creation_input_tokens or 0
        cost = (u.input_tokens * cost_in + wrote * cost_in * 1.25 + read * cost_cached + u.output_tokens * cost_out) / 1e6
        self.spent += cost
        self.size = u.input_tokens + wrote + read + u.output_tokens
        self.calls.append(dict(model=r.model, input=u.input_tokens, cache_write=wrote, cache_read=read, output=u.output_tokens, dollars=round(cost, 4)))


class Replay:
    """Plays back answer_00.txt, answer_01.txt, ... from a folder."""

    def __init__(self, folder: Path):
        self.files, self.spent, self.calls = sorted(Path(folder).glob("answer_*.txt")), 0.0, []

    def ask(self, blocks: list) -> str:
        json.dumps(blocks)  # must be sendable
        if not self.files:
            raise Stopped("no more saved answers")
        return self.files.pop(0).read_text(encoding="utf-8")
