"""Clients for the language models and the prompt they share.

BedrockLLM calls Claude models on Amazon Bedrock through the Anthropic SDK; the key comes from the environment
(AWS_BEARER_TOKEN_BEDROCK and AWS_REGION). VLLMClient talks to an open model behind vLLM's OpenAI-compatible API
(VLLM_BASE_URL). Both have the same chat(), so the loop in feedback.py runs unchanged on either.
"""
import os
import re
import time
from dataclasses import dataclass

import requests

from ..dsl import GRAMMAR, describe

RENDERER_NOTES = """Notes on the renderer (44100 Hz):
- hpf and lpf are first-order digital filters (bilinear transform). Power gain of lpf at frequency f: \
1 / (1 + (tan(pi f / 44100) / tan(pi cutoff / 44100))^2); hpf is the same with the ratio inverted. Both are \
-3 dB at the cutoff. Near 22 kHz the low-pass falls faster than an analog one (cutoff 6573 Hz: -14.2 dB at \
16.8 kHz, not -8.8 dB).
- low_shelf, high_shelf and peak are the biquads of the Audio EQ Cookbook (R. Bristow-Johnson). A shelf is at \
half its gain at freq; a peak has its full gain at freq.
- distortion computes tanh(10^(drive/20) * x), with no make-up gain.
- compressor has no make-up gain. The limiter adds a make-up gain of about (3.75 - threshold) dB.
- reverb: dry=0.5 leaves the direct sound at its original level."""

BASE = f"""You recover audio effect chains. A dry speech recording was processed by an unknown chain of \
effects. You get measurements comparing dry and processed versions of a few recordings, all processed by the \
same chain. Write the chain as a program in this language:

{GRAMMAR}

Effects and their parameters (any parameter you leave out takes its default):

{describe("core")}

Notes on the measurements: all dry clips are normalized to -23 LUFS. Band level changes include any overall gain.

{RENDERER_NOTES}"""

# The same words for every list, exact or from the detector, so that runs differ only in the list. The list is given
# in vocabulary order, never in the chain's.
EFFECT_LIST_NOTE = ("Effects the chain is likely to use, in no particular order: {}. The list does not say how many "
                    "times each effect is used or with what settings, and it may include an effect the chain does not "
                    "use or miss one.")


@dataclass
class Reply:
    text: str
    thinking: str
    input_tokens: int
    output_tokens: int
    stop_reason: str
    seconds: float
    error: str | None = None


def build_user_message(descriptions, effects=None):
    parts = [f"Example {i + 1}:\n{d}" for i, d in enumerate(descriptions)]
    note = "" if effects is None else "\n\n" + EFFECT_LIST_NOTE.format(", ".join(effects))
    return "\n\n".join(parts) + note + "\n\nWrite the program."


def extract_program(text):
    """The program in the last fenced block of a reply, on one line, or None."""
    blocks = re.findall(r"```(?:dsl)?\s*\n(.*?)```", text, flags=re.S)
    if blocks:
        lines = [ln.strip() for ln in blocks[-1].strip().splitlines() if ln.strip()]
        return " ".join(lines) if lines else None
    return None


class BedrockLLM:
    def __init__(self, model, effort="low", max_tokens=16000, retries=6):
        from anthropic import AnthropicBedrock
        self.client = AnthropicBedrock(aws_region=os.environ["AWS_REGION"])
        self.model, self.effort, self.max_tokens, self.retries = model, effort, max_tokens, retries

    def chat(self, system, messages):
        """One streamed reply to a conversation; earlier assistant turns are passed back as text only."""
        from anthropic import APIConnectionError, APIStatusError, RateLimitError
        t0 = time.time()
        for attempt in range(self.retries + 1):
            try:
                with self.client.messages.stream(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    system=system,
                    thinking={"type": "adaptive"},
                    output_config={"effort": self.effort},
                    messages=messages,
                ) as stream:
                    resp = stream.get_final_message()
                break
            except (RateLimitError, APIConnectionError, APIStatusError) as e:
                transient = not isinstance(e, APIStatusError) or isinstance(e, RateLimitError) or e.status_code >= 500
                if not transient or attempt == self.retries:
                    return Reply("", "", 0, 0, "error", time.time() - t0, error=f"{type(e).__name__}: {e}")
                time.sleep(2 ** attempt * 5)
        text = "".join(b.text for b in resp.content if b.type == "text")
        thinking = "".join(getattr(b, "thinking", "") or "" for b in resp.content if b.type == "thinking")
        return Reply(text, thinking, resp.usage.input_tokens, resp.usage.output_tokens, resp.stop_reason,
                     time.time() - t0)


class VLLMClient:
    """An open model served by vLLM. Sampling follows the model's own generation_config, which vLLM applies by
    default, and the server's reasoning parser splits the thinking from the answer. Stop reasons are mapped to the
    names the Bedrock client returns."""
    STOP = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}

    def __init__(self, model, max_tokens=16000, retries=6, base_url=None, timeout=3600):
        self.model = model.removeprefix("vllm:")
        self.base_url = (base_url or os.environ.get("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")).rstrip("/")
        self.max_tokens, self.retries, self.timeout = max_tokens, retries, timeout

    def chat(self, system, messages):
        t0 = time.time()
        body = {"model": self.model, "messages": [{"role": "system", "content": system}] + messages,
                "max_tokens": self.max_tokens}
        for attempt in range(self.retries + 1):
            try:
                resp = requests.post(f"{self.base_url}/chat/completions", json=body, timeout=self.timeout)
                if resp.status_code < 500:
                    break
                err = f"HTTP {resp.status_code}: {resp.text[:300]}"
            except requests.RequestException as e:
                err = f"{type(e).__name__}: {e}"
            if attempt == self.retries:
                return Reply("", "", 0, 0, "error", time.time() - t0, error=err)
            time.sleep(2 ** attempt * 5)
        if resp.status_code != 200:  # a request the server rejects, e.g. a prompt longer than the context
            return Reply("", "", 0, 0, "error", time.time() - t0, error=f"HTTP {resp.status_code}: {resp.text[:300]}")
        d = resp.json()
        choice, usage = d["choices"][0], d.get("usage") or {}
        msg = choice["message"]
        thinking = msg.get("reasoning") or msg.get("reasoning_content") or ""
        stop = self.STOP.get(choice.get("finish_reason"), choice.get("finish_reason") or "")
        return Reply(msg.get("content") or "", thinking, usage.get("prompt_tokens", 0),
                     usage.get("completion_tokens", 0), stop, time.time() - t0)


def make_llm(model, effort="low", max_tokens=16000):
    """VLLMClient for "vllm:<Hugging Face repo>", else BedrockLLM."""
    if model.startswith("vllm:"):
        return VLLMClient(model, max_tokens=max_tokens)
    return BedrockLLM(model, effort=effort, max_tokens=max_tokens)
