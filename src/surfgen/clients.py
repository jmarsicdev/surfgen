"""One conversation with one model, behind a common interface.

Every client starts a fresh conversation with no memory, sends only the system prompt and
the user turns it is given, and offers the model no tools. `send` returns the reply text
with token counts and the stop reason.

    conv = open_conversation("anthropic", "claude-opus-5-5", "medium", system_prompt)
    reply = conv.send("...")

API keys are read from the environment or from a `.env` file (ANTHROPIC_API_KEY,
OPENAI_API_KEY, GEMINI_API_KEY). No model fallback is configured anywhere: a refusal is
recorded as a refusal, so every result comes from the model that was named.
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

from .io import ROOT

CLIENTS = ("cli", "anthropic", "openai", "gemini")
MAX_OUTPUT_TOKENS = 64000
KEY_NAMES = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY"}


def api_key(client: str) -> str:
    """Environment first, then a .env file in the working directory or the repository root."""
    name = KEY_NAMES[client]
    if os.environ.get(name):
        return os.environ[name]
    for path in (Path.cwd() / ".env", ROOT / ".env"):
        if path.is_file():
            for line in path.read_text().splitlines():
                key, sep, value = line.strip().partition("=")
                if sep and key.strip() == name and value.strip():
                    return value.strip().strip("'\"")
    raise RuntimeError(f"{name} is not set. Export it or put {name}=... in a .env file at {ROOT}.")


def _reply(text, n_in, n_out, thinking, stop, refused, t0, model=None) -> dict:
    return {"text": text or "", "input": int(n_in or 0), "output": int(n_out or 0), "thinking": int(thinking or 0),
            "stop_reason": stop, "refused": bool(refused), "wall_seconds": time.time() - t0, "served_model": model}


class ClaudeCLI:
    """Claude Code in print mode, billed to a claude.ai subscription. For piloting only."""
    label = "claude-code-cli (subscription)"

    def __init__(self, model, effort, system):
        self.model, self.effort, self.system = model, effort, system
        self._dir = tempfile.TemporaryDirectory()  # empty directory: no project context is attached
        self._session = None

    def send(self, user: str) -> dict:
        env = dict(os.environ, CLAUDE_CODE_MAX_OUTPUT_TOKENS="128000")
        cmd = ["claude", "-p", "--model", self.model, "--system-prompt", self.system,
               "--tools", "", "--strict-mcp-config", "--output-format", "json"]
        if self.effort:
            cmd += ["--effort", self.effort]
        if self._session:
            cmd += ["--resume", self._session]
        t0 = time.time()
        proc = subprocess.run(cmd, input=user, capture_output=True, text=True, env=env, cwd=self._dir.name, timeout=3600)
        if not proc.stdout.strip():
            raise RuntimeError(f"claude exited {proc.returncode}: {proc.stderr[-2000:]}")
        out = json.loads(proc.stdout)
        self._session = out.get("session_id")
        u = out.get("usage", {})
        n_in = sum(u.get(k, 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        return _reply(out.get("result"), n_in, u.get("output_tokens"),
                      u.get("output_tokens_details", {}).get("thinking_tokens"), out.get("stop_reason"),
                      out.get("safety_stops", 0) > 0, t0, self.model)

    def close(self):
        self._dir.cleanup()


class AnthropicAPI:
    label = "anthropic-api"

    def __init__(self, model, effort, system):
        import anthropic
        self.model, self.effort, self.system = model, effort, system
        self._client = anthropic.Anthropic(api_key=api_key("anthropic"))
        self._messages = []

    def send(self, user: str) -> dict:
        self._messages.append({"role": "user", "content": user})
        kwargs = dict(model=self.model, max_tokens=MAX_OUTPUT_TOKENS, system=self.system, messages=self._messages,
                      thinking={"type": "adaptive"})
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        t0 = time.time()
        with self._client.messages.stream(**kwargs) as stream:  # streaming: long outputs would time out otherwise
            msg = stream.get_final_message()
        # the content blocks, thinking included, go back unchanged on the next turn
        self._messages.append({"role": "assistant", "content": msg.content})
        u = msg.usage
        n_in = (u.input_tokens or 0) + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0)
        thinking = getattr(u.output_tokens_details, "thinking_tokens", 0) if u.output_tokens_details else 0
        text = "".join(b.text for b in msg.content if b.type == "text")
        return _reply(text, n_in, u.output_tokens, thinking, msg.stop_reason, msg.stop_reason == "refusal", t0, msg.model)

    def close(self):
        pass


class OpenAIAPI:
    label = "openai-api (responses)"

    def __init__(self, model, effort, system):
        import openai
        self.model, self.effort, self.system = model, effort, system
        self._client = openai.OpenAI(api_key=api_key("openai"), timeout=3600)
        self._previous = None
        self._seed = []

    def seed(self, user: str, assistant: str):
        """Replay an earlier exchange as the start of this conversation."""
        self._seed = [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]

    def send(self, user: str) -> dict:
        first = self._seed + [{"role": "user", "content": user}] if self._seed and not self._previous else user
        kwargs = dict(model=self.model, instructions=self.system, input=first, max_output_tokens=MAX_OUTPUT_TOKENS)
        if self.effort:
            kwargs["reasoning"] = {"effort": self.effort}
        if self._previous:
            kwargs["previous_response_id"] = self._previous  # continues the same conversation, reasoning included
        t0 = time.time()
        resp = self._client.responses.create(**kwargs)
        self._previous = resp.id
        u = resp.usage
        reasoning = getattr(u.output_tokens_details, "reasoning_tokens", 0) if u and u.output_tokens_details else 0
        reason = resp.incomplete_details.reason if resp.incomplete_details else None
        return _reply(resp.output_text, u.input_tokens if u else 0, u.output_tokens if u else 0, reasoning,
                      reason or resp.status, reason == "content_filter", t0, resp.model)

    def close(self):
        pass


class GeminiAPI:
    label = "gemini-api"

    def __init__(self, model, effort, system):
        from google import genai
        from google.genai import types
        self.model, self.effort, self.system = model, effort, system
        # keep a reference: the chat stops working if its client is garbage-collected
        self._client = genai.Client(api_key=api_key("gemini"), http_options=types.HttpOptions(timeout=3_600_000))
        config = types.GenerateContentConfig(system_instruction=system, max_output_tokens=MAX_OUTPUT_TOKENS)
        if effort:
            config.thinking_config = types.ThinkingConfig(thinking_level=effort.upper())
        self._chat = self._client.chats.create(model=model, config=config)

    def send(self, user: str) -> dict:
        t0 = time.time()
        resp = self._chat.send_message(user)
        u = resp.usage_metadata
        thoughts = (u.thoughts_token_count or 0) if u else 0
        visible = (u.candidates_token_count or 0) if u else 0
        finish = resp.candidates[0].finish_reason.name if resp.candidates and resp.candidates[0].finish_reason else None
        blocked = finish in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION") or not resp.candidates
        return _reply(resp.text, u.prompt_token_count if u else 0, visible + thoughts, thoughts, finish, blocked, t0, self.model)

    def close(self):
        pass


def open_conversation(client: str, model: str, effort: str | None, system: str):
    """effort is passed through in the provider's own vocabulary; None leaves the provider default."""
    cls = {"cli": ClaudeCLI, "anthropic": AnthropicAPI, "openai": OpenAIAPI, "gemini": GeminiAPI}[client]
    return cls(model, effort, system)
