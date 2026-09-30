"""Inference client for a local llama.cpp server.

Wraps a persistent ``llama-server`` so the model is loaded once and reused across
a whole benchmark run, which matters a great deal on a machine where loading a
656 MB model costs more wall clock than generating the answer.

The server is preferred over ``llama-cpp-python`` because it needs no compiler,
it exposes GBNF grammar constraints over HTTP, and the same binary is what ships
to the phone target.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8080


class EngineError(RuntimeError):
    pass


@dataclass
class Generation:
    text: str
    tokens_predicted: int = 0
    tokens_per_second: float = 0.0
    prompt_tokens: int = 0
    elapsed: float = 0.0
    finish_reason: str = ""
    raw: dict = field(default_factory=dict)


class LlamaServer:
    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        *,
        timeout: int = 600,
        retries: int = 3,
    ) -> None:
        self.base = f"http://{host}:{port}"
        self.timeout = timeout
        self.retries = retries

    def _post(self, path: str, payload: dict) -> dict:
        data = json.dumps(payload).encode("utf-8")
        last: Exception | None = None
        for attempt in range(self.retries):
            req = urllib.request.Request(
                self.base + path, data=data, headers={"Content-Type": "application/json"}
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                last = exc
                time.sleep(1.5 * (attempt + 1))
        raise EngineError(f"request to {path} failed after {self.retries} tries: {last}")

    def health(self) -> bool:
        try:
            with urllib.request.urlopen(self.base + "/health", timeout=10) as resp:
                return json.loads(resp.read().decode("utf-8")).get("status") == "ok"
        except Exception:
            return False

    def complete(
        self,
        user: str,
        *,
        system: str | None = None,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 0.95,
        grammar: str | None = None,
        seed: int | None = 1234,
        stop: list[str] | None = None,
        think: bool = False,
    ) -> Generation:
        payload: dict = {
            "messages": (
                ([{"role": "system", "content": system}] if system else [])
                + [{"role": "user", "content": user}]
            ),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "chat_template_kwargs": {"enable_thinking": think},
        }
        if grammar is not None:
            payload["grammar"] = grammar
        if seed is not None:
            payload["seed"] = seed
        if stop:
            payload["stop"] = stop

        started = time.time()
        out = self._post("/v1/chat/completions", payload)
        elapsed = time.time() - started

        choice = (out.get("choices") or [{}])[0]
        text = (choice.get("message") or {}).get("content") or ""
        usage = out.get("usage") or {}
        return Generation(
            text=text,
            tokens_predicted=int(usage.get("completion_tokens") or 0),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            tokens_per_second=float(usage.get("completion_tokens") or 0) / elapsed if elapsed else 0.0,
            elapsed=elapsed,
            finish_reason=str(choice.get("finish_reason") or ""),
            raw=out,
        )

    def tokens(self, text: str) -> int:
        out = self._post("/tokenize", {"content": text})
        return len(out.get("tokens") or [])


class ServerHandle:
    def __init__(
        self,
        model: str | Path,
        *,
        threads: int = 4,
        context: int = 4096,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        binary: str | Path | None = None,
        log_dir: str | Path | None = None,
    ) -> None:
        self.model = str(model)
        self.threads = threads
        self.context = context
        self.host = host
        self.port = port
        self.binary = str(binary) if binary else None
        self.log_dir = Path(log_dir) if log_dir else None
        self.proc: subprocess.Popen | None = None
        self.client = LlamaServer(host, port)

    def start(self, wait_s: int = 600) -> "ServerHandle":
        if self.client.health():
            return self
        if not self.binary or not Path(self.binary).exists():
            raise EngineError(f"llama-server binary not found: {self.binary}")
        args = [
            self.binary, "-m", self.model, "-t", str(self.threads),
            "-c", str(self.context), "--host", self.host, "--port", str(self.port),
            "-np", "1",
        ]
        stdout = stderr = subprocess.DEVNULL
        handles = []
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            out_f = (self.log_dir / "server.log").open("w", encoding="utf-8")
            err_f = (self.log_dir / "server.err").open("w", encoding="utf-8")
            handles += [out_f, err_f]
            stdout, stderr = out_f, err_f
        self.proc = subprocess.Popen(
            args, stdout=stdout, stderr=stderr, env={**os.environ}
        )
        deadline = time.time() + wait_s
        while time.time() < deadline:
            if self.client.health():
                return self
            if self.proc.poll() is not None:
                raise EngineError(f"llama-server exited early with code {self.proc.returncode}")
            time.sleep(2)
        raise EngineError(f"llama-server did not become healthy within {wait_s}s")

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def __enter__(self) -> LlamaServer:
        self.start()
        return self.client

    def __exit__(self, *exc) -> None:
        self.stop()
