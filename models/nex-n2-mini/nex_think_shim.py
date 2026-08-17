#!/usr/bin/env python3
"""
nex_think_shim — thin reverse proxy in front of the Nex-N2 llama-server.

Why this exists: Nex-N2's chat template PREFILLS the opening `<think>` tag into
the prompt, so the model only ever emits the CLOSING `</think>`. The ROCmFP4
llama.cpp fork (build 9311) lacks `thinking_forced_open`, so it can't
reconstruct the opening tag server-side. This shim adds it back, giving clients
(agent frontends / Open WebUI) a proper paired `<think>...</think>` block.

Design:
  - Supervises llama-server as a child process on an INTERNAL port (UPSTREAM).
  - Listens on LISTEN_PORT (the port llama-swap proxies to) and forwards
    everything 1:1, EXCEPT it injects `<think>\n` at the start of assistant
    content on /v1/chat/completions (both streaming SSE and non-streaming).
  - Injection is guarded: only when reasoning is active for that choice
    (we detect the model's closing `</think>`, or — for streaming — inject at
    the first content delta since thinking is on by default). If a request
    explicitly disables thinking, we skip injection.
  - On SIGTERM/SIGINT (llama-swap stop), it kills the child and exits.

Supervision contract (added 2026-07-11 after the zombie-wedge postmortem —
llama-server died, the shim kept serving aiohttp's default 500 "Server got
itself in trouble" forever, and llama-swap stayed on state=ready):
  - The shim's lifetime EQUALS the child's lifetime: a watchdog reaps the
    child and exits the shim the moment llama-server dies, so llama-swap sees
    "process exited" and cleanly respawns the whole pair on the next request.
  - Before spawning, any orphaned llama-server matching this model is swept
    and the upstream port is confirmed free (a SIGKILLed shim used to leave
    an orphan holding the port; startup would then adopt the orphan and leave
    its own dead child as a zombie).
  - llama-server's stdout/stderr go to llama-server.log next to this file
    (llama-swap swallows them otherwise, which is why the 2026-07-11 crash
    left no dying words anywhere).
  - Upstream connection failures return a JSON 502 instead of an unhandled
    exception, and aiohttp's shutdown timeout is capped at 3s so a SIGTERM
    with an open SSE stream exits promptly instead of escalating to SIGKILL.

Run by serve.sh. No framework — pure aiohttp (server + client).
"""
import asyncio
import json
import os
import signal
import socket
import subprocess
import sys
import time

from aiohttp import ClientError, ClientSession, ClientTimeout, web

LISTEN_HOST = "127.0.0.1"
LISTEN_PORT = int(os.environ.get("NEX_SHIM_PORT", "4814"))
UPSTREAM_HOST = "127.0.0.1"
UPSTREAM_PORT = int(os.environ.get("NEX_UPSTREAM_PORT", "4824"))
UPSTREAM = f"http://{UPSTREAM_HOST}:{UPSTREAM_PORT}"

OPEN_TAG = "<think>\n"

# ---- llama-server child command (the real model server, on the internal port) ----
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LLAMA_BIN = os.environ.get(
    "NEX_LLAMA_BIN",
    os.path.join(_REPO, "engines/rocmfp4-llama-src/build-strix-rocmfp4/bin/llama-server"))
GGUF = os.environ.get(
    "NEX_GGUF",
    os.path.join(os.environ.get("MODELS_DIR", "/server/ai/models"),
                 "plunderstruck/Nex-N2-mini-ROCmFP4-GGUF/Nex-N2-mini-ROCmFP4-STRIX-embF16-imatrix-headQ6.gguf"))
LLAMA_CMD = [
    LLAMA_BIN,
    "--model", GGUF,
    "--host", UPSTREAM_HOST,
    "--port", str(UPSTREAM_PORT),
    "--alias", "nex-n2-mini",
    "-ngl", "999",
    "--flash-attn", "on",
    "--jinja",
    "--reasoning", "on",
    "--reasoning-format", "deepseek-legacy",
    "-c", "131072",
    "--parallel", "1",
    # nex-agi/Nex-N2-mini "Recommended Sampling Parameters" (sampler-audit 2026-08-17):
    # https://huggingface.co/nex-agi/Nex-N2-mini/raw/main/README.md
    # min_p not in the card; leaving llama-server's 0.05 default.
    "--temp", "0.7",
    "--top-p", "0.95",
    "--top-k", "40",
]

# Orphan sweep pattern: matches only this model's llama-server (never the shim,
# never other models). Used with pkill -f from inside python (no self-match:
# this process's cmdline is the shim script, not llama-server).
ORPHAN_PAT = r"llama-server.*Nex-N2-mini"
CHILD_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llama-server.log")
CHILD_LOG_MAX = 10 * 1024 * 1024  # rotate to .1 beyond this

child = None  # llama-server Popen

def upstream_down() -> web.Response:
    # fresh Response per request — aiohttp responses are single-use
    return web.json_response(
        {"error": {"message": "upstream llama-server unavailable (nex shim)", "code": 502}},
        status=502)


def log(msg: str):
    print(f"[shim] {msg}", file=sys.stderr, flush=True)


def thinking_disabled(body: dict) -> bool:
    """Honor an explicit request to turn thinking off (then we must NOT inject)."""
    if not isinstance(body, dict):
        return False
    if body.get("reasoning_effort") == "none":
        return True
    ctk = body.get("chat_template_kwargs") or {}
    if isinstance(ctk, dict) and ctk.get("enable_thinking") is False:
        return True
    # Qwen convention: a /no_think hint in the last user message
    msgs = body.get("messages") or []
    if msgs and isinstance(msgs[-1], dict):
        c = msgs[-1].get("content")
        if isinstance(c, str) and "/no_think" in c:
            return True
    return False


def fix_nonstream(payload: dict):
    """Prepend the opening tag to each choice's content when the model emitted a
    closing </think> without an opening one."""
    for ch in payload.get("choices", []):
        msg = ch.get("message") or {}
        c = msg.get("content")
        if isinstance(c, str) and "</think>" in c and "<think>" not in c:
            msg["content"] = OPEN_TAG + c
    return payload


async def handle(request: web.Request) -> web.StreamResponse:
    path = request.rel_url.raw_path_qs
    body_bytes = await request.read()

    is_chat = request.method == "POST" and request.path.endswith("/chat/completions")
    inject = False
    streaming = False
    if is_chat and body_bytes:
        try:
            body = json.loads(body_bytes)
            streaming = bool(body.get("stream"))
            inject = not thinking_disabled(body)
        except Exception:
            pass

    # Forward request headers minus hop-by-hop
    fwd_headers = {k: v for k, v in request.headers.items()
                   if k.lower() not in ("host", "content-length", "connection", "accept-encoding")}

    session: ClientSession = request.app["session"]
    try:
        up = await session.request(
            request.method, UPSTREAM + path, data=body_bytes or None,
            headers=fwd_headers, timeout=ClientTimeout(total=None),
        )
    except (ClientError, ConnectionError, OSError, asyncio.TimeoutError) as e:
        # Dead upstream: answer 502 (the watchdog exits the shim within ~1s of
        # child death, so this mostly covers the in-flight window).
        log(f"upstream request failed ({type(e).__name__}: {e}); returning 502")
        return upstream_down()

    # ---------- streaming (SSE) ----------
    if is_chat and streaming and up.status == 200:
        resp = web.StreamResponse(status=up.status, headers={
            "Content-Type": up.headers.get("Content-Type", "text/event-stream"),
            "Cache-Control": "no-cache",
        })
        await resp.prepare(request)
        injected_choices = set()  # choice indices we've already opened
        try:
            async for raw in up.content:
                line = raw
                if inject and raw.startswith(b"data: ") and b"[DONE]" not in raw:
                    try:
                        obj = json.loads(raw[6:].strip())
                        for ch in obj.get("choices", []):
                            idx = ch.get("index", 0)
                            delta = ch.get("delta") or {}
                            if idx not in injected_choices and isinstance(delta.get("content"), str):
                                # First real content token for this choice → open the think block.
                                delta["content"] = OPEN_TAG + delta["content"]
                                injected_choices.add(idx)
                        # readline() yields one line incl. its trailing \n; the SSE
                        # frame's blank separator line passes through on the next iter.
                        line = b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n"
                    except Exception:
                        line = raw
                await resp.write(line)
        except (ClientError, ConnectionError, OSError, asyncio.TimeoutError) as e:
            # Upstream died mid-stream; end the SSE response cleanly.
            log(f"upstream stream broke ({type(e).__name__}: {e}); ending SSE response")
        await resp.write_eof()
        return resp

    # ---------- non-streaming ----------
    try:
        data = await up.read()
    except (ClientError, ConnectionError, OSError, asyncio.TimeoutError) as e:
        log(f"upstream body read failed ({type(e).__name__}: {e}); returning 502")
        return upstream_down()
    if is_chat and inject and up.status == 200:
        try:
            payload = json.loads(data)
            data = json.dumps(fix_nonstream(payload), ensure_ascii=False).encode()
        except Exception:
            pass
    headers = {k: v for k, v in up.headers.items()
               if k.lower() not in ("content-length", "content-encoding", "transfer-encoding", "connection")}
    return web.Response(status=up.status, body=data, headers=headers)


def sweep_orphans():
    """Kill any llama-server for this model left over from a previous shim
    (e.g. a SIGKILLed shim orphans its child, which then squats the upstream
    port; without this sweep the new shim's health probe adopts the orphan and
    leaves its own dead child as a zombie)."""
    r = subprocess.run(["pgrep", "-f", ORPHAN_PAT], capture_output=True, text=True)
    if r.returncode == 0 and r.stdout.strip():
        log(f"sweeping orphaned llama-server pid(s): {r.stdout.split()}")
        subprocess.run(["pkill", "-KILL", "-f", ORPHAN_PAT])
    # wait (max 5s) for the upstream port to actually be free
    for _ in range(50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.2)
            if s.connect_ex((UPSTREAM_HOST, UPSTREAM_PORT)) != 0:
                return
        time.sleep(0.1)
    log(f"WARNING: port {UPSTREAM_PORT} still occupied after orphan sweep")


def open_child_log():
    """Durable destination for llama-server output (llama-swap swallows it
    otherwise). Single .1 rotation keeps it bounded."""
    try:
        if os.path.exists(CHILD_LOG) and os.path.getsize(CHILD_LOG) > CHILD_LOG_MAX:
            os.replace(CHILD_LOG, CHILD_LOG + ".1")
    except OSError:
        pass
    return open(CHILD_LOG, "ab")


async def watch_child(app):
    """The supervision contract: the shim's lifetime equals the child's.
    poll() also reaps the child, so no zombie is left either way. Any
    unexpected error in this loop must also exit — a silently dead watchdog
    would reintroduce the exact wedge this exists to prevent."""
    while True:
        await asyncio.sleep(1)
        try:
            dead = child.poll() is not None
        except Exception as e:
            log(f"watchdog error ({type(e).__name__}: {e}) — exiting defensively")
            os._exit(1)
        if dead:
            log(f"llama-server died rc={child.returncode} — exiting so llama-swap "
                f"respawns cleanly (dying words in {CHILD_LOG})")
            os._exit(1)


async def start_child(app):
    global child
    sweep_orphans()
    logf = open_child_log()
    child = subprocess.Popen(LLAMA_CMD, stdout=logf, stderr=subprocess.STDOUT)
    app["session"] = ClientSession()
    # wait for upstream /health
    for _ in range(180):
        if child.poll() is not None:
            log(f"llama-server exited early rc={child.returncode} (see {CHILD_LOG})")
            sys.exit(1)
        try:
            async with app["session"].get(UPSTREAM + "/health", timeout=ClientTimeout(total=3)) as r:
                if r.status == 200:
                    log(f"upstream ready on :{UPSTREAM_PORT}")
                    app["watchdog"] = asyncio.get_running_loop().create_task(watch_child(app))
                    return
        except Exception:
            pass
        await asyncio.sleep(1)
    log("upstream did not become healthy in time")
    sys.exit(1)


async def cleanup_child(app):
    if "watchdog" in app:
        app["watchdog"].cancel()
    try:
        await app["session"].close()
    except Exception:
        pass
    if child and child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=10)
        except Exception:
            child.kill()


def main():
    app = web.Application(client_max_size=1024 * 1024 * 64)
    app.router.add_route("*", "/{tail:.*}", handle)
    app.on_startup.append(start_child)
    app.on_cleanup.append(cleanup_child)

    # propagate termination to the child via normal aiohttp shutdown.
    # shutdown_timeout=3: a SIGTERM with an open SSE stream (observer traffic
    # is near-constant) must exit in seconds, not aiohttp's default 60s —
    # otherwise llama-swap/stop.sh escalates to SIGKILL and orphans the child.
    web.run_app(app, host=LISTEN_HOST, port=LISTEN_PORT, print=None, shutdown_timeout=3)


if __name__ == "__main__":
    main()
