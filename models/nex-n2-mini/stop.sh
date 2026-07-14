#!/usr/bin/env bash
# stop.sh — clean stop for the nex-n2-mini stack (nex_think_shim.py + llama-server).
#
# llama-swap execs cmdStop directly (NOT via a shell), so shell syntax like
# `;` or `2>/dev/null` in the yaml is passed to pkill as literal args (exit 2,
# nothing killed). cmdStop must therefore point at this script.
#
# Graceful path: TERM the shim → aiohttp GracefulExit → cleanup_child()
# terminates its llama-server child (10s grace). The pattern-based sweep at
# the end reaps any ORPHANED llama-server the shim doesn't own (e.g. left
# behind by a previously SIGKILLed shim) — that exact orphan kept a 10GB
# server resident for 2 days (2026-07-04..06).
# Total worst-case runtime ~11s; always exits 0.

SHIM_PAT='python.*nex_think_shim\.py'
SRV_PAT='llama-server.*Nex-N2-mini'

# TERM both in parallel: llama-server exits promptly, while the shim's aiohttp
# graceful shutdown can block on in-flight streaming requests until the KILL below.
pkill -TERM -f "$SHIM_PAT" 2>/dev/null
pkill -TERM -f "$SRV_PAT" 2>/dev/null

for _ in $(seq 16); do
    pgrep -f "$SHIM_PAT" >/dev/null || pgrep -f "$SRV_PAT" >/dev/null || break
    sleep 0.5
done

# reap survivors and orphans
pkill -KILL -f "$SRV_PAT" 2>/dev/null
pkill -KILL -f "$SHIM_PAT" 2>/dev/null

exit 0
