# PHASE 1 — vLLM prompt_logprobs Gate

## GATE: PASS

`prompt_logprobs` returns a per-token array (logprob + rank + decoded_token for each prompt token,
top-N candidates per position). The NPU-draft speculative decoding approach is viable.

---

## Model Selected

**cyankiwi/Qwen3.5-4B-AWQ-4bit** (same quantizer/vocab family as the 27B; shares compressed-tensors
format). Chose 4B over 27B to minimise cold-start time and memory risk — the gate is about
`prompt_logprobs`, not model capability.

- Disk size: 3.8 GiB
- Download time: ~16 s
- Cache path: `/server/ai/models/vllm/hub/models--cyankiwi--Qwen3.5-4B-AWQ-4bit/`

---

## vLLM Launch Command

```bash
docker run -d \
  --name vllm-specdecode \
  --device=/dev/kfd \
  --device=/dev/dri/renderD128 \
  --group-add 109 \
  --group-add 108 \
  --cap-add SYS_RESOURCE \
  --cap-add IPC_LOCK \
  --security-opt seccomp=unconfined \
  --security-opt no-new-privileges:true \
  --ulimit memlock=-1:-1 \
  --ipc=host \
  --shm-size=8gb \
  --network backend \
  -p 8077:8000 \
  -v /server/ai/models/vllm:/root/.cache/huggingface \
  -v /server/ai/models:/models:ro \
  -e HF_HOME=/root/.cache/huggingface \
  -e AMD_VISIBLE_DEVICES=all \
  -e HSA_XNACK=1 \
  -e ROCM_PATH=/opt/rocm \
  -e PYTORCH_ROCM_ARCH=gfx1151 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn \
  -e VLLM_LOGGING_LEVEL=INFO \
  -e NCCL_DEBUG=WARN \
  -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
  vllm-rocm72:local \
  --model=cyankiwi/Qwen3.5-4B-AWQ-4bit \
  --host=0.0.0.0 \
  --port=8000 \
  --dtype=float16 \
  --max-model-len=4096 \
  --tensor-parallel-size=1 \
  --gpu-memory-utilization=0.35 \
  --trust-remote-code \
  --enforce-eager \
  --quantization=compressed-tensors \
  --limit-mm-per-prompt '{"image":0,"video":0}'
```

**Notes:**
- `--enforce-eager` is mandatory — HIP graph capture freezes on gfx1151.
- `--gpu-memory-utilization=0.35`: on Strix Halo (iGPU, GTT-backed) this allocated ~32 GiB KV cache.
- `--limit-mm-per-prompt '{"image":0,"video":0}'`: Qwen3.5 is a VL model; disables vision encoder profiling (text-only).
- No `--logprobs-dtype raw_logprobs` flag — this vLLM build does not expose that flag but `prompt_logprobs` works natively.

---

## Serving Details

| Parameter | Value |
|-----------|-------|
| Serving port (host) | **8077** |
| Internal port | 8000 |
| vLLM version | 0.22.1rc1.dev388+g297dd4331 |
| Cold-start time | **~3m 45s** |
| Model load RAM | 3.22 GiB |
| Available KV cache | 32.01 GiB (739,514 tokens) |
| System RAM before start | ~74 G available |
| System RAM after loaded | ~30 G available |
| Container RAM (docker stats) | 3.746 GiB / 121.2 GiB (3.09%) |

---

## THE GATE — prompt_logprobs Proof

### Request

```bash
curl -s -X POST http://localhost:8077/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "cyankiwi/Qwen3.5-4B-AWQ-4bit",
    "prompt": "The capital of France is",
    "max_tokens": 5,
    "temperature": 0,
    "prompt_logprobs": 5
  }'
```

### Response (key excerpt — prompt_logprobs array)

```json
{
  "choices": [
    {
      "text": " Paris.\nA.",
      "finish_reason": "length",
      "prompt_logprobs": [
        null,
        {
          "6511": { "logprob": -9.222654342651367, "rank": 1304, "decoded_token": " capital" },
          "2614": { "logprob": -2.261716604232788, "rank": 1, "decoded_token": " following" },
          "220":  { "logprob": -3.558591604232788, "rank": 2, "decoded_token": " " },
          "3377": { "logprob": -3.652341604232788, "rank": 3, "decoded_token": " problem" },
          "7193": { "logprob": -3.785154104232788, "rank": 4, "decoded_token": " purpose" },
          "1414": { "logprob": -4.457029342651367, "rank": 5, "decoded_token": " text" }
        },
        {
          "314": { "logprob": -0.7632375955581665, "rank": 1, "decoded_token": " of" },
          "3177": { "logprob": -1.7319875955581665, "rank": 2, "decoded_token": " city" },
          "1954": { "logprob": -2.388237476348877,  "rank": 3, "decoded_token": "ization" },
          "8889": { "logprob": -4.130424976348877,  "rank": 4, "decoded_token": " investment" },
          "5416": { "logprob": -4.231987476348877,  "rank": 5, "decoded_token": " stock" }
        },
        {
          "9338": { "logprob": -4.019375324249268, "rank": 4, "decoded_token": " France" },
          "279":  { "logprob": -0.9725002646446228, "rank": 1, "decoded_token": " the" },
          "264":  { "logprob": -2.5428128242492676, "rank": 2, "decoded_token": " a" },
          "6535": { "logprob": -3.9959378242492676, "rank": 3, "decoded_token": " India" },
          "1478": { "logprob": -4.425625324249268,  "rank": 5, "decoded_token": " New" }
        },
        {
          "369": { "logprob": -0.5986300110816956, "rank": 1, "decoded_token": " is" },
          "11":  { "logprob": -1.6455049514770508, "rank": 2, "decoded_token": "," },
          "682": { "logprob": -3.301754951477051,  "rank": 3, "decoded_token": " has" },
          "13":  { "logprob": -3.317379951477051,  "rank": 4, "decoded_token": "." },
          "557": { "logprob": -3.676754951477051,  "rank": 5, "decoded_token": " was" }
        }
      ]
    }
  ],
  "system_fingerprint": "vllm-0.22.1rc1.dev388+g297dd4331-3902e252"
}
```

**What this proves:** For each of the 5 prompt tokens ("The", "capital", "of", "France", "is"),
vLLM returns the model's top-5 candidate tokens with log-probabilities and ranks. The supplied token
appears in the dict with its actual logprob and rank (e.g. token "capital" at position 1 has
rank=1304, logprob=-9.22 — a low-probability position). This is exactly the signal needed to
verify or reject NPU-draft tokens.

---

## Status for Phase 2

- Container `vllm-specdecode` is **running** on host port **8077**.
- Do NOT tear it down — Phase 2 can use it directly.
- The exact `prompt_logprobs` request format: `/v1/completions` POST with `"prompt_logprobs": N`
  in the JSON body (OpenAI completions endpoint, not chat completions).
- Chat completions (`/v1/chat/completions`) also accepts `prompt_logprobs` as an extra_body field
  in the OpenAI Python SDK (`extra_body={"prompt_logprobs": 5}`).

---

## Memory Safety Notes

- System RAM available after load: ~30 G (well above watchdog threshold).
- The watchdog (`overnight/watchdog.sh`) will kill this container if memory pressure spikes —
  if that happens, re-launch with the exact command above.
- If scaling to Qwen3.5-27B-AWQ-4bit for Phase 2: lower `--gpu-memory-utilization` to 0.25 and
  expect ~3–4x more RAM. The 4B is sufficient to validate the prompt_logprobs API; the 27B would
  be used if Phase 2 needs a stronger verifier.
