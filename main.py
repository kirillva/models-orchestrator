import base64
import json
import logging
import os
import re
import subprocess
import threading
import time
import uuid

import requests
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("orchestrator")

app = FastAPI()

# model id (OpenCode) -> (systemd user unit, port of the Gufo server)
MODEL_MAP = {
    "Qwen-3.8-Flash-Next": ("gufo-flash-next.service", 8080),
    "Qwen-Image-2.1": ("gufo-image-2.1.service", 8080),
    "Qwen-Image-2.1-Turbo": ("gufo-image-2.1-turbo.service", 8081),
    # Creative agent on Gufo's built-in Inkling 2 Mini (vision + tools).
    # "prompt-writer" stays as an alias so the existing skill keeps working.
    "Inkling-2-Mini": ("gufo-inkling.service", 8082),
    "prompt-writer": ("gufo-inkling.service", 8082),
    "MiniMax-H3": ("gufo-h3.service", 8083),
    "minimax-h3": ("gufo-h3.service", 8083),
}

# advertised to OpenCode via /v1/models
AVAILABLE_MODELS = [
    {"id": "Qwen-3.8-Flash-Next", "object": "model", "created": 0, "owned_by": "gufo"},
    {"id": "Qwen-Image-2.1", "object": "model", "created": 0, "owned_by": "gufo"},
    {"id": "Qwen-Image-2.1-Turbo", "object": "model", "created": 0, "owned_by": "gufo"},
    {"id": "Inkling-2-Mini", "object": "model", "created": 0, "owned_by": "gufo"},
]

CHUNK_READ_TIMEOUT = 900  # seconds between streamed chunks
IMAGE_TIMEOUT = 900       # seconds to wait for an image generation
TRELLIS_TIMEOUT = 7200    # seconds to wait for a 3D generation

# An aborted streaming response can leave a slot counted until its upstream
# read times out (minutes). A model switch must not wait that long: after this
# grace period with no idle moment, the in-flight request is sacrificed.
SWITCH_GRACE = 20
# Image and 3D generations legitimately run for minutes. A tool call that needs
# the GPU must not kill them just because the slot is busy: it waits longer
# instead (chat/streams keep the short grace, they are the ones that get stuck).
IMAGE_SWITCH_GRACE = 300
TRELLIS_SWITCH_GRACE = 600

IMAGE_MODELS = {"Qwen-Image-2.1", "Qwen-Image-2.1-Turbo"}

# Two GPU modes:
#   coding   = Qwen3.8 Flash-Next alone (108 GB)
#   creative = Qwen3.5-35B + Image-2.1 + Image-Turbo + TRELLIS, all resident
CODING_MODEL = "Qwen-3.8-Flash-Next"
PROMPT_MODEL = "Inkling-2-Mini"
PROMPT_ALIAS = "prompt-writer"
INKLING_UNIT = "gufo-inkling.service"
VIDEO_MODEL = "MiniMax-H3"
VIDEO_ALIAS = "minimax-h3"
VIDEO_UNIT = "gufo-h3.service"
VIDEO_PORT = 8083
TRELLIS_DEFAULT_UNIT = "gufo-trellis@tex.service"
IMAGE_UNITS = ["gufo-image-2.1.service", "gufo-image-2.1-turbo.service"]

# ---------------------------------------------------------------------------
# TRELLIS.2 (Vulkan image -> textured GLB)
#
# The engine server binds 127.0.0.1:8189 and accepts a handful of per-request
# fields (seed, resolution, bg_removal, uv, band, target_faces). Everything that
# cannot change on a live process (texture on/off, PBR volume resolution, atlas
# size, token budget, decimation, f32, flash-attention) is encoded in the
# systemd instance name: gufo-trellis@<tex|geo>[-tr..][-a..][-m..][-d..][-f1][-n1].
# A profile change therefore restarts the unit, which is cheap: t2m-server
# loads weights per request, not at startup.
# ---------------------------------------------------------------------------

TRELLIS_PREFIX = "Trellis-2:"
TRELLIS_PORT = 8189
TRELLIS_OUT = "/home/kirill/trellis/out"
TRELLIS_MAX_TOKENS_DEFAULT = 49152

LAUNCH_KEYS = {"texture", "tex_res", "atlas", "max_tokens", "decim", "f32", "no_fa"}
REQ_KEYS = {"resolution", "seed", "target_faces", "bg_removal", "uv", "band",
            "faces", "azimuths", "elevations", "blend_temp", "front_axis",
            "yaw_offset"}
TRELLIS_MAX_VIEWS = 12

LAUNCH_DEFAULTS = {
    "texture": True,
    "tex_res": 0,          # 0 = auto
    "atlas": 0,            # 0 = auto
    "max_tokens": 0,       # 0 = engine default
    "decim": None,         # None = quadric simplify, 0 = no decimation
    "f32": False,
    "no_fa": False,
}

# Friendly aliases. Expanded into launch/request fields, then canonicalised into
# an instance name, so "draft" and the explicit parameters produce the same unit.
PRESETS = {
    "normal": {},
    "tex": {},             # alias for the default textured pipeline
    "geo": {"texture": False},
    "draft": {"texture": False, "uv": "box", "target_faces": 4000},
    "fast": {"texture": True, "uv": "box", "target_faces": 20000},
    "hero": {"texture": True, "tex_res": 1024, "atlas": 2048},
}

# Only one model fits in the GPU, so model switches must be serialized:
# a switch waits until no request is using the currently loaded model.
_cv = threading.Condition()
_current = None   # model id currently loaded (as far as this proxy knows)
_active = 0       # requests currently using _current
_switching = False

# Image generations are serialized here, not in the model server. Gufo's image
# service already runs one generation at a time (a timed mutex inside), but each
# queued HTTP request would still hold an orchestrator slot: chat turns wait for
# it, and a forced group switch can tear the group down under a request that has
# not started generating yet. One requester at a time keeps the slot count at 1.
_image_queue = threading.Lock()
_image_queued = 0   # requests waiting for their turn (guarded by _cv)


def acquire_image_turn(model_id):
    """Wait until it is this request's turn to generate an image."""
    global _image_queued
    if _image_queue.acquire(blocking=False):
        return
    with _cv:
        _image_queued += 1
        ahead = _image_queued
    log.info("image queue: %s waiting (%d queued)", model_id, ahead)
    try:
        _image_queue.acquire()
    finally:
        with _cv:
            _image_queued -= 1


# ---- model resolution ------------------------------------------------------


def resolve(model_id):
    """model id -> (systemd user unit, port)."""
    if model_id.startswith(TRELLIS_PREFIX):
        instance = model_id[len(TRELLIS_PREFIX):]
        return f"gufo-trellis@{instance}.service", TRELLIS_PORT
    if model_id.startswith("minimax-h3"):
        return (VIDEO_UNIT, VIDEO_PORT)
    if model_id in MODEL_MAP:
        return MODEL_MAP[model_id]
    raise HTTPException(status_code=400, detail=f"Unknown model: {model_id}")


def server_ready(port, model_id):
    """True only when the server on port is up and actually serves model_id."""
    if model_id.startswith(TRELLIS_PREFIX):
        # Creative mode keeps one TRELLIS instance resident; readiness is just
        # "that instance is active and healthy".
        unit, _ = resolve(model_id)
        if not unit_active(unit):
            return False
        try:
            r = requests.get(f"http://127.0.0.1:{port}/health", timeout=2)
            return r.status_code == 200 and r.text.strip() == "ok"
        except requests.RequestException:
            return False

    probe = model_id

    try:
        r = requests.get(f"http://127.0.0.1:{port}/v1/models", timeout=2)
        if r.status_code != 200:
            return False
        data = r.json().get("data") or []
        return any(
            item.get("id") == probe
            or str(item.get("id", "")).split(":")[0] == probe
            for item in data
        )
    except (requests.RequestException, ValueError):
        return False


def unit_active(unit):
    proc = subprocess.run(
        ["systemctl", "--user", "is-active", unit],
        capture_output=True, text=True, check=False,
    )
    return proc.stdout.strip() == "active"


def active_trellis_units():
    """Active trellis instances. They share port 8189, so a new one can only
    start after the previous one is stopped."""
    proc = subprocess.run(
        ["systemctl", "--user", "list-units", "--state=active", "--plain", "--no-legend",
         "gufo-trellis@*"],
        capture_output=True, text=True, check=False,
    )
    return [line.split()[0] for line in proc.stdout.splitlines() if line.strip()]


def _stop(unit):
    subprocess.run(["systemctl", "--user", "stop", unit],
                   capture_output=True, check=False)


def _start(unit):
    if not unit_active(unit):
        subprocess.run(["systemctl", "--user", "start", unit],
                       capture_output=True, check=False)


def group_of(model_id):
    if model_id == CODING_MODEL:
        return "coding"
    if model_id == VIDEO_MODEL or model_id.startswith("minimax-h3"):
        return "video"
    if model_id in IMAGE_MODELS or model_id.startswith(TRELLIS_PREFIX):
        return "image"
    return "agent"  # Inkling-2-Mini and the prompt-writer alias


def _stop_image():
    for unit in IMAGE_UNITS + active_trellis_units():
        _stop(unit)


def _stop_video():
    _stop(VIDEO_UNIT)


def _stop_agent():
    _stop(INKLING_UNIT)


def _stop_all_creative():
    _stop_image()
    _stop_video()
    _stop_agent()


def _start_image():
    _start("gufo-image-2.1.service")
    _start("gufo-image-2.1-turbo.service")
    if not active_trellis_units():
        _start(TRELLIS_DEFAULT_UNIT)
    _start(INKLING_UNIT)


def _start_video():
    _start(INKLING_UNIT)
    _start(VIDEO_UNIT)


def _image_up():
    return (unit_active("gufo-image-2.1.service")
            and unit_active("gufo-image-2.1-turbo.service")
            and bool(active_trellis_units()))


def _video_up():
    return unit_active(VIDEO_UNIT)


def _agent_up():
    return unit_active(INKLING_UNIT)


def group_up(model_id):
    group = group_of(model_id)
    if group == "coding":
        return (unit_active("gufo-flash-next.service")
                and not (_image_up() or _video_up() or _agent_up()))
    if group == "image":
        return _image_up() and _agent_up() and not _video_up()
    if group == "video":
        return _video_up() and _agent_up() and not _image_up()
    return _agent_up() and not unit_active("gufo-flash-next.service")


def switch_and_wait(service_name, port, model_id, timeout=900):
    """Switch between coding, image, video and the shared agent."""
    group = group_of(model_id)

    if group == "coding":
        if server_ready(port, model_id) and group_up(model_id):
            return True
        _stop_all_creative()
        deadline = time.time() + 20
        while time.time() < deadline and (
                any(unit_active(u) for u in IMAGE_UNITS)
                or active_trellis_units()
                or unit_active(VIDEO_UNIT)
                or unit_active(INKLING_UNIT)):
            time.sleep(0.5)
        _start("gufo-flash-next.service")

    elif group == "image":
        _stop("gufo-flash-next.service")
        _stop(VIDEO_UNIT)
        _start_image()
        if model_id.startswith(TRELLIS_PREFIX) and service_name:
            if not unit_active(service_name):
                for unit in active_trellis_units():
                    if unit != service_name:
                        _stop(unit)
                _start(service_name)
        elif service_name and not unit_active(service_name):
            _start(service_name)

    elif group == "video":
        _stop("gufo-flash-next.service")
        _stop_image()
        _start_video()
        if service_name and not unit_active(service_name):
            _start(service_name)

    else:  # agent: keep whichever media group is already resident
        _stop("gufo-flash-next.service")
        if not (_video_up() or _image_up()):
            _start_image()
        _start(INKLING_UNIT)

    start = time.time()
    while time.time() - start < timeout:
        if server_ready(port, model_id):
            return True
        time.sleep(2)
    return False


def acquire(model_id):
    """Take a usage slot for model_id, switching the GPU if needed. Returns the port."""
    global _current, _active, _switching

    service_name, port = resolve(model_id)

    with _cv:
        waited_since = None
        last_log = 0.0
        while True:
            if (not _switching and _current == model_id
                    and server_ready(port, model_id)
                    and group_up(model_id)):
                _active += 1
                log.info("acquire %s: reuse current (active=%d)", model_id, _active)
                return port
            if _active == 0 and not _switching:
                _switching = True
                log.info("acquire %s: starting switch (current=%s)", model_id, _current)
                break

            if not _switching:
                if waited_since is None:
                    waited_since = time.monotonic()
                else:
                    if _current in IMAGE_MODELS:
                        grace = IMAGE_SWITCH_GRACE
                    elif _current and _current.startswith(TRELLIS_PREFIX):
                        grace = TRELLIS_SWITCH_GRACE
                    else:
                        grace = SWITCH_GRACE
                    if time.monotonic() - waited_since > grace:
                        # A slot is stuck (usually an aborted stream). Force the
                        # switch instead of blocking the GPU on a dead request.
                        log.warning("acquire %s: forcing switch after %.0fs "
                                    "(current=%s active=%d)",
                                    model_id, time.monotonic() - waited_since,
                                    _current, _active)
                        _active = 0
                        _switching = True
                        break

            now = time.monotonic()
            if now - last_log >= 10:
                log.info("acquire %s: waiting (current=%s active=%d switching=%s)",
                         model_id, _current, _active, _switching)
                last_log = now
            _cv.wait(timeout=1.0)

    ok = False
    try:
        ok = switch_and_wait(service_name, port, model_id)
    finally:
        with _cv:
            if ok:
                _current = model_id
                _active += 1
            _switching = False
            _cv.notify_all()
            log.info("acquire %s: switch done ok=%s (active=%d)", model_id, ok, _active)

    if not ok:
        raise HTTPException(status_code=503, detail=f"Model {model_id} failed to start in time")
    return port


def release():
    global _active
    with _cv:
        _active = max(0, _active - 1)
        log.info("release: (active=%d current=%s)", _active, _current)
        if _active <= 0:
            _cv.notify_all()


@app.get("/status")
async def status():
    with _cv:
        data = {"current": _current, "active": _active, "switching": _switching,
                "image_queued": _image_queued}
    with _job_lock:
        data["job"] = _job_view(_trellis_job)
        data["image"] = _image_view()
    return data


def forward(port, path, json_body=None, raw_body=None, content_type=None, timeout=(10, IMAGE_TIMEOUT)):
    headers = {}
    if content_type:
        headers["content-type"] = content_type

    url = f"http://127.0.0.1:{port}{path}"
    deadline = time.time() + 90

    while True:
        upstream = requests.post(
            url,
            json=json_body,
            data=raw_body,
            headers=headers or None,
            stream=True,
            timeout=timeout,
        )
        # The Gufo server answers 503 while weights are still loading.
        if upstream.status_code == 503 and time.time() < deadline:
            upstream.close()
            log.info("forward %s: 503 while loading, retrying", path)
            time.sleep(2)
            continue
        return upstream


def streaming_response(upstream):
    def gen():
        try:
            for chunk in upstream.iter_content(chunk_size=None):
                if chunk:
                    yield chunk
        finally:
            upstream.close()
            release()

    return StreamingResponse(
        gen(),
        status_code=upstream.status_code,
        media_type=upstream.headers.get("content-type", "text/event-stream"),
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def buffered_response(upstream, success_status=200):
    try:
        payload = upstream.content
        content_type = upstream.headers.get("content-type", "application/json")
        status = upstream.status_code
    finally:
        upstream.close()
        release()
    return Response(content=payload, status_code=status, media_type=content_type)


def multipart_model_field(raw):
    """Best-effort model field extraction from a multipart/form-data body."""
    marker = b'name="model"'
    idx = raw.find(marker)
    if idx == -1:
        return None
    start = raw.find(b"\r\n\r\n", idx)
    if start == -1:
        return None
    start += 4
    end = raw.find(b"\r\n", start)
    if end == -1:
        return None
    return raw[start:end].decode("utf-8", "replace").strip()


@app.get("/v1/models")
async def list_models():
    return {"object": "list", "data": AVAILABLE_MODELS}


def _ollama_messages(body):
    """OpenAI chat messages -> Ollama native messages (text + base64 images)."""
    out = []
    for msg in body.get("messages") or []:
        content = msg.get("content")
        texts, images = [], []
        if isinstance(content, list):
            for part in content:
                ptype = part.get("type")
                if ptype == "text":
                    texts.append(part.get("text", ""))
                elif ptype == "image_url":
                    url = (part.get("image_url") or {}).get("url", "")
                    if url.startswith("data:") and "," in url:
                        images.append(url.split(",", 1)[1])
        elif content:
            texts.append(str(content))
        item = {"role": msg.get("role", "user"), "content": "\n".join(texts)}
        if images:
            item["images"] = images
        out.append(item)
    return out


async def _prompt_writer_chat(body):
    port = await run_in_threadpool(acquire, PROMPT_MODEL)
    try:
        payload = {
            "model": "prompt-writer",
            "messages": _ollama_messages(body),
            "think": True,
            "stream": False,
            "options": {"num_ctx": 32768},
        }
        if body.get("tools"):
            payload["tools"] = body["tools"]
        resp = await run_in_threadpool(
            lambda: requests.post("http://127.0.0.1:11434/api/chat",
                                  json=payload, timeout=(10, 600))
        )
        if resp.status_code != 200:
            raise HTTPException(502, f"prompt-writer failed: {resp.text[:500]}")
        data = resp.json()
        message = data.get("message") or {}
        content = message.get("content", "")
        thinking = message.get("thinking") or ""
        tool_calls = []
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            args = fn.get("arguments")
            if not isinstance(args, str):
                args = json.dumps(args or {}, ensure_ascii=False)
            tool_calls.append({
                "id": "call_" + uuid.uuid4().hex[:12],
                "type": "function",
                "function": {"name": fn.get("name", ""), "arguments": args},
            })
    finally:
        release()

    created = int(time.time())
    answer = {"role": "assistant", "content": content}
    if thinking:
        answer["reasoning_content"] = thinking
    if tool_calls:
        answer["tool_calls"] = tool_calls
    completion = {
        "id": f"chatcmpl-pw-{uuid.uuid4().hex[:8]}",
        "object": "chat.completion",
        "created": created,
        "model": PROMPT_MODEL,
        "choices": [{
            "index": 0,
            "message": answer,
            "finish_reason": "tool_calls" if tool_calls else "stop",
        }],
        "usage": {
            "prompt_tokens": data.get("prompt_eval_count", 0),
            "completion_tokens": data.get("eval_count", 0),
            "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
        },
    }

    if not body.get("stream"):
        return JSONResponse(completion)

    def gen():
        chunk = dict(completion)
        chunk["object"] = "chat.completion.chunk"
        delta = {"role": "assistant", "content": content}
        if thinking:
            delta["reasoning_content"] = thinking
        if tool_calls:
            delta["tool_calls"] = [dict(call, index=i) for i, call in enumerate(tool_calls)]
        chunk["choices"] = [{
            "index": 0,
            "delta": delta,
            "finish_reason": None,
        }]
        yield f"data: {json.dumps(chunk)}\n\n"
        final = {
            "id": completion["id"], "object": "chat.completion.chunk",
            "created": created, "model": PROMPT_MODEL,
            "choices": [{"index": 0, "delta": {},
                         "finish_reason": "tool_calls" if tool_calls else "stop"}],
        }
        yield f"data: {json.dumps(final)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body = await request.json()

    if body.get("model") in IMAGE_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"{body.get('model')} is an image model and cannot chat; "
                   f"select Qwen-3.8-Flash-Next for chat",
        )

    if body.get("model") in (VIDEO_MODEL, VIDEO_ALIAS):
        raise HTTPException(
            status_code=400,
            detail="MiniMax-H3 is a video model; use /v1/videos",
        )

    if body.get("model") == PROMPT_ALIAS:
        body["model"] = PROMPT_MODEL

    port = await run_in_threadpool(acquire, body.get("model"))

    try:
        upstream = await run_in_threadpool(
            forward, port, "/v1/chat/completions", body, None, None, (10, CHUNK_READ_TIMEOUT)
        )
    except Exception:
        release()
        raise

    if body.get("stream") and upstream.status_code == 200:
        return streaming_response(upstream)

    if upstream.status_code == 200:
        try:
            return JSONResponse(content=upstream.json(), status_code=200)
        finally:
            upstream.close()
            release()

    return buffered_response(upstream)


@app.post("/v1/images/generations")
async def images_generations(request: Request):
    body = await request.json()
    model_id = body.get("model")
    await run_in_threadpool(acquire_image_turn, model_id)
    try:
        port = await run_in_threadpool(acquire, model_id)
        _set_image_state(True, model_id)

        try:
            upstream = await run_in_threadpool(forward, port, "/v1/images/generations", body)
        except Exception:
            release()
            raise

        return buffered_response(upstream)
    finally:
        _set_image_state(False)
        _image_queue.release()


@app.post("/v1/images/edits")
async def images_edits(request: Request):
    raw = await request.body()
    content_type = request.headers.get("content-type", "")

    if content_type.startswith("application/json"):
        try:
            model_id = (await request.json()).get("model")
        except Exception:
            model_id = None
    else:
        model_id = multipart_model_field(raw)

    await run_in_threadpool(acquire_image_turn, model_id)
    try:
        port = await run_in_threadpool(acquire, model_id)
        _set_image_state(True, model_id)

        try:
            upstream = await run_in_threadpool(
                forward, port, "/v1/images/edits", None, raw, content_type
            )
        except Exception:
            release()
            raise

        return buffered_response(upstream)
    finally:
        _set_image_state(False)
        _image_queue.release()


@app.post("/v1/videos")
async def videos_create(request: Request):
    raw = await request.body()
    content_type = request.headers.get("content-type", "")
    port = await run_in_threadpool(acquire, VIDEO_MODEL)
    try:
        upstream = await run_in_threadpool(
            forward, port, "/v1/videos", None, raw, content_type, (10, 7200)
        )
    except Exception:
        release()
        raise
    return buffered_response(upstream, success_status=202)


@app.api_route("/v1/videos/{path:path}", methods=["GET", "DELETE"])
async def videos_job(path: str, request: Request):
    if not _video_up():
        raise HTTPException(status_code=409, detail="video group is not loaded")
    url = f"http://127.0.0.1:{VIDEO_PORT}/v1/videos/{path}"
    resp = requests.request(request.method, url,
                            timeout=(10, 600) if request.method == "DELETE" else 60)
    return Response(content=resp.content, status_code=resp.status_code,
                    media_type=resp.headers.get("content-type", "application/json"))


# ---- TRELLIS 3D API --------------------------------------------------------


def _as_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _as_int(value, name):
    try:
        return int(value)
    except (TypeError, ValueError):
        raise HTTPException(status_code=400, detail=f"{name} must be an integer")


def split_params(raw):
    """Split a flat parameter dict into launch-time and per-request halves."""
    launch = dict(LAUNCH_DEFAULTS)
    req = {}

    for key, value in raw.items():
        if key in LAUNCH_KEYS:
            launch[key] = value
        elif key in REQ_KEYS:
            req[key] = value
        else:
            raise HTTPException(status_code=400, detail=f"unknown 3d param: {key}")

    launch["texture"] = _as_bool(launch["texture"])
    launch["f32"] = _as_bool(launch["f32"])
    launch["no_fa"] = _as_bool(launch["no_fa"])
    launch["tex_res"] = _as_int(launch["tex_res"], "tex_res")
    launch["atlas"] = _as_int(launch["atlas"], "atlas")
    launch["max_tokens"] = _as_int(launch["max_tokens"], "max_tokens")
    if launch["decim"] is not None:
        launch["decim"] = _as_int(launch["decim"], "decim")

    if launch["tex_res"] not in (0, 512, 1024):
        raise HTTPException(status_code=400, detail="tex_res must be 512 or 1024")
    if launch["atlas"] not in (0, 512, 1024, 2048, 4096):
        raise HTTPException(status_code=400, detail="atlas must be 512/1024/2048/4096")
    if not 0 <= launch["max_tokens"] <= 200000:
        raise HTTPException(status_code=400, detail="max_tokens out of range")
    if launch["decim"] is not None and not 0 <= launch["decim"] <= 1024:
        raise HTTPException(status_code=400, detail="decim out of range")

    for key in ("resolution", "seed", "target_faces", "band"):
        if key in req:
            req[key] = _as_int(req[key], key)

    # The engine defaults to res 1024 with an HR cascade; 512 is the fast path
    # and has to be sent explicitly, otherwise a "fast" request silently runs
    # the 1024 cascade (~4x longer).
    req.setdefault("resolution", 512)

    if req["resolution"] not in (512, 1024, 1536):
        raise HTTPException(status_code=400, detail="resolution must be 512, 1024 or 1536")
    if req.get("target_faces") is not None and not 0 <= req["target_faces"] <= 1000000:
        raise HTTPException(status_code=400, detail="target_faces out of range")
    if "uv" in req and req["uv"] not in ("xatlas", "box"):
        raise HTTPException(status_code=400, detail="uv must be xatlas or box")
    if "bg_removal" in req and req["bg_removal"] not in ("auto", "threshold", "birefnet"):
        raise HTTPException(status_code=400, detail="bg_removal must be auto, threshold or birefnet")

    return launch, req


def trellis_instance(launch):
    """Canonical instance name for a set of launch-time parameters."""
    parts = ["tex" if launch["texture"] else "geo"]

    if launch["texture"]:
        if launch["tex_res"]:
            parts.append(f"tr{launch['tex_res']}")
        if launch["atlas"]:
            parts.append(f"a{launch['atlas']}")

    if launch["max_tokens"] and launch["max_tokens"] != TRELLIS_MAX_TOKENS_DEFAULT:
        parts.append(f"m{launch['max_tokens']}")
    if launch["decim"] is not None:
        parts.append(f"d{launch['decim']}")
    if launch["f32"]:
        parts.append("f1")
    if launch["no_fa"]:
        parts.append("n1")

    return "-".join(parts)


@app.get("/v1/3d/models")
async def list_3d_models():
    return {"object": "list", "data": [
        {"id": "Trellis-2", "object": "model", "owned_by": "gufo"},
    ]}


@app.get("/v1/3d/profiles")
async def list_3d_profiles():
    return {
        "profiles": PRESETS,
        "launch_params": sorted(LAUNCH_KEYS),
        "request_params": sorted(REQ_KEYS),
        "launch_defaults": LAUNCH_DEFAULTS,
        "request_defaults": {
            "resolution": 512, "seed": 42, "target_faces": 0,
            "uv": "xatlas", "band": 1, "bg_removal": "auto",
        },
    }


def image_kind(data):
    """Sniff PNG/JPEG/WebP so a path string never reaches the 3D engine."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if len(data) > 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return None


# ---- TRELLIS job progress --------------------------------------------------
#
# The engine (t2m-server) already exposes an async job API:
#   POST /jobs          -> 202 {"id","status":"queued","position"}
#   GET  /jobs/{id}     -> {"id","status","position"|"elapsed","size"|"error"}
#   GET  /jobs/{id}/result, DELETE /jobs/{id}
# Stage text ([1/7]..[7/7], [flow] k/12, mesh/decimate/uv_bake) only goes to the
# journal, so a follower thread parses it into a coarse percent while a second
# thread polls /jobs/{id} for the authoritative status/elapsed.

_job_lock = threading.Lock()
_trellis_job = None    # the current/last TRELLIS run (plain dict, guarded by _job_lock)
_image_state = {"active": False, "model": None, "started": None}

_STAGE_PCT = {"1": 3.0, "2": 5.0, "3": 7.0, "4": 8.0, "5": 50.0, "6": 56.0, "7": 88.0}
_STAGE_SPAN = {"4": 42.0, "6": 32.0}

_FLOW_RE = re.compile(
    r"\[flow\]\s*\[[^\]]*\]\s*(\d+)/(\d+)\s+([\d.]+)s(?:\s+~(\d+)s left)?")
_STAGE_RE = re.compile(r"\[(\d)/7\]\s*(.*)")


def _job_view(job):
    """Public snapshot of a TRELLIS job (no internal bookkeeping fields)."""
    if not job:
        return None
    keys = ("id", "status", "stage", "detail", "flow", "percent", "elapsed", "eta",
            "queue", "profile", "views", "instance", "error", "url", "file", "bytes")
    view = {k: job.get(k) for k in keys}
    if job.get("status") in ("queued", "running") and job.get("elapsed") is not None:
        view["elapsed"] = round(float(job["elapsed"]), 1)
    return view


def _image_view():
    st = dict(_image_state)
    if st.get("active") and st.get("started") is not None:
        st["elapsed"] = round(time.monotonic() - st["started"], 1)
    st.pop("started", None)
    return st


def _set_image_state(active, model_id=None):
    with _job_lock:
        _image_state["active"] = bool(active)
        _image_state["model"] = model_id
        _image_state["started"] = time.monotonic() if active else None


def _update_trellis_from_line(job, line):
    """Fold one engine journal line into the job's stage/percent/eta."""
    line = line.strip()
    if not line:
        return

    m = _STAGE_RE.search(line)
    if m:
        n = m.group(1)
        with _job_lock:
            job["stage_no"] = int(n)
            job["stage"] = f"[{n}/7] {m.group(2).strip()[:140]}"
            job["percent"] = max(float(job.get("percent") or 0.0), _STAGE_PCT[n])
            # The 1024 cascade runs a low-res followed by a high-res flow.
            job["flows_total"] = 2 if ("HR" in m.group(2) or "cascade" in m.group(2)) else 1
            job["flows_done"] = 0
            job["flow"] = None
        return

    m = _FLOW_RE.search(line)
    if m:
        step, total = int(m.group(1)), int(m.group(2))
        secs = float(m.group(3))
        left = int(m.group(4)) if m.group(4) else None
        with _job_lock:
            n = job.get("stage_no")
            percent = float(job.get("percent") or 0.0)
            if n is None:
                # The engine runs a warm-up flow before the [4/7] header.
                if job.get("stage") in (None, "starting"):
                    job["stage"] = "preparing"
                percent = max(percent, min(7.0, 1.0 + 6.0 * step / max(1, total)))
            elif n in (4, 6):
                base = _STAGE_PCT[str(n)]
                span = _STAGE_SPAN[str(n)]
                flows_total = max(1, int(job.get("flows_total") or 1))
                done = int(job.get("flows_done") or 0)
                frac = min(flows_total, done + step / max(1, total))
                percent = max(percent, base + span * frac / flows_total)
            job["percent"] = min(99.0, percent)
            job["flow"] = f"{step}/{total}"
            if left is not None:
                job["eta"] = left
            job["detail"] = f"flow {step}/{total} ({secs:.0f}s)"
        if step >= total:
            with _job_lock:
                job["flows_done"] = int(job.get("flows_done") or 0) + 1
        return

    if "done in" in line:
        with _job_lock:
            job["percent"] = 100.0
            job["stage"] = "done"
            job["detail"] = line[:160]
        return

    with _job_lock:
        job["detail"] = line[:160]


def _journal_follow(job, unit):
    """Read the engine unit's journal while the job runs."""
    proc = None
    try:
        cmd = ["journalctl", "--user", "-u", unit, "-f", "-o", "cat",
               f"--since=@{int(time.time()) - 3}"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True,
                                encoding="utf-8", errors="replace", bufsize=1)
        with _job_lock:
            job["_journal"] = proc
        for line in proc.stdout:
            if job.get("_stop"):
                break
            try:
                _update_trellis_from_line(job, line)
            except Exception:  # noqa: BLE001 - never kill the tracker on a bad line
                log.debug("journal parse failed", exc_info=True)
    except Exception:  # noqa: BLE001 - journald may be unavailable
        log.debug("journal follow failed", exc_info=True)
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass


def _track_trellis_job(job, unit, port):
    """Poll /jobs/{id} until the engine finishes, then stop the journal reader."""
    journal = threading.Thread(target=_journal_follow, args=(job, unit), daemon=True)
    journal.start()
    deadline = time.monotonic() + TRELLIS_TIMEOUT
    try:
        while True:
            status = job.get("status")
            if status in ("done", "error"):
                break
            if time.monotonic() > deadline:
                with _job_lock:
                    job["status"] = "error"
                    job["error"] = f"engine timeout after {TRELLIS_TIMEOUT}s"
                break
            try:
                st = requests.get(f"http://127.0.0.1:{port}/jobs/{job['engine_id']}",
                                  timeout=5).json()
            except Exception:  # noqa: BLE001 - transient; retry
                st = None
            with _job_lock:
                if st:
                    job["status"] = st.get("status", job.get("status"))
                    if st.get("elapsed") is not None:
                        job["elapsed"] = st["elapsed"]
                    if st.get("position"):
                        job["queue"] = st["position"]
                    if st.get("error"):
                        job["error"] = st["error"]
                    if job["status"] == "running":
                        job["stage"] = job.get("stage") or "running"
                job["updated"] = time.time()
                status = job["status"]
            if status in ("done", "error"):
                break
            time.sleep(1.5)
    finally:
        job["_stop"] = True
        proc = job.get("_journal")
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass


def _new_trellis_job(preset, views, instance):
    """Register a fresh job so /v1/3d/jobs and /status can report it."""
    global _trellis_job
    job = {
        "id": uuid.uuid4().hex[:12], "status": "starting", "stage": "starting",
        "percent": 0.0, "elapsed": 0.0, "eta": None, "queue": None,
        "profile": preset, "views": views, "instance": instance,
        "error": None, "url": None, "file": None, "bytes": None,
        "engine_id": None, "_stop": False, "_journal": None,
        "started": time.monotonic(), "updated": time.time(),
    }
    with _job_lock:
        _trellis_job = job
    return job


def _run_trellis_job(job, model_id, data, files, save):
    """Acquire the engine, submit an async engine job, track it, return the GLB."""
    port = None
    try:
        port = acquire(model_id)
        try:
            sub = requests.post(f"http://127.0.0.1:{port}/jobs", files=files,
                                data=data, timeout=(10, 300))
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"engine submit failed: {exc}")
        if sub.status_code != 202:
            detail = sub.content[:800].decode("utf-8", "replace")
            raise RuntimeError(f"engine answered {sub.status_code}: {detail}")
        info = sub.json()
        with _job_lock:
            job["engine_id"] = info.get("id")
            job["status"] = info.get("status", "queued")
            job["queue"] = info.get("position")

        _track_trellis_job(job, resolve(model_id)[0], port)

        if job.get("status") != "done":
            raise RuntimeError(job.get("error") or "engine job failed")

        if info.get("size"):
            with _job_lock:
                job["bytes"] = info["size"]
        glb = None
        for attempt in range(3):
            res = requests.get(f"http://127.0.0.1:{port}/jobs/{job['engine_id']}/result",
                               timeout=(10, 600))
            if res.status_code == 200:
                glb = res.content
                break
            time.sleep(1.5)
        if glb is None:
            raise RuntimeError(f"result fetch failed: {res.status_code} {res.text[:300]}")

        if save:
            os.makedirs(TRELLIS_OUT, exist_ok=True)
            name = f"{int(time.time())}-{uuid.uuid4().hex[:8]}.glb"
            with open(os.path.join(TRELLIS_OUT, name), "wb") as fh:
                fh.write(glb)
            with _job_lock:
                job["file"] = name
                job["url"] = f"http://192.168.0.5:9000/v1/3d/files/{name}"

        with _job_lock:
            job["status"] = "done"
            job["percent"] = 100.0
            job["stage"] = "done"
            job["bytes"] = len(glb)
            job["elapsed"] = round(time.monotonic() - job["started"], 1)
        log.info("trellis %s: job %s done in %.1fs (%d bytes)%s",
                 job["instance"], job["id"], job["elapsed"], len(glb),
                 f", saved {job['file']}" if job.get("file") else "")
        return glb
    except Exception as exc:  # noqa: BLE001
        with _job_lock:
            job["status"] = "error"
            job["error"] = str(exc)[:600]
        log.warning("trellis job %s failed: %s", job["id"], exc)
        raise
    finally:
        job["_stop"] = True
        proc = job.get("_journal")
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:  # noqa: BLE001
                pass
        if port is not None:
            release()


@app.get("/v1/3d/jobs")
async def list_3d_jobs():
    with _job_lock:
        return _job_view(_trellis_job) or {"status": "idle"}


@app.get("/v1/3d/jobs/{job_id}")
async def get_3d_job(job_id: str):
    with _job_lock:
        job = _trellis_job
        view = _job_view(job) if job and job.get("id") == job_id else None
    if view is None:
        raise HTTPException(status_code=404, detail="unknown job")
    return view


@app.post("/v1/3d/generations")
async def generations_3d(request: Request):
    content_type = request.headers.get("content-type", "")
    raw = {}
    images = []  # [(filename, bytes)] - one image for a normal run, more for multi-view

    if content_type.startswith("multipart/"):
        try:
            form = await request.form()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"cannot parse multipart form: {exc}")
        uploads = form.getlist("image")
        if not uploads:
            raise HTTPException(status_code=400, detail="missing 'image' part")
        for upload in uploads:
            images.append((upload.filename or "input.png", await upload.read()))
        raw = {k: v for k, v in form.items() if k != "image"}
    else:
        body = await request.json()
        raw = dict(body.get("params") or {})
        raw.update({k: v for k, v in body.items()
                    if k not in ("params", "image_path", "image_base64", "images")})

        paths = body.get("images") or []
        if isinstance(paths, str):
            paths = [paths]
        for path in paths:
            if not os.path.isfile(path):
                raise HTTPException(status_code=400, detail=f"no such file: {path}")
            with open(path, "rb") as fh:
                images.append((os.path.basename(path), fh.read()))

        if not images and body.get("image_path"):
            path = body["image_path"]
            if not os.path.isfile(path):
                raise HTTPException(status_code=400, detail=f"no such file: {path}")
            with open(path, "rb") as fh:
                images.append((os.path.basename(path), fh.read()))
        elif not images and body.get("image_base64"):
            try:
                images.append(("input.png", base64.b64decode(body["image_base64"])))
            except Exception:
                raise HTTPException(status_code=400, detail="image_base64 is not valid base64")
        elif not images:
            raise HTTPException(status_code=400, detail="image_path or image_base64 is required")

    if not images:
        raise HTTPException(status_code=400, detail="empty image")
    if len(images) > TRELLIS_MAX_VIEWS:
        raise HTTPException(status_code=400,
                            detail=f"at most {TRELLIS_MAX_VIEWS} images per request")
    for name, blob in images:
        if not blob:
            raise HTTPException(status_code=400, detail=f"empty image: {name}")
        kind = image_kind(blob)
        if not kind:
            raise HTTPException(
                status_code=400,
                detail=(f"image part '{name}' is not PNG/JPEG ({len(blob)} bytes). "
                        "Send the image file itself, not its path or name."),
            )
        if kind == "webp":
            raise HTTPException(
                status_code=400,
                detail=(f"image '{name}' is WebP; the 3D engine cannot decode it. "
                        "Convert to PNG or JPEG first."),
            )

    for key in ("azimuths", "elevations"):
        if isinstance(raw.get(key), (list, tuple)):
            raw[key] = ",".join(str(v) for v in raw[key])
    if len(images) > 1 and not raw.get("azimuths"):
        raise HTTPException(
            status_code=400,
            detail=("azimuths is required with multiple images: comma-separated "
                    "angles, one per image (0 = front, 90 = right, 180 = back, 270 = left)"),
        )

    preset = str(raw.pop("profile", "normal"))
    if preset not in PRESETS:
        raise HTTPException(status_code=400, detail=f"unknown profile: {preset}")

    merged = dict(PRESETS[preset])
    merged.update(raw)

    launch, req = split_params(merged)
    model_id = f"{TRELLIS_PREFIX}{trellis_instance(launch)}"

    instance = model_id[len(TRELLIS_PREFIX):]
    save = request.query_params.get("save") == "1"
    async_mode = request.query_params.get("async") == "1"

    data = {}
    for key in ("resolution", "seed", "target_faces", "uv", "band", "azimuths",
                "elevations", "blend_temp", "front_axis", "yaw_offset"):
        if key in req and req[key] not in (0, None, ""):
            data[key] = str(req[key])
    # New engine calls the face budget "faces"; the old build used
    # "target_faces". Send both so either build understands it.
    if data.get("target_faces"):
        data["faces"] = data["target_faces"]
    if req.get("faces"):
        data["faces"] = str(req["faces"])
    if req.get("bg_removal") in ("threshold", "birefnet"):
        # "auto" is the engine default: omit the field entirely.
        data["bg_removal"] = req["bg_removal"]

    files = [("image", (name, blob, "image/png")) for name, blob in images]

    job = _new_trellis_job(preset, len(images), instance)
    log.info("trellis %s images=%d params=%s job=%s",
             model_id, len(images), data, job["id"])

    if async_mode:
        # Fire and forget: the worker holds the model slot, saves the GLB next to
        # the others and records the URL, so a dropped client never loses a run.
        def worker():
            try:
                _run_trellis_job(job, model_id, data, files, save=True)
            except Exception:  # noqa: BLE001 - reported through the job status
                pass

        threading.Thread(target=worker, daemon=True).start()
        return JSONResponse(status_code=202, content=_job_view(job))

    try:
        glb = await run_in_threadpool(_run_trellis_job, job, model_id, data, files, save)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=f"trellis job failed: {exc}")

    elapsed = round(time.monotonic() - job["started"], 1)

    if not save:
        return Response(
            content=glb,
            media_type="model/gltf-binary",
            headers={"X-Trellis-Instance": instance,
                     "X-Trellis-Seconds": str(elapsed),
                     "X-Trellis-Views": str(len(images)),
                     "X-Trellis-Job": job["id"]},
        )

    log.info("trellis %s: job %s saved %s (%.1fs, %d bytes)",
             instance, job["id"], job.get("file"), elapsed, len(glb))
    return JSONResponse({
        "id": job.get("file"),
        "job": job["id"],
        "instance": instance,
        "bytes": len(glb),
        "seconds": elapsed,
        "views": len(images),
        "url": job.get("url"),
    })


@app.get("/v1/3d/files/{name}")
async def get_3d_file(name: str):
    if not re.fullmatch(r"[0-9]+-[0-9a-f]{8}\.glb", name):
        raise HTTPException(status_code=400, detail="bad file name")
    path = os.path.join(TRELLIS_OUT, name)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail="not found")
    return FileResponse(path, media_type="model/gltf-binary", filename=name)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9000)
