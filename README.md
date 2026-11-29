# models-orchestrator

A small FastAPI proxy that fronts the model servers of a Gufo box (mini-PC at
`192.168.0.5`) and presents one OpenAI-compatible endpoint. Only one large model
fits in the GPU at a time, so the orchestrator serializes model switches, keeps
media groups warm, and queues image/3D jobs instead of letting them fight for
VRAM.

```
client ──▶ :9000 (this proxy) ──▶ gufo servers (127.0.0.1:8080..8083, :8189)
                                  systemd --user units gufo-*
```

## Models

| model id | unit | port |
|---|---|---|
| `Qwen-3.8-Flash-Next` | `gufo-flash-next.service` | 8080 |
| `Qwen-Image-2.1` | `gufo-image-2.1.service` | 8080 |
| `Qwen-Image-2.1-Turbo` | `gufo-image-2.1-turbo.service` | 8081 |
| `Inkling-2-Mini` | `gufo-inkling.service` | 8082 |
| `MiniMax-H3` | `gufo-h3.service` | 8083 |
| `Trellis-2:<instance>` | `gufo-trellis@<instance>.service` | 8189 |

## API

| method | path | purpose |
|---|---|---|
| GET | `/status` | current model, active slots, image queue, image state, 3D job |
| GET | `/v1/models` | advertised models |
| POST | `/v1/chat/completions` | chat, streaming or buffered |
| POST | `/v1/images/generations` | Qwen-Image |
| POST | `/v1/images/edits` | Qwen-Image edits |
| POST | `/v1/videos` | MiniMax-H3 (202 + job id) |
| GET/DELETE | `/v1/videos/{path}` | video job status / cancel |
| GET | `/v1/3d/models` | 3D models |
| GET | `/v1/3d/profiles` | profile presets and parameter defaults |
| POST | `/v1/3d/generations` | TRELLIS image(s) -> GLB (multipart) |
| GET | `/v1/3d/jobs` | current/last 3D job with progress |
| GET | `/v1/3d/jobs/{id}` | one job |
| GET | `/v1/3d/files/{name}` | saved GLB |

### 3D requests

Multipart form: `image` (one part per view), `profile` (`normal|tex|geo|draft|fast|hero`),
`resolution` (`512|1024|1536`), `azimuths` (one angle per image, `0` front,
`90` right, `180` back, `270` left), plus optional `seed`, `target_faces`, `uv`,
`bg_removal`, `tex_res`, `atlas`.

Query flags: `?save=1` keeps the GLB on the server and returns a URL;
`?async=1` answers `202` with a job id immediately and runs in the background
(the GLB is saved even if the client disconnects).

### Progress

The TRELLIS engine reports stages on its journal (`[1/7]…[7/7]`, `[flow] k/12 ~Ns left`).
A follower thread parses them into a coarse percent while a poller reads the
engine's async job API (`POST /jobs`, `GET /jobs/{id}`), so every job exposes:

```json
{"id":"a1b2c3d4e5f6","status":"running","stage":"[4/7] shape SLAT flow (LR 512 -> upsample -> HR 1024 cascade)",
 "percent":41.0,"elapsed":135.2,"eta":45,"flow":"7/12","views":4,"profile":"fast"}
```

Stage weights are heuristic (flow steps dominate); `elapsed` and the flow
`~Ns left` value are authoritative.

## Run

```bash
pip install -r requirements.txt
python main.py            # 0.0.0.0:9000
```

As a user service, see `gufo-orchestrator.service`.

## Notes

- Model switches are serialized: a request waits until the loaded model is idle,
  with a grace period before a stuck slot is sacrificed.
- Images are queued in the proxy; the Qwen servers generate one at a time.
- `TRELLIS_TIMEOUT` (main.py) caps how long a 3D job may run — raise it for
  `hero` multi-view runs (4 views at 1024 take ~45 min).
