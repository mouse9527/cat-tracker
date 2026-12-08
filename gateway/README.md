# gateway: Frigate `zmq` detector → phone NPU backends

```
Frigate (REQ, 200 ms timeout) ──zmq──▶ catgw (ROUTER) ──HTTP──▶ phone-a :8080  (weight 1.0)
                                          │            └──HTTP──▶ phone-b :8080  (weight 0.4)
                                          └── CPU fallback (ONNX Runtime) – interface only, off
```

* **Protocol** – `catgw/protocol.py`, checked against Frigate
  `frigate/detectors/plugins/zmq_ipc.py` at v0.18.4 and dev (2026-12-08):
  handshake `model_request` → `{"model_available": true, "model_loaded": true}`
  (Frigate never uploads the model; an upload is accepted and ignored),
  requests `[header_json, raw tensor]`, reply 480 bytes float32 `[20,6]`
  rows `[class, score, y1, x1, y2, x2]` normalised, score-sorted.
  `input_transform_offload` is not advertised.
* **Budget** – every request is answered within `budget_ms` (180) of arrival,
  below Frigate's 200 ms: a deadline guard in the ZMQ loop sends empty
  detections if the backends have not answered.  A Frigate timeout would make
  it drop the socket and re-handshake, losing more frames.
* **Routing** – weighted least-in-flight: cost =
  `ewma_ms × (1 + inflight) × (1 + 5 × error_rate) / weight`.  A failed attempt
  fails over to the next phone inside the same request (attempt timeout
  `timeout_ms`, 80 ms by default, capped by the remaining budget).
* **Breaker** – 2 consecutive failures (requests or `/healthz` probes) open a
  backend; after 5 s it is probed every 1 s; 2 good probes close it.  Open
  backends get no traffic, so a dead phone costs no timeouts.  Switch-back
  after recovery is ~5–8 s (acceptance: ≤ 15 s).
* **Observability** – `:9100/metrics` (Prometheus: per-backend requests,
  latency, state, in-flight, switches, phone temperature/battery/NPU p95,
  Frigate request outcomes, last Frigate request time), `/status` (JSON),
  `/livez` (gateway loop alive – does not depend on Frigate), `/readyz`.
  Backend switches and breaker transitions are logged at WARNING.
* **Alerts (Bark)** – `BARK_URL=https://api.day.app/<key>` (env / Secret):
  all phones down, a backend open > 30 s (+ recovery), Frigate silent > 60 s
  (+ resumed), repeated at most every 30 min.  Text only, no images.

## Frigate config (ops task)

```yaml
detectors:
  phone_npu:
    type: zmq
    endpoint: tcp://catgw.<namespace>.svc.cluster.local:5555
    request_timeout_ms: 200
model:
  path: /config/model_cache/yolov8n.onnx    # any existing file; only the name is sent
  model_type: yolo-generic
  width: 640
  height: 640
  input_tensor: nhwc
  input_dtype: int                          # uint8 NHWC = what the phone takes, no conversion
  labelmap_path: /labelmap/coco-80.txt      # class ids are COCO-80 (cat = 15)
```

## Run

```
pip install ./gateway            # [cpu] adds onnxruntime for the fallback
python -m catgw --config gateway/examples/gateway.yaml
```

Container: `gateway/Dockerfile` (same image runs the supervisor:
`python -m catgw.supervisor -c /config/supervisor.yaml watch`).

## Supervisor

`python -m catgw.supervisor -c supervisor.yaml {deploy,start,stop,restart,status,logs,watch}`
drives the phones through `kubectl -n <namespace> exec -i <target> -- adb -s <serial> …`.
`watch` polls `/healthz` every 10 s; after 3 failures (and at most once per
60 s) it redeploys missing files (if `bundle_dir` is set), restarts the
service and sends a Bark alert.  If adb itself fails (phone rebooting /
locked / off Wi-Fi) it only alerts.  Files only under
`/data/local/tmp/cat-npu/` (other `remote_dir` values are rejected); only
our own pid is ever signalled.  After `deploy` over a running instance,
`status` reports `outdated_binary: true` until `restart`.  `server_args`
only takes tuning options (see `examples/supervisor.yaml`); paths, port,
pidfile, log and token are the supervisor's.  With `token:` (or env
`CAT_NPU_TOKEN`) the service gets the token in its environment and the
health checks send it.  The launch script goes over stdin with `adb shell
-T sh` (shell protocol v2, checked with `adb features` first; no PTY, so
no SIGHUP; the remote exit code comes back), so the token is in no
kubectl/adb argv, log line or error message, and a failed launch is an
error at once.  Config errors name the field, never its value.

## Tests (CI)

`python -m pytest` in `gateway/` (runs in `.github/workflows/detector.yml`):

* `tests/test_protocol.py`, `tests/test_pool.py`, `tests/test_supervisor.py`,
  `tests/test_alerts.py`, `tests/test_frigate_sim.py` – unit.
* `tests/test_e2e.py` – Frigate-like client (`tools/frigate_sim.py`) → gateway
  → fake phones: 1000 requests with no error; a phone killed (connection
  refused) or black-holed (hangs) mid-run with **zero Frigate timeouts** and
  switch-back ≤ 15 s; budget enforcement; a known frame (`--image`) told
  apart from empty replies; and the real C++ server (`--fake` engine)
  behind the gateway for 1000 requests.
* CI step "Protocol script": `tools/frigate_sim.py -n 1000 --expect-class 15`
  against `python -m catgw` + the C++ server; report uploaded as
  `conformance-report`.

`tools/frigate_sim.py` is also the tool for the on-device runs below.
Without `--image` it sends random pixels: fine for protocol checks, but a
real model finds nothing in noise, so never combine random input with
`--expect-class`.

**Known frame.**  On-device runs that judge detections use `--image
cat.jpg` (or `.npy` / raw `.rgb` at the model size; JPEG/PNG needs
`pip install pillow`): one camera frame in which the model is known to
find a cat (class 15).  It is letterboxed to the model size like Frigate's
input.  The frame is home-camera footage: keep it on the machine running
the sim or in the private repo / task attachments, never upload it
anywhere else.  Check it once first – `frigate_sim.py --image cat.jpg -n 20
--expect-class 15` against a single healthy phone must pass – so later
failures mean the path, not the frame.

## On-device acceptance (not yet run – needs the task model)

Window: check `kubectl -n <namespace> logs <target> --since=30m` for
another adb client lease activity first; record `RESTARTS` of `<namespace>/adb-*` before
and after.

1. Deploy + start on phone-a (supervisor `deploy`, `start`); record
   `/healthz` (`infer_ms`, temperatures, `wakefulness`).
2. Screen off 30 min (charging): run a gateway in a `dev` namespace temp pod
   (or locally against the phone URL) and
   `frigate_sim.py --image cat.jpg --expect-class 15 --duration-s 1800
   --interval-ms 200 --json screen-off.json`;
   pass = process alive, p95 ≤ 2× the first minute's, no gap > 3 s of
   failed replies.  If the process freezes, `dumpsys deviceidle whitelist`
   / `svc power stayon` may be used (record in the task first).
3. adb disconnected 10 min: after start, `adb disconnect` from the pod (and
   restart its adb server), keep the sim running; same pass criteria.
4. Reboot: power-cycle once, time from reboot to `watch` restarting the
   service and the gateway closing the breaker (may need a manual unlock –
   record it).
5. Failover: both phones as backends, sim running at 5 fps **with the
   known frame**: `frigate_sim.py --image cat.jpg --expect-class 15
   --interval-ms 200 --duration-s 120`; `supervisor stop --phone phone-a`
   (and separately turn phone-a's Wi-Fi off); pass = `timeouts: 0` **and
   `missing_class: 0`** – an empty reply (the gateway's budget or
   all-down fallback) counts as a failure, so passing proves phone-b actually
   answered – then `start` and check `/status` → `serving: phone-a` within
   15 s.
6. End-to-end p95 ≤ 60 ms on the phone path (`frigate_sim` `p95_ms`).
7. 1000-request protocol run: `frigate_sim.py --image cat.jpg
   --expect-class 15 -n 1000`; pass = `passed: true` (no timeout, no
   protocol error, no reply without the cat).
8. Throughout: `<namespace>/adb-*` restarts unchanged, another adb client logs clean.
