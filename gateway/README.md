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

### Start order and recovery (read before deploying Frigate)

Frigate's zmq detector does the model handshake when its detector process
starts, and again only inside a request that timed out or failed (checked
against Frigate v0.17.0 / v0.18.4 `zmq_ipc.py`).  If that **first**
handshake fails, `_model_ready` stays false: every frame returns zero
detections, no request is sent, so it never retries – even after the
gateway is back.  Therefore:

1. **Start the gateway first** and wait for `GET :9100/readyz` = 200, then
   start (or restart) Frigate.  In k8s: gateway Deployment ready before the
   Frigate rollout; do not restart them together.
2. **If Frigate (or its detector) started while the gateway was not
   reachable** – wrong order, gateway crash-looping, node drain – the
   gateway's `/status` shows `frigate_handshakes: 0` and
   `last_frigate_request_age_s: null`, and after `frigate_silence_s` (60 s)
   Bark sends "no requests from Frigate" with this hint.  Fix: once
   `/readyz` is 200, **restart Frigate**, e.g.
   `kubectl -n <frigate-namespace> rollout restart deploy/frigate`, then
   check that `frigate_handshakes` ≥ 1 and requests arrive.
3. A Frigate that had already completed the handshake recovers on its own
   after a gateway outage: its next timed-out request re-creates the socket
   and handshakes again (no restart needed).  If the silence alert still
   fires after the gateway is back, treat it as case 2.

## Run

```
pip install ./gateway            # [cpu] adds onnxruntime for the fallback
python -m catgw --config gateway/examples/gateway.yaml
```

Container: `gateway/Dockerfile` (same image runs the supervisor:
`python -m catgw.supervisor -c /config/supervisor.yaml watch`).

Image: `ghcr.io/mouse9527/cat-tracker-gateway:sha-<short sha>` (public,
`linux/amd64`), built by `.github/workflows/gateway-image.yml`.

* Every push and pull request that touches `gateway/` or the workflow
  builds the image and smoke-tests it: `python -m catgw --help`,
  `python -m catgw.supervisor --help`, `kubectl version --client`
  (must be v1.36.x), non-root user, and Frigate client → gateway → fake
  phone, all inside the image.
* Only a push to `main` publishes (manual runs build and test only), with
  one tag:
  `sha-` + the first 7 characters of the commit SHA.  Tags are never
  moved and there is no `latest`.
* Deploy by digest: `ghcr.io/mouse9527/cat-tracker-gateway@sha256:<digest>`
  (the digest is in the run summary).  The package is public, so no pull
  secret is needed.
* Base image `python:3.12-slim` is pinned by digest; kubectl is pinned by
  version and sha256 (build fails on mismatch).  Keep kubectl within one
  minor version of the cluster.

## Supervisor

`python -m catgw.supervisor -c supervisor.yaml {deploy,start,stop,restart,status,logs,watch}`
drives the phones through `kubectl -n <namespace> exec -i <target> -- adb -s <serial> …`
(per phone `namespace`, `target`, `adb_serial` and `url` in the config; see
`examples/supervisor.yaml` – all host names there are placeholders).
`watch` polls `/healthz` every 10 s; after 3 failures (and at most once per
60 s) it redeploys missing files (if `bundle_dir` is set), restarts the
service and sends a Bark alert.  "Missing" covers everything the service
needs to start: the binary, the model and the runtime libraries
`libQnnHtp.so`, `libQnnSystem.so`, `libQnnHtpV75Stub.so`,
`libQnnHtpV75Skel.so`.  If adb itself fails (phone rebooting / locked /
off Wi-Fi), or `bundle_dir` can not provide a missing file (e.g. the model
is not there yet), it alerts and goes on watching the other phones; one
phone's failure never stops `watch`.  Files only under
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
error at once.  Config errors name the field, never its value; unknown
keys (supervisor and gateway config) are counted, never printed.

### Fixed entry (`fixed_entry: true`)

For running `watch` with an exec permission that an admission policy can
pin down command by command:

* `deploy` (run by an operator, as before) additionally pushes
  `<remote_dir>/ctl.sh`, generated from the config (directory, port, model,
  `server_args`, whether a token is required), and, with a token,
  `<remote_dir>/token`, written into a temp file the write command creates
  itself (`umask 077`, leftover removed, noclobber), then mode 600; the mode
  is set and read back on every `deploy`, also when the content is already
  up to date.  The token is in no argv, script or log line; `ctl.sh start`
  reads it into the service's environment.
* With `fixed_entry`, `remote_dir` below `/data/local/tmp/cat-npu` may
  only use plain names (`A-Z a-z 0-9 . _ -`, no trailing newline): adb joins
  its arguments into one remote shell line, so the path in the commands
  below must mean the same to the phone's shell as to an allowlist.  (The
  default mode quotes every remote path and accepts other names as before.)
* Every other command – everything `watch` does, and `start`, `stop`,
  `restart`, `status`, `logs` – is one of five fixed execs, without stdin
  or tty and without any variable argument (no pid):

  ```
  adb -s <serial> shell sh <remote_dir>/ctl.sh check    # missing files + script version
  adb -s <serial> shell sh <remote_dir>/ctl.sh status   # running <pid> | outdated <pid> | stopped
  adb -s <serial> shell sh <remote_dir>/ctl.sh start    # cat-npu-launched <pid> | already <pid>
  adb -s <serial> shell sh <remote_dir>/ctl.sh stop     # stopped <pid> | not-running
  adb -s <serial> shell sh <remote_dir>/ctl.sh logs     # tail of server.log / nohup.out
  ```

  `python -m catgw.supervisor -c supervisor.yaml allowlist` prints them per
  phone (namespace, target, exec `command` lists) as JSON.
* `ctl.sh` keeps the same rules as before: the pid comes from the pidfile,
  must be numeric and `/proc/<pid>/exe` must be our binary (or
  `<binary> (deleted)` after an upgrade) before every signal; `setsid nohup`
  and `trap '' HUP`.  Any other argument is rejected (exit 2).
* Every answer is checked by its output (the exit code is lost without
  shell_v2), so `adb features` is not needed.  `check` prints the script's
  version; when the supervisor's config no longer matches the script on the
  phone, `watch` alerts "files missing … run deploy" instead of acting.
* `watch` never pushes files in this mode, so `bundle_dir` is rejected:
  missing files only raise an alert.

## Tests (CI)

`python -m pytest` in `gateway/` (runs in `.github/workflows/detector.yml`):

* `tests/test_protocol.py`, `tests/test_pool.py`, `tests/test_supervisor.py`,
  `tests/test_config.py`,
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
input.  The frame is private camera footage: keep it on the machine running
the sim or in the private repo / task attachments, never upload it
anywhere else.  Check it once first – `frigate_sim.py --image cat.jpg -n 20
--expect-class 15` against a single healthy phone must pass – so later
failures mean the path, not the frame.

## On-device acceptance

Before starting, make sure nothing else is using the phones' adb
connections, and record the restart count of the adb pods before and after.

1. Deploy + start on phone-a (supervisor `deploy`, `start`); record
   `/healthz` (`infer_ms`, temperatures, `wakefulness`).
2. Screen off 30 min (charging): run a gateway in a temporary pod
   (or locally against the phone URL) and
   `frigate_sim.py --image cat.jpg --expect-class 15 --duration-s 1800
   --interval-ms 200 --json screen-off.json`;
   pass = process alive, p95 ≤ 2× the first minute's, no gap > 3 s of
   failed replies.  If the process freezes, `dumpsys deviceidle whitelist`
   / `svc power stayon` may be used (write it down first).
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
8. Throughout: adb pod restarts unchanged, other adb users unaffected.
