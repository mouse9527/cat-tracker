# phone-npu: resident YOLOv8 service on the Xiaomi 14 NPU

`cat-npu-server` loads an HTP v75 context binary once (QNN C API) and serves
detections over HTTP.  It runs as the adb **shell** user from
`/data/local/tmp/cat-npu/`: no root, no app, no system settings (M-664
decision 1 = A).  The gateway (`../gateway`) is its only client.

## API

| Request | Response |
|---|---|
| `POST /infer` body = `H*W*3` bytes, uint8 RGB NHWC (640×640 → 1,228,800 bytes); optional `?thr=0.5` | 480 bytes: float32 `[20,6]` rows `[class, score, y1, x1, y2, x2]`, coords 0–1, sorted by score – exactly Frigate's detection format. Headers `X-Npu-Ms`, `X-Infer-Ms`, `X-Detections`. `?format=json` for humans. |
| `GET /healthz` | Runs one real inference on a blank frame. JSON: `ok`, `infer_ms`, `npu_p50_ms`/`npu_p95_ms` (last 1000), `uptime_s`, `requests`, `errors`, `last_error`, `battery_level`, `battery_temp_c`, `plugged`, `cpu_temp_max_c`, `wakefulness` (Awake/Asleep/Dozing), `deep_idle`, `version`, `pid`. HTTP 503 if the inference failed. |
| `GET /version` | build version (git sha) |

Post-processing on the phone (so only ~500 bytes go back over Wi-Fi):
dequantize (QNN `real = scale * (q + offset)`), best class per anchor,
score threshold (default 0.4, as Frigate), class-agnostic NMS (IoU 0.4, as
Frigate), top 20.  Class ids are COCO-80 (`cat` = 15), so Frigate must use an
80-class labelmap.  Accepted model outputs: the M-641 split `boxes [1,4,8400]`
+ `scores [1,80,8400]` (uint8/uint16/float, either layout) or the original
single `[1,84,8400]`.

Input handling: if the context binary's input is ufixed8 with scale 1/255
and offset 0 the request bytes are copied straight in (the PoC's fast 8.4 ms
path); other scales are requantized with a 256-entry LUT; NCHW and float32
inputs are converted on the CPU (slower – export NHWC uint8).

## Options

```
--model PATH  --graph NAME  --perf off|balanced|high|burst (default high)
--backend-lib PATH --system-lib PATH     (default libQnnHtp.so / libQnnSystem.so)
--host 0.0.0.0 --port 18080 --threads 4
--score-threshold 0.4 --iou 0.4 --classes 0,15
--log PATH --log-max-mb 5 --log-level info --pidfile PATH --daemon
--token T          (require header X-Cat-Npu-Token; or env CAT_NPU_TOKEN,
                    which keeps it out of `ps` - the supervisor uses the env)
--cpus 0,1,2,3     (pin to little cores)
--fake [--fake-latency-ms N]   synthetic engine for CI, no QNN needed
```

SIGHUP is ignored and the supervisor starts it with `setsid nohup`, so adb
hang-ups and `adb disconnect` do not reach it.  SIGTERM stops it cleanly.

## Build (GitHub Actions only – the Mac must not compile)

`.github/workflows/detector.yml`:

* **phone-host** – host build with `--fake` engine + `test_postprocess`.
* **phone-android** – `scripts/fetch_qairt.py` pulls only `include/QNN/**`
  and the four v75 runtime libraries out of the QAIRT 2.47.0.260601 zip with
  HTTP range requests (the headers are Qualcomm-proprietary, so they are not
  committed), then `scripts/build_android.sh` builds arm64 with the NDK
  (`c++_static`, no extra .so) and uploads artifact **`cat-npu-bundle`**:

  ```
  cat-npu-server  libQnnHtp.so  libQnnSystem.so  libQnnHtpV75Stub.so
  libQnnHtpV75Skel.so  VERSION  SHA256SUMS
  ```

The model is **not** in the bundle: the w8a8 HTP v75 context binary comes
from the ops task M-666 (re-calibrated on home frames, kept on a private PVC).

## Deploy / run (supervisor)

```
gh run download <run-id> -n cat-npu-bundle -D bundle
python -m catgw.supervisor -c supervisor.yaml deploy --phone sakura --bundle bundle --model yolov8n_w8a8_v75.bin
python -m catgw.supervisor -c supervisor.yaml start  --phone sakura
python -m catgw.supervisor -c supervisor.yaml status
```

What `start` runs on the phone (all under `/data/local/tmp/cat-npu/`), fed
over stdin to `adb shell -T sh` so adb returns its exit code:

```
trap '' HUP
cd DIR || exit 10
[ -x DIR/cat-npu-server ] || exit 11
[CAT_NPU_TOKEN=...] LD_LIBRARY_PATH=DIR ADSP_LIBRARY_PATH='DIR;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/odm/lib/rfsa/adsp' \
  setsid nohup DIR/cat-npu-server --model DIR/<model> --port 18080 --log DIR/server.log \
  --pidfile DIR/server.pid --backend-lib DIR/libQnnHtp.so --system-lib DIR/libQnnSystem.so ... \
  > DIR/nohup.out 2>&1 < /dev/null &
echo cat-npu-launched $!
exit 0
```

Start-up order: bind the port first (exit 4 if it is taken - another
instance is running; `SO_REUSEADDR` only, never `SO_REUSEPORT`), then load
the model and warm up, and only then write `server.pid` (atomically).  On
exit the pidfile is removed only if it still holds our own pid, so a
failed second start never clobbers or deletes the running instance's.

`stop` signals only the pid in `server.pid`, and only if
`/proc/<pid>/exe` is our binary - also as `<binary> (deleted)`, which is
what the kernel reports after `deploy` replaced the file under a running
instance.  `status` shows that as `outdated_binary: true`; `deploy` never
restarts by itself, run `restart` to switch to the new binary.  The
supervisor refuses any `remote_dir` outside `/data/local/tmp/cat-npu`.

## Not verified yet

Nothing in this directory has run on a phone yet.  The QNN code follows the
QAIRT 2.47 SampleApp's context-binary path and was checked against the 2.47
headers, but its first real run is part of the on-device acceptance (see
`../gateway/README.md`, "On-device acceptance").
