"""End-to-end: Frigate-like client -> gateway (ZMQ) -> phone services (HTTP).

These are the CI versions of the acceptance checks that do not need a real
phone: 1000-request conformance, one phone dropping out with zero Frigate
timeouts and switch-back within 15 s, and the 200 ms budget.
"""
import json
import threading
import time

import urllib3
from frigate_sim import run_sim


HTTP = urllib3.PoolManager(retries=False)


def status(gw):
    return json.loads(HTTP.request("GET", gw.http + "/status").data)


def test_conformance_1000_requests(start_gateway, fake_phone):
    _, _, url = fake_phone()
    gw = start_gateway([{"name": "phone-a", "url": url}])
    st = run_sim(gw.endpoint, n=1000, expect_class=15)
    print(st.summary())
    assert st.passed(15), st.summary()
    assert st.ok == 1000
    assert st.handshakes == 1
    m = HTTP.request("GET", gw.http + "/metrics").data.decode()
    assert 'catgw_frigate_requests_total{result="ok"} 1000.0' in m


def test_float_nchw_input_is_accepted(start_gateway, fake_phone):
    _, _, url = fake_phone()
    gw = start_gateway([{"name": "phone-a", "url": url}])
    st = run_sim(gw.endpoint, n=20, dtype="float32", layout="nchw", expect_class=15)
    assert st.passed(15), st.summary()


def test_known_frame_separates_cat_from_empty_replies(start_gateway, fake_phone, tmp_path):
    """Review R1 #5: with --image of a known cat frame and --expect-class, an
    empty reply (gateway budget / fallback) fails the run, while random
    pixels - which a real model sees nothing in - can not prove anything."""
    import hashlib

    import numpy as np
    from frigate_sim import load_image

    img = np.random.default_rng(7).integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    p = tmp_path / "cat.npy"
    np.save(p, img)
    _, state, url = fake_phone()
    state.cat_frame_sha = hashlib.sha256(load_image(str(p), 640, 640).tobytes()).hexdigest()
    gw = start_gateway([{"name": "phone-a", "url": url}])

    st = run_sim(gw.endpoint, n=20, expect_class=15, image=str(p))
    assert st.passed(15) and st.ok == 20, st.summary()
    assert state.last_input_sha == state.cat_frame_sha   # the frame reached the phone as-is

    st = run_sim(gw.endpoint, n=20, expect_class=15)     # noise: model finds nothing
    assert st.timeouts == 0 and st.protocol_errors == 0
    assert st.empty == 20 and st.missing_class == 20 and not st.passed(15)

    state.mode = "down"                                  # gateway answers empty boxes
    st = run_sim(gw.endpoint, n=10, expect_class=15, image=str(p))
    assert st.timeouts == 0, st.summary()
    assert st.missing_class == 10 and not st.passed(15)


def test_handshake_with_model_upload(start_gateway, fake_phone):
    """If a Frigate build insists on uploading the model, accept and ignore it."""
    import zmq

    _, _, url = fake_phone()
    gw = start_gateway([{"name": "phone-a", "url": url}])
    ctx = zmq.Context()
    s = ctx.socket(zmq.REQ)
    s.setsockopt(zmq.RCVTIMEO, 2000)
    s.connect(gw.endpoint)
    s.send_multipart([json.dumps({"model_data": True, "model_name": "x.onnx"}).encode(), b"\0" * 1000])
    assert json.loads(s.recv_multipart()[0]) == {"model_saved": True, "model_loaded": True}
    s.close(0)
    ctx.term()


def _failover(start_gateway, fake_phone, break_phone, heal_phone):
    httpd_a, state_a, url_a = fake_phone()
    _, _, url_b = fake_phone(latency_ms=5)
    gw = start_gateway([
        {"name": "phone-a", "url": url_a, "weight": 1.0},
        {"name": "phone-b", "url": url_b, "weight": 0.4},
    ])
    results = []
    sim_box = {}

    def sim():
        sim_box["st"] = run_sim(gw.endpoint, n=None, duration_s=24, interval_ms=50,
                                expect_class=15,
                                on_result=lambda i, r, ms: results.append((time.monotonic(), r)))

    t = threading.Thread(target=sim)
    t.start()
    time.sleep(3)
    assert gw.gw.pool.last_served == "phone-a"
    ctx = break_phone(httpd_a, state_a, url_a)
    time.sleep(5)
    assert gw.gw.pool.last_served == "phone-b"
    assert status(gw)["backends"][0]["state"] in ("open", "half_open")
    healed_at = time.monotonic()
    heal_phone(ctx, state_a, url_a)
    back_after = None
    while time.monotonic() - healed_at < 16:
        if gw.gw.pool.last_served == "phone-a":
            back_after = time.monotonic() - healed_at
            break
        time.sleep(0.1)
    t.join()
    st = sim_box["st"]
    print(st.summary(), "switch back after", back_after)
    assert st.timeouts == 0, st.summary()
    assert st.protocol_errors == 0, st.summary()
    assert st.missing_class == 0, st.summary()   # the other phone answered every time
    assert back_after is not None and back_after <= 15


def test_failover_process_killed(start_gateway, fake_phone):
    """Phone service dies (connection refused), then comes back on the same port."""
    import fake_phone as fp

    def kill(httpd, state, url):
        # Handler threads would keep serving open keep-alive connections after
        # shutdown(); "down" makes them drop those too, like a dead process.
        state.mode = "down"
        httpd.shutdown()
        httpd.server_close()
        return {"port": int(url.rsplit(":", 1)[1])}

    holder = {}

    def revive(ctx, state, url):
        holder["httpd"], _ = fp.serve(ctx["port"])

    try:
        _failover(start_gateway, fake_phone, kill, revive)
    finally:
        if "httpd" in holder:
            holder["httpd"].shutdown()
            holder["httpd"].server_close()


def test_failover_network_blackhole(start_gateway, fake_phone):
    """Phone stops answering (requests hang, like Wi-Fi loss), then recovers."""

    def hang(httpd, state, url):
        state.mode, state.latency_ms = "slow", 2000
        return None

    def heal(ctx, state, url):
        state.mode, state.latency_ms = "ok", 0

    _failover(start_gateway, fake_phone, hang, heal)


def test_budget_enforced_when_backend_hangs(start_gateway, fake_phone):
    _, state, url = fake_phone(latency_ms=1000)
    gw = start_gateway([{"name": "phone-a", "url": url, "timeout_ms": 5000}],
                       breaker={"failure_threshold": 1000})
    st = run_sim(gw.endpoint, n=10)
    assert st.timeouts == 0, st.summary()
    assert st.empty == 10
    assert st.percentile(100) < 200


def test_cpp_server_conformance(start_gateway, cpp_server):
    """The real phone-npu HTTP server (host build, fake engine) behind the gateway."""
    r = HTTP.request("GET", cpp_server + "/healthz")
    info = json.loads(r.data)
    assert r.status == 200 and info["ok"] and info["input"] == [640, 640, 3]
    body = bytes(640 * 640 * 3)
    r = HTTP.request("POST", cpp_server + "/infer?format=json", body=body)
    dets = json.loads(r.data)["detections"]
    assert [d["class"] for d in dets] == [15, 0]
    r = HTTP.request("POST", cpp_server + "/infer", body=b"short")
    assert r.status == 400
    gw = start_gateway([{"name": "phone-a", "url": cpp_server}])
    st = run_sim(gw.endpoint, n=1000, expect_class=15)
    print(st.summary())
    assert st.passed(15), st.summary()


def test_status_and_liveness(start_gateway, fake_phone):
    _, _, url = fake_phone()
    gw = start_gateway([{"name": "phone-a", "url": url}])
    assert HTTP.request("GET", gw.http + "/livez").status == 200
    s = status(gw)
    assert s["last_frigate_request_age_s"] is None
    run_sim(gw.endpoint, n=3)
    s = status(gw)
    assert s["last_frigate_request_age_s"] is not None
    assert s["backends"][0]["name"] == "phone-a"
