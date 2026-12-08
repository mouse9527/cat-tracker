"""Frigate silence alert (review R1 #4): the clock starts when the gateway is
ready, so a Frigate that never sends a detection request alerts too."""
from catgw import config as config_mod
from catgw.server import Gateway


def gateway(silence_s=60.0):
    return Gateway(config_mod.from_dict({
        "listen": "tcp://127.0.0.1:1", "backends": [{"name": "phone-a", "url": "http://127.0.0.1:1"}],
        "alerts": {"frigate_silence_s": silence_s},
    }))


def keys(gw):
    return [k for k, _, _ in gw.alerter.sent]


def test_silent_before_first_request_alerts():
    gw = gateway()
    gw.check_frigate_silence(now=1000.0)          # not ready yet: nothing to judge
    assert keys(gw) == []
    gw.ready_at = 1000.0
    gw.check_frigate_silence(now=1059.0)
    assert keys(gw) == []
    gw.check_frigate_silence(now=1060.0)
    assert keys(gw) == ["frigate-silent"]
    assert "since the gateway started" in gw.alerter.sent[-1][2]
    assert "restart Frigate" in gw.alerter.sent[-1][2]     # review R4 #1: says how to recover
    gw.check_frigate_silence(now=1065.0)          # alert once, not every tick
    assert keys(gw) == ["frigate-silent"]
    gw.last_frigate_request = 1070.0
    gw.check_frigate_silence(now=1071.0)
    assert keys(gw) == ["frigate-silent", "frigate-resumed"]


def test_silent_after_requests_stop_alerts_again():
    gw = gateway()
    gw.ready_at = 1000.0
    gw.last_frigate_request = 1010.0
    gw.check_frigate_silence(now=1069.0)
    assert keys(gw) == []
    gw.check_frigate_silence(now=1070.0)
    assert keys(gw) == ["frigate-silent"]
    assert "last detection request" in gw.alerter.sent[-1][2]
    gw.last_frigate_request = 1100.0
    gw.check_frigate_silence(now=1101.0)
    gw.last_frigate_request = 1101.0
    gw.check_frigate_silence(now=1200.0)          # silent again later: alerts again
    assert keys(gw) == ["frigate-silent", "frigate-resumed", "frigate-silent"]


def test_monitor_loop_alerts_without_any_request(start_gateway, fake_phone):
    import time

    _, _, url = fake_phone()
    g = start_gateway([{"name": "phone-a", "url": url}], alerts={"frigate_silence_s": 0.3})
    g.gw.monitor_interval_s = 0.1
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline and "frigate-silent" not in keys(g.gw):
        time.sleep(0.1)
    assert "frigate-silent" in keys(g.gw)
