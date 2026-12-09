import traceback

import pytest

from catgw import config as config_mod


@pytest.mark.parametrize("d", [
    {"SECRET-123": 1},
    {"backends": [{"name": "a", "url": "http://h.test:8080", "SECRET-123": "x"}]},
    {"breaker": {"SECRET-123": 1}},
    {"alerts": {"SECRET-123": 1}},
    {"cpu_fallback": {"SECRET-123": 1}},
    {"backends": ["SECRET-123"]},
    {"alerts": "SECRET-123"},
])
def test_unknown_keys_never_echoed(d):
    """A value pasted where a key belongs must not reach the error text."""
    with pytest.raises(ValueError) as exc:
        config_mod.from_dict(d)
    assert "SECRET" not in "".join(traceback.format_exception(exc.value))
    assert "unknown key" in str(exc.value) or "expected a mapping" in str(exc.value)


def test_unknown_key_names_section_and_allowed_keys():
    with pytest.raises(ValueError, match=r"BreakerConfig: 1 unknown key\(s\); allowed: "):
        config_mod.from_dict({"breaker": {"treshold": 1}})


def test_example_config_loads():
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    cfg = config_mod.load(os.path.join(here, "..", "examples", "gateway.yaml"))
    assert [b.name for b in cfg.backends] == ["phone-a", "phone-b"]
    assert cfg.backends[0].url == "http://phone-a.example:8080"


@pytest.mark.parametrize("value", ["", False, 0, {}])
def test_backends_wrong_type_is_an_error(value):
    with pytest.raises(ValueError, match="backends must be a list"):
        config_mod.from_dict({"backends": value})


def test_backends_absent_or_null_means_none():
    assert config_mod.from_dict({}).backends == []
    assert config_mod.from_dict({"backends": None}).backends == []
