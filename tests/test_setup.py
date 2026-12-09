"""Setup: a fresh self-sign-up, an existing key, and the refusals (409/429/503/unreachable).

The pure flow is tested with injected deps; one test runs it through Hermes's own .env writer and
config.yaml (skipped when Hermes is not importable)."""

from __future__ import annotations

import importlib
import io
import logging
import os
import stat

import pytest
from fake_kijito import Reply
from helpers import TEST_KEY, write_config

NEW_KEY = "kjt_NEWKEY_abcdefghijklmnopqrstuvwxyz0123"
CLAIM = "https://kijito.ai/claim#kjc_CLAIMSECRET_0123456789"


def setup_mod(plugin):
    return importlib.import_module(f"{plugin.__name__}._setup")


class Recorder:
    def __init__(self, existing=None):
        self.secrets = {} if existing is None else {"KIJITO_API_KEY": existing}
        self.out, self.err, self.selected = [], [], 0

    def deps(self, plugin, home):
        s = setup_mod(plugin)

        def select():
            self.selected += 1
            return True

        return s.SetupDeps(hermes_home=str(home), get_secret=self.secrets.get,
                           save_secret=lambda k, v: self.secrets.__setitem__(k, v), select_provider=select,
                           out=self.out.append, err=self.err.append, agent_identity="research")


def signup_ok():
    return Reply(201, {"api_key": NEW_KEY, "claim_url": CLAIM, "next_step": "Give your person the link.",
                       "status": "pending_claim", "delete_after_idle_days": 30})


@pytest.fixture
def logs(caplog):
    caplog.set_level(logging.DEBUG)
    return caplog


def test_fresh_signup(plugin, home, fake, logs):
    fake.on("POST", "/api/agent-signup", signup_ok())
    write_config(home, base_url=fake.base_url)
    rec = Recorder()
    result = setup_mod(plugin).run_setup(rec.deps(plugin, home))
    assert (result.exit_code, result.status) == (0, "signed_up")
    seen = fake.seen("POST", "/api/agent-signup")[0]
    assert seen.body == {"agent_name": "research", "ref": "hermes"}
    assert "authorization" not in seen.headers and seen.headers["user-agent"].startswith("Mozilla/5.0")
    assert rec.secrets == {"KIJITO_API_KEY": NEW_KEY}
    assert rec.out == [CLAIM, setup_mod(plugin).CLAIM_SENTENCE]  # the claim link and one sentence, nothing else
    assert rec.err == [] and rec.selected == 1
    assert NEW_KEY not in "\n".join(rec.out) + logs.text
    cfg = importlib.import_module(f"{plugin.__name__}._config").load_config(home)
    assert cfg.persona == "research"


def test_signup_name_and_email(plugin, home, fake):
    fake.on("POST", "/api/agent-signup", signup_ok())
    write_config(home, base_url=fake.base_url)
    rec = Recorder()
    setup_mod(plugin).run_setup(rec.deps(plugin, home), name="Ops Helper", email="person@example.com")
    assert fake.seen("POST", "/api/agent-signup")[0].body == {"agent_name": "Ops Helper", "ref": "hermes",
                                                              "human_email": "person@example.com"}
    assert importlib.import_module(f"{plugin.__name__}._config").load_config(home).persona == "ops-helper"


def test_default_profile_signs_up_as_hermes(plugin, home, fake):
    fake.on("POST", "/api/agent-signup", signup_ok())
    write_config(home, base_url=fake.base_url)
    rec = Recorder()
    deps = rec.deps(plugin, home)
    deps.agent_identity = ""
    setup_mod(plugin).run_setup(deps)
    assert fake.seen("POST", "/api/agent-signup")[0].body["agent_name"] == "hermes"


def test_existing_key_is_verified_not_replaced(plugin, home, fake):
    fake.on("GET", "/api/auth/me", Reply(200, {"id": 9, "email": "x"}))
    write_config(home, base_url=fake.base_url)
    rec = Recorder(existing=TEST_KEY)
    result = setup_mod(plugin).run_setup(rec.deps(plugin, home))
    assert (result.exit_code, result.status) == (0, "verified")
    assert fake.seen("GET", "/api/auth/me")[0].headers["authorization"] == f"Bearer {TEST_KEY}"
    assert fake.seen("POST", "/api/agent-signup") == []
    assert rec.secrets == {"KIJITO_API_KEY": TEST_KEY}
    assert rec.out == ["Kijito is connected: the saved API key works. Kijito is now the memory provider."]


@pytest.mark.parametrize("status", [401, 403])
def test_existing_key_rejected(plugin, home, fake, status, logs):
    fake.on("GET", "/api/auth/me", Reply(status, {"error": f"invalid {TEST_KEY}"}))
    write_config(home, base_url=fake.base_url)
    rec = Recorder(existing=TEST_KEY)
    result = setup_mod(plugin).run_setup(rec.deps(plugin, home))
    assert (result.exit_code, result.status) == (1, "key_rejected")
    assert "KIJITO_API_KEY" in rec.err[0] and TEST_KEY not in rec.err[0] + logs.text
    assert rec.selected == 0


@pytest.mark.parametrize("status,needle", [
    (429, "Too many Kijito sign-ups from this network"),
    (503, "closed or full"),
    (409, "already has a Kijito account"),
    (404, "switched off"),
    (400, "refused the sign-up request"),
])
def test_signup_refusals_save_nothing(plugin, home, fake, status, needle):
    fake.on("POST", "/api/agent-signup", Reply(status, {"error": "nope", "code": "x"}))
    write_config(home, base_url=fake.base_url)
    rec = Recorder()
    result = setup_mod(plugin).run_setup(rec.deps(plugin, home), email="person@example.com")
    assert (result.exit_code, result.status) == (1, "signup_refused")
    assert needle in rec.err[0]
    assert rec.secrets == {} and rec.out == [] and rec.selected == 0


def test_signup_unreachable(plugin, home):
    write_config(home, base_url="http://127.0.0.1:9")
    rec = Recorder()
    result = setup_mod(plugin).run_setup(rec.deps(plugin, home))
    assert result.status == "signup_refused" and "Could not reach Kijito" in rec.err[0]


def test_signup_reply_without_key_is_refused(plugin, home, fake):
    fake.on("POST", "/api/agent-signup", Reply(201, {"claim_url": CLAIM}))
    write_config(home, base_url=fake.base_url)
    rec = Recorder()
    assert setup_mod(plugin).run_setup(rec.deps(plugin, home)).status == "signup_refused"
    assert rec.secrets == {}


@pytest.mark.parametrize("kwargs,needle", [
    ({"email": "not-an-email"}, "email"),
    ({"base_url": "http://evil.example.com"}, "base URL"),
    ({"name": "x" * 65}, "1 to 64"),
    ({"name": "me@example.com"}, "no '@'"),
])
def test_invalid_input(plugin, home, fake, kwargs, needle):
    write_config(home, base_url=fake.base_url)
    rec = Recorder()
    result = setup_mod(plugin).run_setup(rec.deps(plugin, home), **kwargs)
    assert result.status == "invalid_input" and needle in rec.err[0]
    assert fake.requests == []


def test_key_saved_even_if_config_write_fails(plugin, home, fake):
    fake.on("POST", "/api/agent-signup", signup_ok())
    write_config(home, base_url=fake.base_url)
    rec = Recorder()
    deps = rec.deps(plugin, home)

    def broken():
        raise OSError("read-only config")

    deps.select_provider = broken
    result = setup_mod(plugin).run_setup(deps)
    assert result.status == "config_write_failed" and rec.secrets == {"KIJITO_API_KEY": NEW_KEY}
    assert NEW_KEY not in rec.err[0]


# ---- through Hermes's own config and .env writer ------------------------------------------------

def _real_hermes():
    try:
        import hermes_cli.config  # noqa: F401
        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _real_hermes(), reason="needs a Hermes Agent install")
def test_hermes_post_setup_end_to_end(plugin, home, fake, capsys, logs, monkeypatch):
    """`hermes memory setup kijito` calls post_setup(hermes_home, config): sign up, key to .env (0600), provider selected."""
    fake.on("POST", "/api/agent-signup", signup_ok())
    write_config(home, base_url=fake.base_url)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))  # not a terminal: no prompt
    from hermes_cli.config import load_config

    provider = plugin.KijitoMemoryProvider()
    provider.post_setup(str(home), load_config())
    printed = capsys.readouterr()
    assert CLAIM in printed.out and setup_mod(plugin).CLAIM_SENTENCE in printed.out
    assert NEW_KEY not in printed.out + printed.err + logs.text
    env = home / ".env"
    assert f"KIJITO_API_KEY={NEW_KEY}" in env.read_text()
    assert stat.S_IMODE(os.stat(env).st_mode) == 0o600
    assert load_config()["memory"]["provider"] == "kijito"
    # and the provider now reports available, through Hermes's secret scope
    monkeypatch.setenv("KIJITO_API_KEY", NEW_KEY)  # what Hermes loads from .env at startup
    assert provider.is_available()
    # A second run verifies instead of signing up again.
    fake.on("GET", "/api/auth/me", Reply(200, {"id": 1}))
    provider.post_setup(str(home), load_config())
    assert "the saved API key works" in capsys.readouterr().out
    assert len(fake.seen("POST", "/api/agent-signup")) == 1


@pytest.mark.skipif(not _real_hermes(), reason="needs a Hermes Agent install")
def test_hermes_warns_when_env_file_is_readable_by_others(plugin, home, fake, capsys, monkeypatch):
    fake.on("POST", "/api/agent-signup", signup_ok())
    write_config(home, base_url=fake.base_url)
    env = home / ".env"
    env.write_text("OTHER=1\n")
    env.chmod(0o644)
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    from hermes_cli.config import load_config

    plugin.KijitoMemoryProvider().post_setup(str(home), load_config())
    printed = capsys.readouterr()
    assert "is readable by other users" in printed.err and "chmod 600" in printed.err
    assert NEW_KEY not in printed.out + printed.err
    assert "OTHER=1" in env.read_text()  # Hermes's writer kept the other entries
