"""``hermes memory setup kijito`` / ``hermes kijito setup``: sign the agent up (or verify an
existing key), store the key the way Hermes stores provider keys, select the provider, then prove
memory works with one remember + recall round trip on the account.

The key is written once, to the profile's ``.env`` as ``KIJITO_API_KEY`` through Hermes's own
``.env`` writer (0600 from creation), and is never printed or logged. A fresh sign-up prints the
claim URL and one sentence, then the saved memory's id and what to do next.
"""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ._client import DEFAULT_BASE_URL, KijitoClient, KijitoError, first_memory_id, normalize_base_url
from ._config import KEY_ENV_VAR, PROVIDER_NAME, default_persona, load_config, sanitize_persona, save_values
from ._redact import Redactor
from ._status import profile_name

SIGNUP_REF = "hermes"
CLAIM_SENTENCE = ("Open this link to claim the Kijito account: the account is kept, claimed or not, and claiming "
                  "adds a password, recovery codes and the web dashboard.")
NEXT_STEP = "Next: start a new Hermes session (/new) and ask your agent what it remembers."
# The first memory setup saves and recalls. Stable text, saved idempotently: running setup again reuses it.
FIRST_MEMORY = ("Kijito memory was set up for this Hermes agent: setup saved this memory and recalled it to check "
                "that memory works.")
_EMAIL_RE = re.compile(r"^[^\s@]+@[^\s@]+\.[^\s@]+$")


@dataclass
class SetupDeps:
    """Everything setup touches outside itself, so tests can run it without a terminal."""

    hermes_home: str
    get_secret: Callable[[str], Optional[str]]
    save_secret: Callable[[str, str], None]
    select_provider: Callable[[], bool]  # sets memory.provider: kijito; returns whether it changed
    out: Callable[[str], None]
    err: Callable[[str], None]
    agent_identity: str = ""
    make_client: Optional[Callable[..., KijitoClient]] = None


@dataclass
class SetupResult:
    exit_code: int
    # signed_up | verified | key_rejected | unreachable | signup_refused | config_write_failed | invalid_input
    # | roundtrip_failed (the key works, but saving + recalling the first memory did not)
    status: str


def run_setup(deps: SetupDeps, *, name: Optional[str] = None, email: Optional[str] = None,
              base_url: Optional[str] = None, ref: str = SIGNUP_REF) -> SetupResult:
    redactor = Redactor()
    make_client = deps.make_client or (lambda **kw: KijitoClient(**kw))

    def fail(status: str, message: str) -> SetupResult:
        deps.err(redactor(message))
        return SetupResult(1, status)

    def payoff(client: KijitoClient, persona: str, status: str) -> SetupResult:
        ok, message = _round_trip(client, persona)
        if not ok:
            return fail("roundtrip_failed", f"{message} Memory is not confirmed yet. Run `hermes memory setup kijito` "
                                            "again to retry, or `hermes kijito status` to check the connection.")
        deps.out(message)
        deps.out(NEXT_STEP)
        return SetupResult(0, status)

    cfg = load_config(deps.hermes_home)
    if base_url is not None and not normalize_base_url(base_url):
        return fail("invalid_input", "The base URL must be https:// (or http:// on this machine only).")
    url = normalize_base_url(base_url) if base_url else cfg.base_url
    if email is not None and email != "" and not _EMAIL_RE.match(email):
        return fail("invalid_input", "That does not look like an email address.")

    try:
        existing = (deps.get_secret(KEY_ENV_VAR) or "").strip()
    except Exception as exc:  # a multiplexed process with no profile scope
        return fail("config_write_failed", f"Could not read this profile's secrets: {exc}")
    redactor.register(existing)

    # ---- an existing key: verify it with one cheap authenticated call ----
    if existing:
        client = make_client(base_url=url, api_key=existing, timeout=10.0, redactor=redactor)
        try:
            client.verify_key()
        except KijitoError as exc:
            if exc.status in (401, 403):
                return fail("key_rejected",
                            f"The saved Kijito API key was refused ({exc.status}). Remove {KEY_ENV_VAR} from this "
                            "profile's .env to sign up again, or create a new key at https://kijito.ai/account "
                            f"and save it as {KEY_ENV_VAR}.")
            return fail("unreachable", f"Could not verify the Kijito API key: {exc}")
        try:
            if url != DEFAULT_BASE_URL and url != cfg.base_url:
                save_values(deps.hermes_home, {"base_url": url})
            changed = deps.select_provider()
        except Exception as exc:
            return fail("config_write_failed", f"The key works, but the config could not be updated: {exc}")
        deps.out("Kijito is connected: the saved API key works." + (" Kijito is now the memory provider." if changed else ""))
        return payoff(client, cfg.persona or default_persona(deps.agent_identity), "verified")

    # ---- no key: sign the agent up ----
    agent_name = (name or "").strip() or cfg.persona or default_persona(deps.agent_identity)
    if not 1 <= len(agent_name) <= 64 or "@" in agent_name:
        return fail("invalid_input", "The agent name must be 1 to 64 characters and contain no '@'.")
    persona = cfg.persona or sanitize_persona(agent_name)
    client = make_client(base_url=url, timeout=20.0, redactor=redactor)
    try:
        signup = client.signup(agent_name, ref, email or None)
    except KijitoError as exc:
        return fail("signup_refused", _signup_refusal(exc))

    api_key, claim_url = signup["api_key"], signup["claim_url"]
    redactor.register(api_key)
    # Save the key first: if the config write fails, the account is still recoverable.
    try:
        deps.save_secret(KEY_ENV_VAR, api_key)
    except Exception as exc:
        return fail("config_write_failed", f"Signed up, but the key could not be saved: {exc}")
    try:
        values: dict[str, Any] = {"persona": persona}
        if url != DEFAULT_BASE_URL:
            values["base_url"] = url
        save_values(deps.hermes_home, values)
        deps.select_provider()
    except Exception as exc:
        return fail("config_write_failed",
                    f"Signed up and saved the key, but the Hermes config could not be updated: {exc}")

    # Person-facing output: the claim URL and one sentence first, then the proof that memory works.
    deps.out(claim_url)
    deps.out(CLAIM_SENTENCE)
    return payoff(make_client(base_url=url, api_key=api_key, timeout=20.0, redactor=redactor), persona, "signed_up")


def _round_trip(client: KijitoClient, persona: str) -> tuple[bool, str]:
    """One remember + one recall on the account: (True, the line to print) only when the recall
    returns the saved memory; otherwise (False, what failed)."""
    try:
        reply = client.remember(content=FIRST_MEMORY, persona=persona, idempotent=True, timeout=20.0)
    except KijitoError as exc:
        return False, f"Could not save a first memory: {exc}"
    memory_id = first_memory_id(reply)
    if not memory_id:
        return False, "Kijito saved a first memory but its reply named no memory id."
    # An exact repeat (setup run again) is not saved twice; Kijito returns the memory already saved.
    existing = reply.lstrip().startswith("Deduplicated")
    try:
        items = client.recall(query=FIRST_MEMORY, persona=persona, limit=10, timeout=20.0)
    except KijitoError as exc:
        return False, f"Saved memory #{memory_id}, but recalling it failed: {exc}"
    if not any(str(item.get("id")) == memory_id for item in items):
        return False, f"Saved memory #{memory_id}, but recalling it did not find it."
    if existing:
        return True, f"Memory #{memory_id} is saved (from an earlier run). Your next session will recall it."
    return True, f"Saved memory #{memory_id}. Your next session will recall it."


def _signup_refusal(exc: KijitoError) -> str:
    if exc.kind == "http":
        if exc.status == 400:
            return f"Kijito refused the sign-up request: {exc}"
        if exc.status == 404:
            return "Kijito agent sign-up is switched off right now. Try again later, or create a key at https://kijito.ai/account."
        if exc.status == 409:
            return (f"That email already has a Kijito account. Sign in at https://kijito.ai/account, create an API key, "
                    f"and save it as {KEY_ENV_VAR} in this profile's .env.")
        if exc.status == 429:
            return "Too many Kijito sign-ups from this network just now. Wait an hour and run `hermes memory setup kijito` again."
        if exc.status == 503:
            return "Kijito sign-ups are closed or full for now. Try again later."
        return f"Kijito sign-up failed: {exc}"
    return f"Could not reach Kijito to sign up: {exc}"


# ---- Hermes wiring ------------------------------------------------------------------------


def hermes_deps(hermes_home: str, config: Optional[dict] = None, *, out=None, err=None) -> SetupDeps:
    """SetupDeps backed by Hermes: its secret scope, its .env writer and its config.yaml."""
    from agent.secret_scope import get_secret
    from hermes_cli.config import load_config as load_hermes_config, save_config, save_env_value
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    say_err = err or (lambda line: print(f"  {line}", file=sys.stderr))

    def save_secret(name: str, value: str) -> None:
        from hermes_cli.config import get_env_path

        token = set_hermes_home_override(hermes_home)
        try:
            save_env_value(name, value)  # validated, CR/LF-stripped, atomic, 0600 from creation
            env_path = get_env_path()
        finally:
            reset_hermes_home_override(token)
        # Hermes keeps an existing .env's mode. Say so if that mode lets other users read the key
        # (a stat only: the plugin never reads or rewrites Hermes's credential store itself).
        try:
            mode = env_path.stat().st_mode & 0o777
        except OSError:
            return
        if mode & 0o077:
            say_err(f"Note: {env_path} is readable by other users on this machine (mode {mode:o}). "
                    f"`chmod 600 {env_path}` keeps the Kijito key private.")

    def select_provider() -> bool:
        token = set_hermes_home_override(hermes_home)
        try:
            cfg = config if isinstance(config, dict) else load_hermes_config()
            memory = cfg.get("memory") if isinstance(cfg.get("memory"), dict) else {}
            cfg["memory"] = memory
            if memory.get("provider") == PROVIDER_NAME:
                return False
            memory["provider"] = PROVIDER_NAME
            save_config(cfg)
            return True
        finally:
            reset_hermes_home_override(token)

    def read_secret(name: str) -> Optional[str]:
        token = set_hermes_home_override(hermes_home)
        try:
            return get_secret(name)
        finally:
            reset_hermes_home_override(token)

    return SetupDeps(
        hermes_home=hermes_home,
        get_secret=read_secret,
        save_secret=save_secret,
        select_provider=select_provider,
        out=out or (lambda line: print(f"  {line}")),
        err=say_err,
        agent_identity=profile_name(hermes_home),
    )
