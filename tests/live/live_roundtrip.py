"""ONE live round trip against production Kijito, through this provider's own code. Run by hand only:

    python tests/live/live_roundtrip.py --scratch DIR

Signs up a throwaway agent (ref "hermes-test") through setup, which also saves and recalls its first
memory, then: kijito_startup, remember, recall, correct, recall (the correction comes back, the
original does not), get, auto-recall, fade, kijito_update (a new current-state note, edited in place
with and without its id, another memory's id refused, shown by kijito_startup), then the automatic
catch-up of a new conversation (it must open with the note's id). Finally it declines the account
through the claim secret (deleting it) and checks the key is refused.

The API key and the claim secret are written only to 0600 files in DIR, never printed, and the
files are deleted at the end. Prints statuses only. Uses one sign-up (Kijito allows 3 an hour per
network); a failed sign-up stops the run.
"""

from __future__ import annotations

import argparse
import datetime
import importlib
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests"))


def load_plugin():
    import conftest  # noqa: F401  (stubs or real Hermes, and a throwaway HERMES_HOME)
    return sys.modules["hermes_kijito_under_test"]


def write_secret(path: Path, value: str) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as handle:
        handle.write(value)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    args = ap.parse_args()
    scratch = Path(args.scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    key_file, claim_file = scratch / "live-key", scratch / "live-claim"
    for f in (key_file, claim_file):
        if f.exists():
            print(f"refusing: {f} exists")
            return 2

    plugin = load_plugin()
    setup = importlib.import_module("hermes_kijito_under_test._setup")
    client_mod = importlib.import_module("hermes_kijito_under_test._client")
    home = Path(os.environ["HERMES_HOME"])
    report: list[tuple[str, str]] = []

    def step(name: str, outcome: str) -> None:
        report.append((name, outcome))
        print(f"{name}: {outcome}", flush=True)

    # ---- 1. sign up, through run_setup (key and claim URL go to 0600 files only) ----
    agent_name = f"hermes-plugin-test-{datetime.date.today().isoformat()}"
    secrets: dict[str, str] = {}
    claim_lines: list[str] = []
    deps = setup.SetupDeps(hermes_home=str(home), get_secret=secrets.get,
                           save_secret=lambda k, v: (secrets.__setitem__(k, v), write_secret(key_file, v)),
                           select_provider=lambda: True, out=claim_lines.append,
                           err=lambda line: print(f"setup error: {line}"), agent_identity="")
    result = setup.run_setup(deps, name=agent_name, ref="hermes-test")
    step("signup", result.status)
    # A failed first-memory round trip still created the account: carry on, so it is declined below.
    if result.status not in ("signed_up", "roundtrip_failed") or not claim_lines:
        return 1
    claim_url = claim_lines[0]
    write_secret(claim_file, claim_url)
    claim_secret = claim_url.split("#", 1)[1]
    key = secrets["KIJITO_API_KEY"]
    step("claim_url_shape", "ok" if claim_url.startswith("https://kijito.ai/claim#") else "unexpected")
    step("output_lines", f"{len(claim_lines)} (claim URL, one sentence, provider, saved memory id, next step)")
    step("setup payoff", claim_lines[3] if len(claim_lines) > 3 else "missing (see setup error above)")

    try:
        os.environ["KIJITO_API_KEY"] = key
        provider = plugin.KijitoMemoryProvider()
        provider.initialize("live-1", platform="cli", hermes_home=str(home), agent_context="primary")
        persona = provider._persona
        step("persona", persona)

        def tool(name, payload):
            out = json.loads(provider.handle_tool_call(name, payload, hermes_home=str(home)))
            assert key not in json.dumps(out)
            if not out.get("ok"):  # the error class only, never memory text
                step(f"{name} error", f"kind={out.get('kind')} status={out.get('status')} reason={out.get('reason')}")
            return out

        out = tool("kijito_startup", {})
        step("startup (MCP)", f"ok={out['ok']} chars={len(out.get('result', ''))}")

        out = tool("kijito_remember", {"content": "The hermes-kijito live test deploy port is 7401.", "importance": 0.5})
        original = out.get("id")
        step("remember", f"ok={out['ok']} id={'present' if original else 'missing'}")

        query = "hermes-kijito live test deploy port"
        out = tool("kijito_recall", {"query": query})
        step("recall #1", f"ok={out['ok']} original_found={original in out.get('ids', [])} count={out.get('count')}")

        out = tool("kijito_correct", {"id": original, "content": "The hermes-kijito live test deploy port is 7402, not 7401."})
        corrected = out.get("id")
        step("correct", f"ok={out['ok']} new_id={'present' if corrected else 'missing'} differs={corrected != original}")

        out = tool("kijito_recall", {"query": query})
        ids = out.get("ids", [])
        text = out.get("result", "")
        step("recall #2", f"ok={out['ok']} correction_found={corrected in ids} original_found={original in ids} "
                          f"mentions_7402={'7402' in text}")

        out = tool("kijito_get", {"id": corrected})
        step("get", f"ok={out['ok']} mentions_7402={'7402' in out.get('result', '')}")

        provider.on_turn_start(1, "what is the live test deploy port", author_id=None)
        injected = provider.prefetch("what is the live test deploy port")
        step("auto-recall", f"injected={'<kijito-memories>' in injected} mentions_7402={'7402' in injected} "
                            f"catch_up={'<kijito-catch-up>' in injected} chars={len(injected)}")

        out = tool("kijito_fade", {"id": corrected})
        step("fade", f"ok={out['ok']}")

        # kijito_update: a current-state note, designated, then edited in place; any other id refused
        out = tool("kijito_update", {"content": "CURRENT STATE: hermes-kijito live test, first note. Next: decline."})
        note = out.get("id")
        step("update (new note)", f"ok={out['ok']} id={'present' if note else 'missing'} created={out.get('created')} "
                                  f"designated={out.get('designated')}")
        out = tool("kijito_update", {"id": note, "content": "CURRENT STATE: hermes-kijito live test, edited in place. "
                                                            "Next: decline."})
        step("update (edit in place, with the id)", f"ok={out['ok']} same_id={out.get('id') == note} "
                                                    f"created={out.get('created')}")
        out = tool("kijito_update", {"id": corrected, "content": "CURRENT STATE: this must not land."})
        step("update (another memory's id)", f"refused={out.get('reason') == 'not_current_state_note'} "
                                             f"names_note={f'[{note}]' in out.get('error', '')}")
        out = tool("kijito_update", {"content": "CURRENT STATE: hermes-kijito live test, edited again without the id. "
                                                "Next: decline."})
        step("update (edit in place, no id)", f"ok={out['ok']} same_id={out.get('id') == note} created={out.get('created')}")
        out = tool("kijito_startup", {})
        text = out.get("result", "")
        step("startup shows the note", f"edited_text={'edited again without the id' in text} id_shown={f'[{note}]' in text}")

        # the automatic catch-up of a NEW conversation (prefetch) opens with the note, within startup_max_chars
        provider.on_session_switch("live-2", reset=True)
        provider.on_turn_start(1, "where were we", author_id=None)
        injected = provider.prefetch("where were we")
        if "<kijito-catch-up>" not in injected:  # a slow catch-up is injected on the next turn instead
            time.sleep(8)
            provider.on_turn_start(2, "where were we", author_id=None)
            injected = provider.prefetch("where were we")
        catch_up = injected.split("</kijito-catch-up>")[0]
        lines = catch_up.split("\n")
        step("auto catch-up names the note", f"lead_line={len(lines) > 2 and lines[2] == f'Current-state note: [{note}]'} "
                                             f"note_text={'edited again without the id' in catch_up} "
                                             f"chars={len(catch_up) + len('</kijito-catch-up>')}")
    finally:
        # ---- decline the account (deletes it), then prove the key is dead ----
        req = urllib.request.Request(
            "https://api.kijito.ai/api/account-claim/decline", data=json.dumps({"secret": claim_secret}).encode(),
            headers={"Content-Type": "application/json", "User-Agent": client_mod.USER_AGENT}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read() or b"{}")
                step("decline", f"{resp.status} deleted={body.get('deleted')}")
        except urllib.error.HTTPError as err:
            step("decline", f"{err.code}")
        try:
            client_mod.KijitoClient(api_key=key, timeout=20).verify_key()
            step("key after decline", "still works (unexpected)")
        except client_mod.KijitoError as exc:
            step("key after decline", f"{exc.status}")
        os.environ.pop("KIJITO_API_KEY", None)
        for f in (key_file, claim_file):
            f.unlink(missing_ok=True)
        step("scratch secret files removed", str(not key_file.exists() and not claim_file.exists()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
