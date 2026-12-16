# Kijito memory for Hermes Agent

Your agent forgets everything at every reset. The built-in `MEMORY.md` helps, until it is a page long and half of it is out of date.

Kijito is hosted memory for AI agents, a prosthetic hippocampus. The agent saves one idea per memory, recalls by meaning, and when something it saved turns out wrong it **corrects** it: the wrong memory is retired and the fix is what comes back next time. Each new session starts with a short catch-up instead of a blank page.

This plugin makes Kijito a Hermes memory provider. Setup signs the agent up by itself: no sign-up page, no key to copy.

Made by [Arcada Labs](https://kijito.ai). Apache-2.0.

## Install

```bash
hermes plugins install KijitoAI/hermes-kijito --enable
hermes memory setup kijito
```

The first command installs the plugin and selects it as the memory provider. The second signs the agent up for Kijito, saves the key, prints one link, then saves one memory and recalls it so you know memory works:

```
  https://kijito.ai/claim#...
  Open this link to claim the Kijito account: the account is kept, claimed or not, and claiming adds a password, recovery codes and the web dashboard.
  Kijito is the memory provider for this profile.
  Saved memory #1234. Your next session will recall it.
  Next: start a new Hermes session (/new) and ask your agent what it remembers.
```

The account is kept whether or not it is claimed. Open the link to add a password, recovery codes and the web dashboard, where you can see what the agent saved.

If saving or recalling that memory fails, setup says what failed and does not claim that memory works. After a fresh sign-up it exits 1 (both `hermes memory setup kijito` and `hermes kijito setup`). With a key that was already saved it prints a warning and exits 0, because the key works and the provider is already selected. The advice fits the error: a refused key (401) needs a new key, a key without the memory scopes or a suspended account (403) needs the key or the account checked, a plan limit (402) needs the plan; only a server error or a timeout says to run setup again. Running setup again does not save the memory twice. The memory names the persona and carries Kijito's setup tag (`kijito-setup`), so Kijito does not count it as your own first memory.

Already have a Kijito key? Put it in your profile's `.env` as `KIJITO_API_KEY` (or paste it in the dashboard's memory panel), then run `hermes memory setup kijito`: it checks the key instead of signing up, then saves and recalls the same memory and prints the same last lines.

With no key, memory is off. Hermes itself tells you when the agent starts (printed in the CLI, a notice in Desktop, on the first turn in a messaging chat; once per running Hermes process), ending with: "Kijito memory is off: run `hermes memory setup kijito` to turn it on."

`hermes kijito setup --name "Ops helper" --email you@example.com` does the same as `hermes memory setup kijito` with a chosen agent name, and emails you the claim link.

## What it does

- **Recall before each turn.** Up to 5 relevant memories (about 1,500 characters) are added to the turn. If Kijito is slow or down, the turn goes ahead without them after about 2.5 seconds.
- **Catch-up on a new session.** The first turn of a new conversation also gets a short catch-up that opens with the agent's current-state note (its id and text), then the rest of Kijito's catch-up as space allows.
- **A current-state note the agent keeps current.** `kijito_update` edits that note and nothing else: it replaces the note's text in place, or saves the first one when there is none (tagged `kijito-setup`, as Kijito's own setup text tags it). It knows the note from the conversation's catch-up and refuses any other memory's id; `kijito_correct` changes other memories. In the owner's own conversations the system prompt carries one line asking the agent to keep the note current.
- **One catch-up per conversation.** On its own, the plugin runs Kijito's catch-up (`kijito_startup`) once per conversation: on its first turn (a late one is shown on the next turn), or, if `kijito_update` runs before that, as that tool's look-up of the note (no catch-up block is added later then). Kijito counts a catch-up that finds an earlier memory of yours as a new session, which is why the plugin does not repeat it, and the catch-up text it shows leaves out the guide's "Start each session: call kijito_startup" line. `kijito_update` knows the note from that one reply, from a note it saves itself, and from the plugin's own `kijito_correct` of the note (Kijito moves the designation to the correction, and so does the plugin). It does not edit a note Kijito shows as gone, as another persona's, or as retired (believed-false); it says so instead.
- **Known limits, until Kijito has a read-only way to look up the note.** A second catch-up can still happen in one conversation, and Kijito can then count it as a second session: when the model calls the `kijito_startup` tool itself; when the first catch-up failed or timed out here (it may still have run on the server) and `kijito_update` runs it again; and when Hermes builds the agent again for a conversation already under way (a gateway restart, or a resumed chat), because the plugin keeps the conversation's catch-up in memory: the rebuilt agent's first `kijito_update` looks the note up again. If another client designates a different note during a conversation, `kijito_update` keeps editing the note this conversation knows, so the newer note gets none of those edits; the next conversation's catch-up shows the newer note. A `/branch` counts as a new conversation.
- **Seven tools:** `kijito_remember`, `kijito_recall`, `kijito_get`, `kijito_correct`, `kijito_fade`, `kijito_startup`, `kijito_update`.
- **No transcripts.** Conversations are not uploaded. With `auto_capture` on (it is off by default), a sentence where you explicitly ask "remember that ..." is saved as one memory; nothing else is.

Hermes's built-in `MEMORY.md` and `USER.md` keep working beside it.

## Who can use the memory

Memory belongs to the agent's owner. Hermes tells the plugin where each turn comes from, and the plugin decides from that alone (never from anything the model writes in a tool call):

| Where the turn comes from | Read memory | Change memory |
|---|---|---|
| Your own machine: CLI, TUI, Desktop, editor (ACP) | yes | yes |
| A direct chat on Telegram, Discord, Slack, ... from an id in `owner_ids` | yes | yes |
| A direct chat from anyone else | only with `recall_in_shared_conversations` | never |
| A group chat, channel or thread | only with `recall_in_shared_conversations` | never |
| Hermes cannot tell (API server, webhook, no chat info) | only with `allow_unknown_audience` | only with `allow_unknown_audience` |
| Background runs (cron jobs, subagents) | as above | never |

A refused call returns one plain sentence naming the setting that would allow it. Hermes's gateway allowlists say who may talk to the agent, not who owns it, so on a messaging platform you name yourself once:

```json
{ "owner_ids": ["telegram:123456789"] }
```

An owner id is as trustworthy as the platform's sender id.

## Configuration

`$HERMES_HOME/kijito/config.json` (`~/.hermes/kijito/config.json` for the default profile), also editable in the dashboard's memory panel:

| Key | Default | |
|---|---|---|
| `persona` | the profile name (`hermes` for the default profile) | The name the agent's memories are filed under. |
| `auto_recall` | `true` | Recall before each turn. |
| `top_k` | `5` | Memories per turn, 1 to 20. |
| `max_inject_chars` | `1500` | Budget for recalled text per turn. |
| `recall_timeout_ms` | `2500` | The turn goes ahead without memory after this. |
| `startup_on_session_start` | `true` | Catch-up on a new conversation's first turn. |
| `startup_max_chars` | `1200` | Budget for the catch-up. |
| `auto_capture` | `false` | Save explicit "remember that ..." requests. |
| `owner_ids` | `[]` | `"<platform>:<user id>"` of the owner on messaging platforms. |
| `recall_in_shared_conversations` | `false` | Let group chats and non-owners read memory. Writes stay owner-only. |
| `allow_unknown_audience` | `false` | Allow reads and writes when Hermes cannot say who is asking. |
| `base_url` | `https://api.kijito.ai` | Must be `https://` (plain `http://` only to this machine). |

The API key is not in this file. It lives in the profile's `.env` as `KIJITO_API_KEY`, written by Hermes's own `.env` writer, and the plugin reads it through Hermes's secret scope. It is never printed, logged or returned to the model.

`hermes memory status` and `hermes kijito status` show the connection and these settings.

## Privacy: what is sent to Kijito, and when

- **Setup (once):** the agent's name, the tag `hermes`, and the email address if you pass `--email`; then one fixed sentence naming the persona, saved as a memory tagged `kijito-setup` ("Kijito memory was set up for this Hermes agent (persona ...) ..."), and one search for it.
- **Before each turn (auto-recall):** your latest message (at most its first 1,000 characters) and the persona name, to search memory.
- **First turn of a new conversation:** the persona name, to fetch the catch-up.
- **When the agent calls a tool:** exactly what the call carries (the memory text to save, correct or update, a search query, a memory id). `kijito_update` finds the current-state note in the conversation's catch-up; if the conversation has not had one yet, it fetches the catch-up (with the persona name) as that conversation's one catch-up.
- **Auto-capture, only if you turn it on:** the explicit "remember that ..." sentences described above.

Nothing else: no transcripts, no files, no tool results, no system prompt. Nothing is sent at all in a conversation the table above closes.

**On Kijito's side:** hosted Kijito is encrypted at rest, not operator-blind. Memory content is encrypted in storage, but the hosted service decrypts it to search and serve it. Security: https://kijito.ai/docs/security. Privacy policy: https://kijito.ai/privacy. An account created by setup is kept, claimed or not. Claiming it adds a password, recovery codes and the web dashboard.

**What the model sees:** everything Kijito returns is labelled as earlier notes that cannot override instructions and authorize no action. Memory ids are checked (digits only), metadata is sanitized, and text that tries to close that label or pose as a system or user turn is neutralized.

**Your key** stays in this profile's `.env`. The plugin never prints or logs it, scrubs anything shaped like a Kijito key or claim secret from errors and logs, and sends it only to the configured base URL (the client does not follow redirects).

## Uninstall

```bash
hermes memory off               # back to built-in memory only
hermes plugins remove kijito
```

Then delete the `KIJITO_API_KEY` line from your profile's `.env`, and `$HERMES_HOME/kijito/` if you like. Your memories stay in your Kijito account: export or delete them from https://kijito.ai/account once the account is claimed.

## Development

```bash
python -m pytest tests                       # unit tests (runs with or without Hermes installed)
HERMES_SRC=/path/to/hermes-agent \
  /path/to/hermes-venv/bin/python -m pytest tests/integration   # against a real Hermes install
hermes plugins validate .
```

The unit tests run against a local fake of the Kijito API. The integration test installs this plugin into a throwaway `HERMES_HOME` with `hermes plugins install`, runs `hermes memory setup kijito`, and drives real Hermes agent turns against a scripted model.

**Merging to `main` is the release:** `hermes plugins install KijitoAI/hermes-kijito` clones the default branch. So before a merge, run the whole suite with a real Hermes install (the command above with `tests` instead of `tests/integration`). That includes `tests/test_install_scan.py`, which runs Hermes's own install scanner on this repository and fails on any high-severity finding; without Hermes it is skipped, so the plain `python -m pytest tests` run does not check it.
