"""``hermes kijito`` subcommands (shown while kijito is the active memory provider).

  hermes kijito setup [--name NAME] [--email ADDRESS] [--base-url URL]
      Signs this agent up for Kijito, or checks the saved key. Prints only the claim link.
  hermes kijito status
      Connection, persona and access settings. Never prints the key.
"""

from __future__ import annotations

import sys


def kijito_command(args) -> None:
    from hermes_constants import get_hermes_home

    home = str(get_hermes_home())
    sub = getattr(args, "kijito_command", None)
    if sub == "setup":
        from ._setup import hermes_deps, run_setup

        result = run_setup(hermes_deps(home), name=getattr(args, "name", None), email=getattr(args, "email", None),
                           base_url=getattr(args, "base_url", None))
        if result.exit_code == 0:
            print("  Start a new session to activate.")
        sys.exit(result.exit_code)
    if sub == "status":
        from agent.secret_scope import get_secret

        from ._status import status_summary

        for key, value in status_summary(home, get_secret).items():
            print(f"  {key}: {value}")
        return
    print("Usage: hermes kijito <setup|status>")


def register_cli(subparser) -> None:
    subs = subparser.add_subparsers(dest="kijito_command")
    setup = subs.add_parser("setup", help="Sign this agent up for Kijito, or check the saved key")
    setup.add_argument("--name", help="Agent name shown to the person who claims the account")
    setup.add_argument("--email", help="Optional: the person's email, to send them the claim link")
    setup.add_argument("--base-url", dest="base_url", help="Kijito API base URL (default https://api.kijito.ai)")
    subs.add_parser("status", help="Show Kijito connection and access settings")
    subparser.set_defaults(func=kijito_command)
