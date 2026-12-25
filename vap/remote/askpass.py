"""Answers ssh's own questions during a sign-in from the web page."""

import os
import sys
from collections.abc import Mapping
from pathlib import Path

TARGET = "VAP_ASKPASS_TARGET"
SECRET = "VAP_ASKPASS_SECRET"
TRUST = "VAP_ASKPASS_TRUST"
NOTE = "VAP_ASKPASS_NOTE"


def answer(question: str, env: Mapping[str, str]) -> str | None:
    text = question.lower()
    if "yes/no" in text:
        trusted = env.get(TRUST)
        if trusted and trusted in question:
            return trusted
        if env.get(NOTE):
            Path(env[NOTE]).write_text(question, encoding="utf-8")
        return "no"
    # A jump host on the way asks through the same program.
    target = env.get(TARGET, "").lower()
    if target and target in text and "password" in text and "new password" not in text:
        return env.get(SECRET) or None
    return None


def main() -> None:
    reply = answer(" ".join(sys.argv[1:]), os.environ)
    if reply is None:
        raise SystemExit(1)
    sys.stdout.buffer.write(reply.encode("utf-8") + b"\n")


if __name__ == "__main__":
    main()
