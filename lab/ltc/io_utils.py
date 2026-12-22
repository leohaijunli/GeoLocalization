"""Small frozen-json helpers shared by the LTC simulation scripts."""

from __future__ import annotations

from hashlib import file_digest
import json


def fingerprint(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(out, payload):
    with out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")
