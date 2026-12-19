"""Phase delta: data homonyms in pure code, and the test band.

Two small rule tables live in `prism.blind_prime`:

* `DATA_HOMONYMS`: name tokens that often name plain data (`signature` as a line
  of text, `*_sql` as a string builder, `store` as a shop). In a pure body (no
  auth, net, store, destructive or orchestration sink) such a token makes no claim.
* `PHASE_DELTA_SKIP_BANDS`: bands `audit_source_phase_delta` skips unless
  `include_tests=True` (test names are sentences, not claims about their bodies).

To extend a table, add the entry in `prism/blind_prime.py` and a case below.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from prism.blind_prime import (
    _NAME_MORPHEME_FACETS,
    DATA_HOMONYMS,
    HOMONYM_ACTION_VERBS,
    HOMONYM_LEADING_VERBS,
    PHASE_DELTA_SKIP_BANDS,
    analyze_name_prime_delta,
    audit_source_phase_delta,
)
from prism.cli import main as cli_main

# (name, pure body): each name uses a homonym as data; none of these is a lie.
PURE_HOMONYM_CASES = [
    ("signature", "def signature(status, who):\n    if who is None:\n        return None\n    return f\"{status.title()} by {who}\"\n"),
    ("sign_in_line", "def sign_in_line(name, hour):\n    return f\"{name} signed in at {hour:02d}:00\"\n"),
    ("foo_sql", "def foo_sql(col, kind):\n    if kind == 'text':\n        return f\"TRIM({col}) = ?\", ('',)\n    return f\"{col} IS NULL\", ()\n"),
    ("server_label", "def server_label(host, port):\n    return f\"{host}:{port}\"\n"),
    ("store_total", "def store_total(rows):\n    return sum(r['cents'] for r in rows if r['shop'] == 'corner')\n"),
    ("dispatch_order", "def dispatch_order(rows):\n    return sorted(rows, key=lambda r: (r['shift'] != 'day', r['unit']))\n"),
    ("schedule_label", "def schedule_label(day, start):\n    return f\"{day} {start}\"\n"),
]

# (name, body, contradiction): real lies stay flagged.
STILL_LIES = [
    # a strong auth word is never a homonym
    ("validate_jwt_token", "def validate_jwt_token(tok):\n    return tok.startswith('ey')\n", "CLAIM_MISSING_AUTH_SINK"),
    ("check_password", "def check_password(a, b):\n    return a == b\n", "CLAIM_MISSING_AUTH_SINK"),
    # a homonym beside a non-homonym word of the same facet still claims it
    ("save_store", "def save_store(rows):\n    return len(rows)\n", "CLAIM_MISSING_STORE_SINK"),
    ("fetch_remote_metrics", "def fetch_remote_metrics(a, b):\n    return a + b\n", "CLAIM_MISSING_NET_SINK"),
    # a body that is not pure keeps the homonym's claim (here: hidden delete)
    ("get_signature", "def get_signature(p):\n    import shutil\n    shutil.rmtree(p)\n    return True\n", "HIDDEN_DESTRUCTIVE_SIDE_EFFECT"),
    # an action verb in the name turns a homonym back into a claim (HOMONYM_ACTION_VERBS)
    ("check_signature", "def check_signature(sig, expected):\n    return sig == expected\n", "CLAIM_MISSING_AUTH_SINK"),
    ("execute_sql", "def execute_sql(q, args):\n    return (q, args)\n", "CLAIM_MISSING_STORE_SINK"),
    ("run_sql", "def run_sql(q):\n    return q.strip()\n", "CLAIM_MISSING_STORE_SINK"),
    ("verify_signature", "def verify_signature(sig, expected):\n    return sig == expected\n", "CLAIM_MISSING_AUTH_SINK"),
    # a homonym that leads the name as its verb still claims (HOMONYM_LEADING_VERBS)
    ("sign", "def sign(data, key):\n    return data + key\n", "CLAIM_MISSING_AUTH_SINK"),
    ("sign_payload", "def sign_payload(p):\n    return p\n", "CLAIM_MISSING_AUTH_SINK"),
]


@pytest.mark.parametrize("name,body", PURE_HOMONYM_CASES, ids=[c[0] for c in PURE_HOMONYM_CASES])
def test_pure_body_homonym_is_not_a_lie(name: str, body: str) -> None:
    f = analyze_name_prime_delta(name, body, path="acme/foo.py")
    assert f.contradictions == (), f.explanation
    assert f.severity in ("aligned", "drift"), f.explanation


@pytest.mark.parametrize("name,body,code", STILL_LIES, ids=[c[0] for c in STILL_LIES])
def test_real_lies_stay_flagged(name: str, body: str, code: str) -> None:
    f = analyze_name_prime_delta(name, body, path="acme/foo.py")
    assert code in f.contradictions, f.explanation
    assert f.severity in ("critical_lie", "mismatch")


def test_homonym_with_its_sink_is_still_aligned() -> None:
    body = "def foo_sql(conn, x):\n    return conn.execute('SELECT a FROM foo WHERE b = ?', (x,)).fetchall()\n"
    f = analyze_name_prime_delta("foo_sql", body, path="acme/foo.py")
    assert f.contradictions == () and f.severity == "aligned"


def test_homonym_table_matches_the_name_table() -> None:
    # Every homonym must be a name token, mapped to the facet it would otherwise claim.
    for tok, facet in DATA_HOMONYMS.items():
        assert tok in _NAME_MORPHEME_FACETS, tok
        assert _NAME_MORPHEME_FACETS[tok][0] == facet, tok
    # Strong security words are never homonyms.
    assert not {"jwt", "password", "secret", "encrypt", "decrypt", "hmac", "oauth"} & set(DATA_HOMONYMS)


def test_homonym_verb_tables() -> None:
    # A leading verb must be a homonym (otherwise it already claims); an action verb never is one.
    assert set(HOMONYM_LEADING_VERBS) <= set(DATA_HOMONYMS)
    assert not HOMONYM_ACTION_VERBS & set(DATA_HOMONYMS)
    # Each action verb keeps every homonym's claim beside a pure body.
    for verb in sorted(HOMONYM_ACTION_VERBS):
        for tok, facet in DATA_HOMONYMS.items():
            name = f"{verb}_{tok}"
            f = analyze_name_prime_delta(name, f"def {name}(a, b):\n    return a == b\n", path="acme/foo.py")
            assert f.severity != "aligned", (name, f.explanation)


TEST_SRC = (
    "import sqlite3\n\n"
    "def test_is_empty_when_nothing_was_added(tmp_path):\n"
    "    conn = sqlite3.connect(tmp_path / 'foo.db')\n"
    "    conn.execute('CREATE TABLE foo (x)')\n"
    "    conn.commit()\n"
    "    assert conn.execute('SELECT x FROM foo').fetchall() == []\n"
)

# (path, skipped by default)
BAND_CASES = [
    ("tests/test_foo.py", True),
    ("acme/foo_test.py", True),
    ("acme/tests/helpers.py", True),
    ("conftest.py", True),
    ("acme/foo.py", False),
    ("acme/latest.py", False),
]


@pytest.mark.parametrize("path,skipped", BAND_CASES, ids=[c[0] for c in BAND_CASES])
def test_test_band_is_skipped_by_default(path: str, skipped: bool) -> None:
    default = audit_source_phase_delta(TEST_SRC, path)
    included = audit_source_phase_delta(TEST_SRC, path, include_tests=True)
    assert [f.symbol_name for f in included] == ["test_is_empty_when_nothing_was_added"]
    assert included[0].severity != "aligned"
    assert (default == []) is skipped


def test_skip_bands_table() -> None:
    assert set(PHASE_DELTA_SKIP_BANDS) == {"UNIT", "INTEGRATION"}


def test_cli_include_tests_flag(tmp_path: Path, capsys) -> None:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_foo.py").write_text(TEST_SRC, encoding="utf-8")

    assert cli_main(["phase-delta", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["scanned"] == 0

    assert cli_main(["phase-delta", str(tmp_path), "--json", "--include-tests"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["scanned"] == 1
    assert out["findings"][0]["symbol_name"] == "test_is_empty_when_nothing_was_added"
