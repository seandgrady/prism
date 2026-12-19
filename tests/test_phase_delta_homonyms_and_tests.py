"""Phase delta: data homonyms in pure code, and the test band.

Two small rule tables live in `prism.blind_prime`:

* `DATA_HOMONYMS`: name tokens that can name plain data, in three forms only
  (`signature` as a noun, `sign_in` as a noun phrase, a name ending `_sql` that
  builds text). In a pure body (no auth, net, store, destructive or orchestration
  sink) such a token in its data form makes no claim; every other name keeps it.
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
    ("SignatureLine", "def SignatureLine(who):\n    return f\"Signed: {who}\"\n"),
    ("get_sign_in_sheet", "def get_sign_in_sheet(rows):\n    return [r for r in rows if r]\n"),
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
    # a homonym outside its data form still claims
    ("sign", "def sign(data, key):\n    return data + key\n", "CLAIM_MISSING_AUTH_SINK"),
    ("sign_payload", "def sign_payload(p):\n    return p\n", "CLAIM_MISSING_AUTH_SINK"),
    ("sign_in", "def sign_in(user):\n    return user\n", "CLAIM_MISSING_AUTH_SINK"),
    ("sql_where", "def sql_where(col):\n    return f\"{col} IS NULL\"\n", "CLAIM_MISSING_STORE_SINK"),
    ("save_sql", "def save_sql(col):\n    return f\"{col} IS NULL\"\n", "CLAIM_MISSING_STORE_SINK"),
]


# Differential table against the base phase-delta (before any homonym relief). Each row is
# (name, pure body, finding before the relief, finding now), a finding being (severity, codes).
# The relief covers only three forms: `signature` as a noun, `sign_in` as a noun phrase and a
# name ending `_sql`. Every other row must read exactly as it did before: `store`, `server`,
# `dispatch`, `schedule`, a leading `sign` and other verbs keep their claim.
_STORE = ("mismatch", ("CLAIM_MISSING_STORE_SINK",))
_NET = ("mismatch", ("CLAIM_MISSING_NET_SINK",))
_AUTH_LIE = ("critical_lie", ("CLAIM_MISSING_AUTH_SINK",))
_STORE_LIE = ("critical_lie", ("CLAIM_MISSING_STORE_SINK",))
_ALIGNED = ("aligned", ())
BASE_DIFFERENTIAL = [
    # not a named homonym form: unchanged
    ("store_user", "def store_user(u):\n    return u\n", _STORE, _STORE),
    ("store_value", "def store_value(v):\n    return v\n", _STORE, _STORE),
    ("store_total", "def store_total(rows):\n    return sum(rows)\n", _STORE, _STORE),
    ("start_server", "def start_server(host, port):\n    return (host, port)\n", _NET, _NET),
    ("server_label", "def server_label(host, port):\n    return f\"{host}:{port}\"\n", _NET, _NET),
    ("schedule_job", "def schedule_job(job):\n    return job\n", ("mismatch", ()), ("mismatch", ())),
    ("dispatch_event", "def dispatch_event(ev):\n    return ev\n", ("mismatch", ()), ("mismatch", ())),
    ("send_mail", "def send_mail(to, body):\n    return (to, body)\n", _NET, _NET),
    ("write_row", "def write_row(row):\n    return row\n", _STORE, _STORE),
    ("sign", "def sign(data, key):\n    return data + key\n", _AUTH_LIE, _AUTH_LIE),
    ("sign_in", "def sign_in(user):\n    return user\n", _AUTH_LIE, _AUTH_LIE),
    ("sign_up", "def sign_up(user):\n    return user\n", _AUTH_LIE, _AUTH_LIE),
    ("sign_out", "def sign_out(user):\n    return user\n", _AUTH_LIE, _AUTH_LIE),
    ("sign_label", "def sign_label(x):\n    return '+' if x >= 0 else '-'\n", _AUTH_LIE, _AUTH_LIE),
    ("sql_where", "def sql_where(col):\n    return f\"{col} IS NULL\"\n", _STORE_LIE, _STORE_LIE),
    ("run_sql", "def run_sql(q):\n    return q.strip()\n", _STORE_LIE, _STORE_LIE),
    ("check_signature", "def check_signature(a, b):\n    return a == b\n", _AUTH_LIE, _AUTH_LIE),
    # the three named homonym forms, used as data in a pure body: relieved
    ("signature_text", "def signature_text(name, day):\n    return f\"Signed by {name} on {day}\"\n", _AUTH_LIE, _ALIGNED),
    ("sign_in_label", "def sign_in_label(name, hour):\n    return f\"{name} signed in at {hour:02d}:00\"\n", _AUTH_LIE, _ALIGNED),
    ("build_where_sql", "def build_where_sql(col):\n    return f\"{col} IS NULL\"\n", _STORE_LIE, _ALIGNED),
    # already aligned before (the SELECT text itself reads as a store prime): unchanged
    ("build_select_sql", "def build_select_sql(table, col):\n    return f\"SELECT {col} FROM {table}\"\n", _ALIGNED, _ALIGNED),
]


@pytest.mark.parametrize("name,body,before,now", BASE_DIFFERENTIAL, ids=[c[0] for c in BASE_DIFFERENTIAL])
def test_relief_differs_from_base_only_on_named_homonyms(name: str, body: str, before, now) -> None:
    f = analyze_name_prime_delta(name, body, path="acme/foo.py")
    assert (f.severity, tuple(f.contradictions)) == now, f.explanation
    named_form = name in ("signature_text", "sign_in_label", "build_where_sql")
    assert (now == before) is not named_form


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
    # The relief covers only the three named homonyms; an action verb is never one.
    assert set(DATA_HOMONYMS) == {"signature", "sign", "sql"}
    assert not HOMONYM_ACTION_VERBS & set(DATA_HOMONYMS)
    # Each action verb keeps every homonym's claim beside a pure body, in its data form too.
    for verb in sorted(HOMONYM_ACTION_VERBS):
        for form in ("signature", "sign_in_label", "foo_sql"):
            name = f"{verb}_{form}"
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
