"""scan_non_atomic_writes counting: decorators, `with <sqlite3 connection>:`, exclusive branches."""

from __future__ import annotations

from prism.autocomplete import scan_non_atomic_writes
from prism.skeleton import extract_skeleton


def _scan(src: str, path: str = "acme/store.py") -> list[dict]:
    return scan_non_atomic_writes({path: src}, {path: extract_skeleton(src, path)})


def test_decorated_def_line_is_not_counted_as_a_write() -> None:
    src = (
        "import acme\n"
        "\n"
        "@acme.route('/foo/<key>')\n"
        "def delete_foo(key):\n"
        "    acme.delete_foo(key)\n"
        "    return key\n"
    )
    assert _scan(src) == []


def test_multi_line_decorator_is_skipped_too() -> None:
    src = (
        "import acme\n"
        "\n"
        "@acme.route(\n"
        "    '/foo/<key>',\n"
        ")\n"
        "@acme.audited\n"
        "def delete_foo(key):\n"
        "    acme.delete_foo(key)\n"
    )
    assert _scan(src) == []


def test_with_sqlite3_connection_param_is_a_transaction() -> None:
    src = (
        "import sqlite3\n"
        "\n"
        "def replace_foo(db: sqlite3.Connection, rows):\n"
        "    with db:\n"
        "        db.execute('DELETE FROM foo WHERE k = ?', (1,))\n"
        "        db.executemany('INSERT INTO foo VALUES (?, ?)', rows)\n"
        "        db.execute('UPDATE bar SET done = 1')\n"
    )
    assert _scan(src) == []


def test_with_local_sqlite3_connect_is_a_transaction() -> None:
    src = (
        "import sqlite3\n"
        "\n"
        "def replace_foo(path, rows):\n"
        "    db = sqlite3.connect(path)\n"
        "    with db:\n"
        "        db.execute('DELETE FROM foo')\n"
        "        db.executemany('INSERT INTO foo VALUES (?)', rows)\n"
    )
    assert _scan(src) == []


def test_with_unknown_name_is_still_not_a_transaction() -> None:
    src = (
        "def replace_foo(db, lock, rows):\n"
        "    with lock:\n"
        "        db.execute('DELETE FROM foo')\n"
        "        db.executemany('INSERT INTO foo VALUES (?)', rows)\n"
    )
    found = _scan(src)
    assert len(found) == 1 and found[0]["write_calls"] == 2


def test_exclusive_branches_count_the_larger_branch_not_the_sum() -> None:
    src = (
        "import acme\n"
        "\n"
        "def foo(fast, rows):\n"
        "    if fast:\n"
        "        acme.upsert_foo(rows)\n"
        "    elif rows:\n"
        "        acme.upsert_foo(rows[:1])\n"
        "    else:\n"
        "        acme.upsert_foo([])\n"
    )
    assert _scan(src) == []


def test_exclusive_branches_keep_a_real_multi_write_branch() -> None:
    src = (
        "def foo(cur, fast):\n"
        "    if fast:\n"
        "        cur.execute('UPDATE foo SET a = 1')\n"
        "        cur.execute('INSERT INTO bar VALUES (1)')\n"
        "    else:\n"
        "        cur.execute('DELETE FROM foo')\n"
    )
    found = _scan(src)
    assert len(found) == 1 and found[0]["write_calls"] == 2


def test_if_without_else_still_sums() -> None:
    src = (
        "def foo(cur, fast):\n"
        "    cur.execute('DELETE FROM foo')\n"
        "    if fast:\n"
        "        cur.execute('INSERT INTO foo VALUES (1)')\n"
    )
    found = _scan(src)
    assert len(found) == 1 and found[0]["write_calls"] == 2


def test_finding_says_caller_transactions_are_not_checked() -> None:
    src = (
        "def foo(cur):\n"
        "    cur.execute('UPDATE foo SET a = 1')\n"
        "    cur.execute('INSERT INTO bar VALUES (1)')\n"
    )
    found = _scan(src)
    assert len(found) == 1
    assert found[0]["caller_transactions"] == "not_checked"
    assert "caller transactions not checked" in found[0]["detail"]
