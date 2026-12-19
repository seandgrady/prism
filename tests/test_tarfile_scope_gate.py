"""The tarfile scope analyzer is skipped for sources that cannot bind a tarfile handle.

Every exact tarfile handle starts at an import, call or reflection that names the
``tarfile`` module, so a source with no ``tarfile`` text (after NFKC identifier
normalization) can never yield an exact extract call. Running the full scoped
analyzer on such a file is pure cost; these tests pin that it is skipped and that
findings are unchanged on a mixed corpus.
"""
from __future__ import annotations

import prism._defects_flow as flow_mod
from prism._defects_tarfile import analyze_tarfile_scopes
from prism.defects import scan_python_defects

_PLAIN = {
    "acme/foo.py": (
        "import os, re\n"
        "def foo(path):\n"
        "    m = re.match(r'(\\w+)', path)\n"
        "    return m.group(1) if m else os.path.basename(path)\n"
    ),
    "acme/bar.py": (
        "import zipfile\n"
        "def bar(arc, dest):\n"
        "    with zipfile.ZipFile(arc) as z:\n"
        "        z.extractall(dest)\n"
        "    return dest\n"
    ),
}

_CORPUS = {
    **_PLAIN,
    "acme/tar_list.py": (
        "import tarfile\n"
        "def names(arc):\n"
        "    with tarfile.open(arc) as t:\n"
        "        return t.getnames()\n"
    ),
    "acme/tar_bare.py": (
        "import tarfile\n"
        "def unpack(arc, dest):\n"
        "    with tarfile.open(arc) as t:\n"
        "        t.extractall(dest)\n"
        "        t.extract('a', dest)\n"
    ),
    "acme/tar_filtered.py": (
        "import tarfile\n"
        "def unpack(arc, dest):\n"
        "    with tarfile.open(arc) as t:\n"
        "        if hasattr(tarfile, 'data_filter'):\n"
        "            t.extraction_filter = tarfile.data_filter\n"
        "        t.extractall(dest)\n"
    ),
    "acme/tar_from.py": (
        "from tarfile import open as topen\n"
        "def unpack(arc, dest):\n"
        "    h = topen(arc)\n"
        "    h.extractall(dest)\n"
    ),
    # Fullwidth letters normalize (NFKC) to ``tarfile`` / ``extractall`` in identifiers,
    # so a raw substring test alone would miss this file.
    "acme/tar_nfkc.py": (
        "import \uff54arfile\n"
        "def unpack(arc, dest):\n"
        "    with \uff54arfile.open(arc) as t:\n"
        "        t.\uff45xtractall(dest)\n"
        "        t.\uff45xtract('a', dest)\n"
    ),
}


def test_gate_text_check_follows_identifier_normalization() -> None:
    assert flow_mod._source_may_use_tarfile("import tarfile\nt.extract('a')\n")
    assert not flow_mod._source_may_use_tarfile("import zipfile\nz.extractall('d')\n")
    assert not flow_mod._source_may_use_tarfile("import tarfile\ntarfile.open('a').getnames()\n")
    assert flow_mod._source_may_use_tarfile(_CORPUS["acme/tar_nfkc.py"])


def _counting(monkeypatch):
    calls: list[int] = []

    def wrapped(tree, try_types):
        calls.append(1)
        return analyze_tarfile_scopes(tree, try_types)

    monkeypatch.setattr(flow_mod, "analyze_tarfile_scopes", wrapped)
    return calls


def test_tarfile_analysis_skipped_when_source_cannot_name_tarfile(monkeypatch) -> None:
    calls = _counting(monkeypatch)
    scan_python_defects(_PLAIN)
    assert calls == []


def test_tarfile_analysis_still_runs_for_tarfile_sources(monkeypatch) -> None:
    calls = _counting(monkeypatch)
    scan_python_defects({k: v for k, v in _CORPUS.items() if k.startswith("acme/tar_")})
    assert len(calls) == 4  # every tar_* file except tar_list.py, which never says "extract"


def test_findings_identical_with_and_without_gate(monkeypatch) -> None:
    gated = scan_python_defects(_CORPUS, max_findings=1000)
    monkeypatch.setattr(flow_mod, "_source_may_use_tarfile", lambda src: True)
    ungated = scan_python_defects(_CORPUS, max_findings=1000)
    assert gated == ungated
    tar_hits = {f["file"] for f in gated if f["scar_type"] == "tarfile_extractall_no_filter"}
    assert {"acme/tar_bare.py", "acme/tar_from.py", "acme/tar_nfkc.py"} <= tar_hits
    assert "acme/tar_filtered.py" not in tar_hits
    assert "acme/bar.py" not in tar_hits
    # Only the scoped analyzer reports a bare ``.extract()``; the NFKC file must still reach it.
    extract_hits = {f["file"] for f in gated if f["scar_type"] == "tarfile_extract_no_filter"}
    assert extract_hits == {"acme/tar_bare.py", "acme/tar_nfkc.py"}
