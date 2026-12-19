"""`build_code_graph` resolves JS/TS imports written through tsconfig/jsconfig `paths` aliases and `baseUrl`."""
from __future__ import annotations

from pathlib import Path

from prism.eidophone import build_code_graph, sweep_eidophone


def _edges(g) -> set[tuple[str, str]]:
    return {(g.nodes[u], g.nodes[v]) for u, v, _ in g.directed_edges}


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _acme_app(root: Path) -> None:
    _write(root, "lib/foo.ts", "export function foo(n: number) { return n + 1; }\n")
    _write(root, "components/Bar.tsx", 'import { foo } from "@/lib/foo";\nexport const Bar = () => foo(1);\n')
    _write(
        root,
        "components/Baz.tsx",
        'import { foo } from "@/lib/foo";\nimport { Bar } from "@/components/Bar";\nexport const Baz = () => foo(2) + Bar();\n',
    )


def test_star_alias_resolves_to_files(tmp_path: Path) -> None:
    _acme_app(tmp_path)
    # JSON with comments and trailing commas, as tsc accepts it.
    _write(
        tmp_path,
        "tsconfig.json",
        '{\n  // acme\n  "compilerOptions": {\n    "baseUrl": ".", /* root */\n'
        '    "paths": { "@/*": ["./*"], },\n  },\n}\n',
    )
    g = build_code_graph(tmp_path)
    assert _edges(g) == {
        ("components/Bar.tsx", "lib/foo.ts"),
        ("components/Baz.tsx", "lib/foo.ts"),
        ("components/Baz.tsx", "components/Bar.tsx"),
    }
    assert sweep_eidophone(g, max_modes=4)["lcc_size"] == 3


def test_jsconfig_paths_without_baseurl_and_index_files(tmp_path: Path) -> None:
    _write(tmp_path, "src/util/index.js", "export const foo = 1;\n")
    _write(tmp_path, "src/app.js", 'import { foo } from "~util";\nexport default foo;\n')
    # No baseUrl: targets resolve against the config's own directory.
    _write(tmp_path, "jsconfig.json", '{"compilerOptions": {"paths": {"~util": ["src/util"]}}}')
    assert _edges(build_code_graph(tmp_path)) == {("src/app.js", "src/util/index.js")}


def test_extends_followed_and_app_in_subdir(tmp_path: Path) -> None:
    # The app lives in web/; its tsconfig extends a base one level up that holds the aliases.
    _write(tmp_path, "tsconfig.base.json", '{"compilerOptions": {"baseUrl": "web", "paths": {"#acme/*": ["src/*", "gen/*"]}}}')
    _write(tmp_path, "web/tsconfig.json", '{"extends": "../tsconfig.base.json", "compilerOptions": {"strict": true}}')
    _write(tmp_path, "web/src/foo.ts", "export const foo = 1;\n")
    _write(tmp_path, "web/gen/bar.ts", "export const bar = 2;\n")
    _write(tmp_path, "web/src/main.ts", 'import { foo } from "#acme/foo";\nimport { bar } from "#acme/bar";\nexport const x = foo + bar;\n')
    assert _edges(build_code_graph(tmp_path)) == {
        ("web/src/main.ts", "web/src/foo.ts"),
        ("web/src/main.ts", "web/gen/bar.ts"),
    }


def test_baseurl_bare_import_and_package_imports_untouched(tmp_path: Path) -> None:
    _write(tmp_path, "tsconfig.json", '{"compilerOptions": {"baseUrl": "src"}}')
    _write(tmp_path, "src/lib/foo.ts", "export const foo = 1;\n")
    _write(
        tmp_path,
        "src/main.ts",
        'import React from "react";\nimport { foo } from "lib/foo";\nimport type { T } from "lib/foo";\nexport const x = foo;\n',
    )
    assert _edges(build_code_graph(tmp_path)) == {("src/main.ts", "src/lib/foo.ts")}


def test_without_config_bare_specifiers_add_no_edges(tmp_path: Path) -> None:
    _acme_app(tmp_path)
    assert _edges(build_code_graph(tmp_path)) == set()


def test_malformed_config_is_ignored(tmp_path: Path) -> None:
    _acme_app(tmp_path)
    _write(tmp_path, "tsconfig.json", '{"compilerOptions": {"paths": ')
    assert _edges(build_code_graph(tmp_path)) == set()
