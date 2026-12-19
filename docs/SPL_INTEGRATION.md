# Sealed-Programmable Linux (`SPL`) & Prism Integration

> **Navigation:** [Docs Hub](README.md) · [OSS Contribution Workflow](OSS_CONTRIBUTION_WORKFLOW.md) · [How Prism Works](how-prism-works.md) · [Agents & MCP Architecture](agents-and-mcp-architecture.md) · [Defensive Primitives](DEFENSIVE_PRIMITIVES.md) · [LLM Triad Audit](LLM_TRIAD_AUDIT.md) · [Roadmap](ROADMAP.md)  
> **Companion Repositories:** [`prism`](https://github.com/seagrady22/prism) (this repo — pre-LLM compression, AST defect scanning, Triad orchestration) · [`sealed-programmable-linux`](https://github.com/seagrady22/sealed-programmable-linux) (`SPL` dual-kernel execution & `Live Prism` witness) · `prism-package` (pinned audited overlays mounted at `/opt/prism-pkg`)

Prism compresses and audits code **before** an LLM sees it. **Sealed-Programmable Linux (`SPL`)** is the companion execution plane built to run untrusted code, tests, and multi-agent workloads **after** the agent proposes a patch — with zero API keys inside guest VMs and physical-RAM runtime verification watching from outside Linux.

Together they form one closed loop:

```text
Agent Host (Antigravity / Claude / Codex)
  -> N Parallel Airgapped SPL Sets (Kernel A + Rust Kernel B + Live Prism DRAM Witness)
  -> Prism Compression & Stage-1 AST Defect Scan (zero external deps)
  -> Triad Review (Gemini + Claude + GPT-6.3 Astra over prism-mcp)
  -> Hash-Chained Host Forensic Ledger -> Iterative SPL / Prism Hardening
```

---

## 1. Why SPL Exists (The "Real Test of Prism")

Instead of guessing what OS isolation AI agents need, we used `prism-mcp` and `prism.tag_team` to empirically map **54 pinned upstream artifacts spanning 43 Linux flavors across 6 families** (`1,921,468` raw tokens compressed **`17.18×`** to `111,864` lossless skeleton tokens; `86.46×` brief compression across 10 disjoint workers).

Adversarial falsification eliminated 11 naive Kconfig gaps and surfaced one real architectural gap for **`512 MiB–4 GiB` AI-agent microVMs**:

- **Locked-down microVM kernels** (e.g., Firecracker) keep images tiny (`MODULES=n`), but cannot load custom runtime security hooks or workload schedulers (`BPF=n`, `SCX=n`).
- **Programmable Linux distros** (e.g., Arch, Fedora, CachyOS) support `BPF-LSM` and `sched_ext`, but ship `9K–10.8K`-symbol modular kernels whose post-boot eBPF policies mutate during CO-RE relocation and are difficult to attest out-of-band.

**`SPL` bridges that gap** using upstream Linux's split-privilege precedent (Android `pKVM` / AMD `COCONUT-SVSM`) without abandoning mainline Linux.

---

## 2. How Prism and SPL Fit Together

```mermaid
flowchart LR
    HOST["Host / Agent Orchestrator<br/>(API keys stay on host only)"] --> SHUTTLE["spl-host Minimal Scope Guard<br/>(Measured Boot + Flavors + Kill Switch)"]
    SHUTTLE --> KA["Kernel A: spl-linux (Linux 6.12.122 LTS)<br/>MODULES=n · policy_seal LSM · BPF-LSM Stopband<br/>sched_ext · Landlock v3 · seal=1 · -nic none"]
    KA -- "Physical DRAM pmemsave<br/>9 critical .text pages (36 KiB)<br/>BP1 + BP_MID_ASYNC + BP2" --> KB["Kernel B: spl-witness<br/>#!no_std Safe Rust (115 KiB ELF)<br/>External Verifier & Chain Attestor"]
    KB -- "PASS / FAIL verdict" --> SHUTTLE
    SHUTTLE -- "Gated stdout / diff<br/>(0 files extracted on FAIL)" --> PRISM["Prism Static + Triad Plane<br/>prism.skeleton · prism.defects<br/>prism.tag_team (--runner triad)"]
    PRISM -- "Claude + GPT-6.3 Astra<br/>adversarial audit" --> LEDGER["SHA-256 Hash-Chained<br/>Forensic Audit Ledger"]
```

### Key Components

| Layer | Where It Lives | What It Enforces |
|---|---|---|
| **Pre-LLM Compression & Defect Plane** | `prism` (`prism/skeleton.py` + `lang_builtin.py` + `lang_registry.py`, `prism/defects.py` + `_defects_*`, `prism/mcp_server.py`, `prism/prompt_lint.py`, `prism/tag_team.py` + `_tag_team_*`) | Zero-dependency crystallized Core+Lenses (`72` files, `3.2 MiB`, `0` cycles): AST/structural skeletonization, Stage-1 defect & security-scar scanning (`scan_python_defects`), 4-part Signal-Dense Prompt Linter (`A 100/100`), and default `--runner triad` orchestration (fanning out read-only audits to **both** Claude and Codex / GPT-6.3 Astra). |
| **Kernel A (`spl-linux`)** | `sealed-programmable-linux/kernels/` | Mainline Linux `6.12.122` LTS (`MODULES=n`) with a built-in `security/policy_seal` LSM (`SPL-BPF-V2` metadata + verbatim SHA-256 allowlist rejecting CO-RE relocations and unbound map FDs), one-way `seal=1` latch, `BPF-LSM` credential Stopband (`lsm_spl_stopband`), allowlisted `sched_ext` schedulers, Landlock ABI v3, unprivileged `nobody` execution, `-nic none`, and **zero API keys in guest RAM**. |
| **Kernel B (`spl-witness`)** | `sealed-programmable-linux/kernels/spl-witness/` | `#![no_std]` `#![deny(unsafe_code)]` (outside a `263`-LOC HAL) ARM64 Rust witness (`112.6 KiB` / `115,272 B` ELF, zero POSIX, zero network). Independently verifies Kernel A's policy chain (`SPL-WIRE-V1`) and physical DRAM snapshots (`SPL-LIVE-V2`) so Linux never grades its own homework. |
| **Live Prism (`SPL-LIVE-V2` + `BP_MID_ASYNC`)** | `sealed-programmable-linux/spl-host/` | Host-driven QEMU `pmemsave` captures physical DRAM and vCPU registers at `BP1_POST_SEAL`, CSPRNG-jittered `BP_MID_ASYNC` (`15–55 ms`), and `BP2_POST_WORKLOAD_RAM_SERIAL_BIND`, hashing **9 pinned critical security `.text` pages (`36 KiB`, `9×` coverage)** empirically verified 4-way bit-for-bit identical across Apple Silicon HVF and QEMU TCG. |
| **Scope Guard, Flavors & `/opt/prism-pkg` Overlay** | `sealed-programmable-linux/spl-host/spl_host_v2.py`, `flavors.json`, `manifest.sha256.json`, `prism_pkg_bridge.py` | Fail-closed 10-key Measured Boot SHA-256 pinning, cross-platform `--backend auto|native-hvf|native-kvm|native-tcg|docker-tcg`, pinned Tier-3 runtime flavors (`python-dev`, `oss-untrusted`, `cpp-dev`, `cpp-oss`), audited read-only `/opt/prism-pkg` overlay (`--pkg-lock` strictly outside `--root`, EL1 Landlock RO), dual-VM Kill Switch, secret-proxy revocation, and SHA-256 hash-chained `host_forensic_ledger.jsonl`. |

### Crystallized Prism `/opt/prism-pkg` Read-Only Overlay

Because Prism's core was crystallized into a clean **72-file Core+Lenses spine (`3.2 MiB`)** decoupled from its `244` lazy `lang_tier*.py` peripheral packs, SPL mounts Prism directly as an audited read-only `/opt/prism-pkg` overlay inside both `python-dev` and `oss-untrusted` flavors (`flavors.json`: `pkg_overlay.allowed = true`, `max_bytes = 8 MiB`, `min_lock_tier = "audited"`):

- **Zero input-budget tax:** Prism loads via `PYTHONPATH=/opt/prism-pkg` from the audited host-pinned overlay, spending **`0 / 256`** of an `oss-untrusted` job's untrusted input-file budget on Prism itself (`0` `lang_tier*` files shipped into the microVM).
- **EL1 Landlock RO enforcement:** The guest cannot modify `/opt/prism-pkg` or leak host state; `--pkg-lock` must live strictly outside `--root` so untrusted repos cannot tamper with their own lockfile.
- **Verified live (`e5b1636`, `Ledger#1282`):** `oss-untrusted` on `native-hvf` boots, imports `51` crystallized Prism modules from `/opt/prism-pkg`, runs end-to-end skeleton + hydration + AST defect scans, and closes with **`SECURITY GATE: PASS | WORKLOAD GATE: PASS`** (`wall=1.19s`, `LivePrism=6/6 OK`, `verify-ledger ok: true`).

---

## 3. Four-Tier `AGENTS.md` & Feedback Loop

SPL keeps agent instructions short and layered so orchestration stays lean while security invariants remain hard-enforced by the host:

1. **Tier 1 (Root `AGENTS.md`):** Use SPL for execution; let Live Prism diagnostics or failures direct iterative improvements to SPL/Prism; close every run with a **Whole-System Read** (`Kernel A + Kernel B + Live Prism + Iteration + Whole`).
2. **Tier 2 (Scoped Module `AGENTS.md`):** Tight local rules for `spl-host/` and `kernels/` (each linted at `A 100/100` under `python3 -m prism.prompt_lint --strict`).
3. **Tier 3 (Pinned Runtime Flavors — `flavors.json`):** Immutable host-side execution contracts (`python-dev`, `oss-untrusted`, `cpp-dev`, `cpp-oss`) with `--pkg-lock` anti-tier-laundering validation against `prism-package` (`43/43` registry manifests verified).
4. **Tier 4 (Ephemeral Task Briefs):** Prism-compressed task packets handed to airgapped workloads and Triad reviewers.

---

## 4. Empirical Verification & Live Proof Points

### Honest Baseline Scorecard (`Image.fcbase` vs. `Image.spl`, Matched `-O2`, `PREEMPT_NONE=y`, `KUNIT=n`)

SPL does **not** claim to beat minimalist static microVM kernels on tiny serverless functions; it targets **`>= 512 MiB` AI-agent and confidential microVMs**:

| Metric | Minimal Sealed Baseline (`Image.fcbase`) | Sealed-Programmable Linux (`Image.spl` + `spl-witness`) | Winner |
|---|---|---|---|
| Ring-0 `.env` secret blocking (under Landlock RO `/`) | `LEAKED` (`3/3`) | **`BLOCKED -EPERM` (`3/3`)** | **SPL** |
| External cryptographic policy & DRAM verification | None | **Verified (`9` `.text` pages, `36 KiB`, `BP1`+`MID`+`BP2`)** | **SPL** |
| Adversarial Kill-Switch probes (`native-hvf`) | None | **`7/7 CAUGHT`** (`43.0–61.8 ms` det+kill; `0.006–0.011 ms` proxy revoke) | **SPL** |
| Interactive RPC `p99` under 6 CPU hogs | `5.72 ms` | **`4.19 ms` (`-26.7%` `p99`)** w/ `scx_spl_prio` | **SPL (`p99`)** |
| Kernel binary size / Boot RAM (`512 MiB` guest) | **`5.33 MiB` / `30.35 MiB`** | `10.55 MiB` / `38.18 MiB` (`+7.84 MiB`; `0.77%` of `1 GiB`) | **Baseline** |

### Live Scaling & Real OSS Bug-Fixing Proof (Apple Silicon M1 Max, `native-hvf`)

- **6-Set Parallel Airgapped Waves:** Runs `6` concurrent `--flavor oss-untrusted` ARM64 HVF VMs scanning `500–1,200+` Python files per wave in **`1.0–3.8 s` total wall time** with `100%` `6/6` Live Prism (`9p=36KiB, mid=CAPTURED`) and `verify-ledger ok: true` across **`1,282+` hash-chained ledger entries**, **`312` OSS repositories**, and **`255/255` consecutive SPL shard passes**.
- **36 Real Upstream OSS Fixes Verified Inside Airgapped SPL + Triad Audited** (see [`OSS_CONTRIBUTION_WORKFLOW.md`](OSS_CONTRIBUTION_WORKFLOW.md) for our 5-gate verification bar):
  - `flet-dev/flet#7204`, `fastmachinelearning/hls4ml#1682` (CWE-22 TarSlip guard + dangling-symlink regression caught by Astra), `gee-community/geemap#2960` (`NameError` + `eval()` removal + HTML-unescape fix caught by Opus), `mealie-recipes/mealie#9507` (bare `raise` outside `except` in `RepositoryCookbooks.create`/`update`),
  - Plus SPL-verified, Triad-audited fixes across `ipython/ipython`, `python-trio/trio`, `pypa/pipenv`, `holoviz/panel`, `skypilot-org/skypilot` (dict mutation during iteration), `bentoml/BentoML` (dead `_allowed_mimes is None` → `AssertionError` HTTP 500), `sqlfluff/sqlfluff` (missing tuple comma substring check), `keras-team/keras` (missing tuple comma in `is_tensorflow_tensor`), and `pdm-project/pdm` (CWE-22 TarSlip on Python 3.10/3.11).
- **Self-Improving Loop (Fixing & Crystallizing Prism & SPL *With* SPL):**
  - `prism/defects.py` (`87dfba5`, `6572339`, `eac4c53`, `f4b434a`): AST-proved safe YAML loader helpers (`_get_safe_loader`), closed 12 Triad-exposed YAML bypasses, added transitive `except`-helper tracking, recognized PEP 706 `tarfile.extraction_filter` + `hasattr` fallbacks, and added zero-arg `.keys()/.items()/.values()` mutation guards — all verified inside SPL.
  - **Prism-on-Prism Core Crystallization (`22dbe35..e5b1636`):** Refactored `prism/` (`-21k` net LOC; `skeleton.py` `16×`, `defects.py` `13.2×`, `tag_team.py` `3.66×` smaller; `0` cycles; `891/891` pytest green; `6/6` + `5/5` Triad `HOLDS`) and verified live inside airgapped `oss-untrusted` SPL via the `/opt/prism-pkg` overlay (`Ledger#1282`, `wall=1.19s`).
  - `prism/tag_team.py` (`87dfba5`): Auto-enabled `--skip-git-repo-check` strictly for read-only Codex/Astra audits on non-git scratch directories while keeping writable runs fail-closed.
  - `spl_unit_runner.py` (`d9fda53`): Live forensic freeze (`Ledger#272`) exposed a QEMU QMP Unix-socket `bind()`-before-`listen()` `ECONNREFUSED` race under heavy parallel VM boot load; fixed, Measured-Boot re-pinned, and verified inside SPL + concurrent `7/7` kill-test.

---

## 5. Using Prism With SPL

From `prism` (standalone or paired with [`sealed-programmable-linux`](https://github.com/seagrady22/sealed-programmable-linux)):

```bash
# 1. Run default Triad audit (Claude + GPT-6.3 Astra together over prism-mcp)
python3 -m prism.tag_team run --root /path/to/repo --paths file_a.py --workers 1 --exec \
  --task "Adversarial correctness and security review"
#    The default --runner triad needs both the `claude` and `codex` CLIs on PATH;
#    without codex, add `--runner claude` for a single-runner run.
#    --workers is a target, not a count: IMD isolation can split shards into extra
#    workers in later stages (`tag_team plan` shows the result before you --exec).
#    A worker reporting `verdict: FAULT` halts later stages by default; for a bug hunt,
#    where a FAULT is a finding, add `--continue-on-fault` so every stage still runs.

# 2. Run an airgapped untrusted workload inside SPL (works on Linux x86_64/arm64 & macOS via --backend auto)
python3 /path/to/sealed-programmable-linux/spl-host/spl_host_v2.py run-job \
  --flavor oss-untrusted --backend auto \
  --root /path/to/untrusted_bundle --paths src/ verify.py \
  --cmd "python3 /workspace/repo/verify.py"

# 3. Mount the crystallized 72-file Prism Core+Lenses overlay RO at /opt/prism-pkg (0/256 input files spent on Prism)
#    (--pkg-lock must live strictly outside --root)
python3 /path/to/sealed-programmable-linux/spl-host/spl_host_v2.py run-job \
  --flavor oss-untrusted --backend auto \
  --pkg-lock /path/to/host_locks/prism.lock.json \
  --root /path/to/untrusted_repo --paths src/ \
  --cmd 'PYTHONPATH=/opt/prism-pkg python3 -c "from prism.defects import scan_python_defects; print(scan_python_defects)"'

# 4. List verified flavors, verify the host SHA-256 forensic ledger, and run 7/7 Kill-Switch probes
python3 /path/to/sealed-programmable-linux/spl-host/spl_host_v2.py list-flavors
python3 /path/to/sealed-programmable-linux/spl-host/spl_host_v2.py verify-ledger
python3 /path/to/sealed-programmable-linux/spl-host/spl_host_v2.py kill-test --backend auto
```

For the complete kernel patchset, `#![no_std]` Rust witness source, Linux community letter, 43-flavor taxonomy, prebuilt ARM64 release tarball, and raw benchmark logs, see [`seagrady22/sealed-programmable-linux`](https://github.com/seagrady22/sealed-programmable-linux) (`docs/NOTE_TO_LINUX_COMMUNITY.md`, `docs/WHITEPAPER.md`, and `README.md`).
