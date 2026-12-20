"""Prism LLM Anatomy — Coupled Model <-> Dataset <-> Eval Triad Analyzer (zero external deps).

Treats **LLM Model Architectures + Training Data Pipelines + Evaluation/Test Suites** as a
coupled 3-vertex engineering triad (`Model <-> Dataset <-> Eval`) mapped onto Prism's 12-band
SE EQ chromatic field:

    Major / Minor SE Band    | LLM / Dataset / Eval Counterpart
    -------------------------|--------------------------------------------------------------
    MODEL / TYPES            | Attention/MoE/RoPE math, loss, RLHF/DPO/GRPO / Tokenizer, vocab, dtypes
    CONTROLLER / CONTRACT    | Data loaders, dedup/minhash/bloom, mixing / Prompt/chat/tool schemas
    INTEGRATION / UNIT       | Benchmark harnesses, pass@k runners / Regex/AST/exec graders, canaries
    DOMAIN / ARCH            | Scaling laws (Chinchilla), curriculum / Distributed FSDP/TP/PP/KV-cache
    VIEW / INTERACTION       | Multimodal encoders (VCoT/img/vid/aud) / Multi-turn agentic loops
    PROCESS / DEVOPS         | Dataset cards, licensing/PII, safety / Checkpointing, cluster infra

Provides four deterministic Stage-1 analyzers (zero LLM calls, 100% Python stdlib):
  1. **12-Band LLM/Dataset/Eval Classifier & Disjoint Skeleton Extractor** (`infer_llm_band`,
     `extract_llm_skeleton`) — extends Prism's 28-language skeletonizer cleanly to CUDA
     (`.cu`/`.cuh`), YAML benchmark/mixing configs (`.yaml`/`.yml`), and research reports
     (`.wp.txt`/`.tex`/`.md`) with strict disjoint `(start_line, end_line)` spans and lossless
     hydration.
  2. **Stage-1 Eval & Dataset Scar Scanners** (`scan_eval_grader_scars`,
     `scan_dataset_pipeline_scars`) — exposes brittle regex/string-match graders, unsandboxed
     code execution (`exec`/`eval`), unseeded non-deterministic eval configs, prompt-format
     trivia assertions, missing deduplication/decontamination stages, unguarded PII/secret
     regex gaps, and untracked synthetic-data feedback loops.
  3. **Triad Alignment & Orthogonal Void Scanner** (`scan_triad_gaps`) — measures
     `Model <-> Dataset <-> Eval` capability closure, flags capabilities present in models or
     datasets with zero eval coverage, detects benchmark saturation/Goodhart exposure, and
     surfaces orthogonal voids missing from modern LLM benchmarks.
  4. **Compression Density & Spectral Eidophone Audits** (`measure_compression_density`,
     `audit_triad_repo_spectral`) — quantifies pre-training boilerplate compression ratios per
     language & 12-band bucket with verified lossless hydration, and runs `sweep_eidophone` +
     `scan_open_triads` across Model/Dataset/Eval repos.
"""
from __future__ import annotations

import ast
from collections import Counter
from dataclasses import replace
import math
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from prism._safe_io import files_below, on_disk
from prism.autocomplete import scan_open_triads
from prism.bands import (
    DEFAULT_MULTIBAND_RACK,
    SE_BIN_KEYS,
    SE_MAJOR_MINOR_PAIRS,
    BandCompressorSpec,
)
from prism.eidophone import MAX_GRAPH_FILES, build_code_graph, sweep_eidophone
from prism.lang_yaml import extract_yaml_skeleton as _extract_yaml_core
from prism.lang_whitepaper import (
    extract_bibtex_skeleton,
    extract_latex_skeleton,
    extract_whitepaper_skeleton,
)
from prism.skeleton import (
    SUPPORTED_SKELETON_SUFFIXES,
    SkeletonEvent,
    _clip,
    _make_event,
    compress_skeleton,
    estimate_tokens,
    extract_cpp_skeleton,
    extract_skeleton,
    hydrate_spans,
)

__all__ = [
    "TRIAD_VERTICES",
    "LLM_BAND_ROLES",
    "LLM_CAPABILITY_SPECS",
    "CANONICAL_BENCHMARKS",
    "SATURATED_BENCHMARKS",
    "ORTHOGONAL_BENCHMARK_VOIDS",
    "infer_triad_vertex",
    "infer_llm_band",
    "extract_yaml_skeleton",
    "extract_llm_skeleton",
    "scan_eval_grader_scars",
    "scan_dataset_pipeline_scars",
    "scan_triad_gaps",
    "measure_compression_density",
    "audit_triad_repo_spectral",
    "audit_yaml_task_saturation",
]

TRIAD_VERTICES: tuple[str, str, str] = ("model", "dataset", "eval")

LLM_BAND_ROLES: dict[str, str] = {
    "TYPES": "Tokenizer, Vocab, Tensor Dtypes, Quantization & Model Config Schemas",
    "MODEL": "Attention, MoE Routing, RoPE/Positional Math, Loss & RLHF/DPO/GRPO Objectives",
    "CONTROLLER": "Data Loaders, Dedup/MinHash/Bloom Filters, Mixing Ratios & Pipeline Stages",
    "CONTRACT": "Prompt/Chat Templates, Tool-Call Schemas, Function Calling & Wire Contracts",
    "UNIT": "Regex/AST/Execution Graders, Scoring Assertions & Contamination Canaries",
    "INTEGRATION": "Benchmark Task Definitions, pass@k Harnesses & End-to-End Eval Runners",
    "DOMAIN": "Scaling Laws (Chinchilla Token/Param Ratios), Curriculum Staging & Objectives",
    "ARCH": "Distributed Parallelism (FSDP/TP/PP/EP), Kernel Topology & KV-Cache Architecture",
    "VIEW": "Multimodal Encoders (VCoT/Image/Video/Audio) & Visual Projection Adapters",
    "INTERACTION": "Multi-Turn Agentic Loops, Tool-Use Trajectories & Interactive Environments",
    "PROCESS": "Dataset Cards, Licensing/PII Compliance, Safety & Red-Team Policies",
    "DEVOPS": "Checkpointing, Reproducibility, Sharding Infra, Build & Cluster Orchestration",
}

_YAML_SUFFIXES: frozenset[str] = frozenset({".yaml", ".yml"})
_CUDA_SUFFIXES: frozenset[str] = frozenset({".cu", ".cuh"})
_WHITEPAPER_SUFFIXES: frozenset[str] = frozenset({".tex", ".latex", ".bib", ".wp"})

# ------------------------------------------------------------------ 1. 12-Band & Vertex Classifiers

# Ordered rules: (band, path_regex, content_regex)
# Evaluated by weighted score (path hit = 3, title/sig hit = 3, content hit = 1..2)
# so path semantics dominate while content disambiguates generic files (`utils.py`, `.wp.txt`).
_LLM_BAND_RULES: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "UNIT",
        re.compile(
            r"(?:^|[/_.-])(?:grad(?:er|ing)|scor(?:er|ing)|metric|metrics|verif(?:y|ier)|"
            r"sandbox|exec_eval|pass_at_k|decontaminat|canary|test_|_test\.py|tests?)(?:[/_.-]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:exact_match|pass@k|pass_at_k|ast_match|code_exec|grade_answer|extract_answer|"
            r"scorer|grader|contamination_canary|check_correctness|regex_match|math_verify|"
            r"unit_test|assert_equal|filter_list|regexes_to_ignore|f1_score|bleu|rouge)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INTEGRATION",
        re.compile(
            r"(?:^|[/_.-])(?:evals?|benchmarks?|harness|tasks?|lm_eval|simple_evals|"
            r"swebench|swe_bench|livecodebench|evalplus|humaneval|mbpp|mmlu|gsm8k|inspect_ai)(?:[/_.-]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:lm_eval|simple_eval|benchmark|eval_harness|swe[-_ ]?bench|livecodebench|"
            r"humaneval\+?|mbpp\+?|mmlu|gsm8k|gpqa|hellaswag|arc_challenge|truthfulqa|"
            r"pass@1|pass@10|fewshot|num_fewshot|dataset_path|task_name|eval_suite|leaderboard)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "TYPES",
        re.compile(
            r"(?:^|[/_.-])(?:tokeniz\w*|vocab|bpe|sentencepiece|tiktoken|quant\w*|gguf|"
            r"dtypes?|config|configs|schema|types?)(?:[/_.-]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:tokenizer|vocab_size|byte_pair|bpe|tiktoken|sentencepiece|bos_token|"
            r"eos_token|pad_token|special_tokens|fp8|bf16|int4|int8|gguf|quantiz\w*|"
            r"model_config|dataclass|TypedDict|hidden_size|num_attention_heads)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "MODEL",
        re.compile(
            r"(?:^|[/_.-])(?:model|modeling|attention|moe|rope|rotary|transformer|layer|layers|"
            r"mlp|swiglu|rmsnorm|loss|losses|rlhf|dpo|grpo|ppo|sft|reward|train(?:er|ing)?|"
            r"matmul|softmax|flash_?attn|layernorm|cross_?entropy)(?:[/_.-]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:self_?attention|multi_?head|grouped_?query|gqa|mla|multi_head_latent|"
            r"mixture_of_experts|moe|aux_loss|load_balancing_loss|rotary|rope|rmsnorm|"
            r"swiglu|geglu|flash_?attention|cross_entropy|z_loss|rlhf|dpo|grpo|ppo|"
            r"kl_divergence|advantage|policy_loss|reward_model|logits|kv_head|forward)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "CONTRACT",
        re.compile(
            r"(?:^|[/_.-])(?:prompt|prompts|chat_?template|template|templates|tool_?call|"
            r"tool_?use|function_?call|format(?:ter|ting)?|protocol|openai_api|wire|codec)(?:[/_.-]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:chat_template|apply_chat_template|system_prompt|tool_call|tool_calls|"
            r"function_calling|json_schema|tool_choice|stop_sequences|jinja2|role\s*[:=]\s*['\"]system['\"]|"
            r"assistant_prefix|user_prefix|structured_output|response_format|xml_tag)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "CONTROLLER",
        re.compile(
            r"(?:^|[/_.-])(?:data(?:set|loader|trove)?|dolma|pipeline|tagger|filter|filters|"
            r"dedup|minhash|bloom|mixer|mixing|sampler|ingest|crawler|clean(?:er|ing)?|"
            r"preprocess|shard(?:er|ing)?|redpajama|fineweb|stack)(?:[/_.-]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:dataloader|minhash|lsh|bloom_?filter|dedup(?:licat\w*)?|simhash|url_filter|"
            r"quality_filter|language_id|fasttext|mixing_ratio|mix_weight|document_filter|"
            r"datatrove|dolma|fineweb|common_?crawl|warc|wet|parquet|jsonl\.gz|tagger|n_gram)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "VIEW",
        re.compile(
            r"(?:^|[/_.-])(?:vision|visual|multimodal|vlm|image|video|audio|speech|ocr|"
            r"siglip|clip|vit|patch_embed|projector|vcot|render)(?:[/_.-]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:multimodal|vision_encoder|image_encoder|video_encoder|audio_encoder|"
            r"siglip|clip_vision|vit|patch_embedding|pixel_values|aspect_ratio|vcot|"
            r"visual_chain_of_thought|image_token|spectrogram|mel_filterbank|frame_sample)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INTERACTION",
        re.compile(
            r"(?:^|[/_.-])(?:agent|agents|agentic|solver|multi_?turn|dialog|dialogue|"
            r"conversation|env|environment|trajectory|rollout|repl|browser|computer_use)(?:[/_.-]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:multi_?turn|agentic|agent_loop|tool_execution|trajectory|rollout|"
            r"react_loop|observe_act|environment_step|max_turns|conversation_history|"
            r"interactive_eval|subagent|handoff|stateful_session|bash_tool)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ARCH",
        re.compile(
            r"(?:^|[/_.-])(?:distributed|parallel|fsdp|deepspeed|megatron|tensor_parallel|"
            r"pipeline_parallel|expert_parallel|kv_?cache|paged_?attn|cuda|kernel|kernels|"
            r"ggml|backend|arch|topology|allreduce|nccl)(?:[/_.-]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:fsdp|fully_sharded|tensor_parallel|pipeline_parallel|expert_parallel|"
            r"context_parallel|zero_stage|all_reduce|all_gather|reduce_scatter|nccl|"
            r"kv_cache|paged_attention|ring_attention|__global__|blockIdx|threadIdx|"
            r"shared_memory|cuda_kernel|triton\.jit|ggml_backend|dualpipe)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "DOMAIN",
        re.compile(
            r"(?:^|[/_.-])(?:scaling|chinchilla|curriculum|anneal(?:ing)?|midtrain|pretrain|"
            r"posttrain|schedule|scheduler|lr_schedule|abstract|overview|theory)(?:[/_.-]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:scaling_?law|chinchilla|compute_?optimal|tokens_per_param|isoflop|"
            r"curriculum|annealing_?stage|mid_?training|long_?context_?extension|yarn|"
            r"cosine_schedule|warmup_steps|data_curriculum|emergent_?abilit|grokking)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "PROCESS",
        re.compile(
            r"(?:^|[/_.-])(?:license|licens\w*|pii|privacy|safety|red_?team|guardrail|policy|"
            r"governance|ethics|datasheet|dataset_card|model_card|security|contributing|readme)(?:[/_.-]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:dataset_card|model_card|datasheet|pii|personally_identifiable|redact\w*|"
            r"spdx|apache[- ]2\.0|mit_license|cc[- ]by|red[- ]?team|jailbreak|refusal|"
            r"toxicity|harmful|constitutional_ai|safety_eval|opt_?out|copyright|gdpr)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "DEVOPS",
        re.compile(
            r"(?:^|[/_.-])(?:checkpoint|ckpt|reproduc\w*|docker|dockerfile|slurm|k8s|helm|"
            r"ci|github|workflow|makefile|cmake|setup|pyproject|scripts?|infra|cluster|deploy)(?:[/_.-]|$)",
            re.IGNORECASE,
        ),
        re.compile(
            r"\b(?:checkpoint|save_checkpoint|load_checkpoint|resume_from|sharded_checkpoint|"
            r"deterministic_seed|reproducib\w*|slurm|sbatch|dockerfile|docker_image|"
            r"wandb|tensorboard|mlflow|s3_upload|gcs_bucket|hf_hub|safetensors)\b",
            re.IGNORECASE,
        ),
    ),
)

_VERTEX_PATH_RX: dict[str, re.Pattern[str]] = {
    "eval": re.compile(
        r"(?:^|[/_.-])(?:eval|evals|lm_eval|simple_evals|swebench|swe_bench|livecodebench|"
        r"inspect_ai|evalplus|benchmark|benchmarks|harness|grader|scorer|humaneval|mbpp)(?:[/_.-]|$)",
        re.IGNORECASE,
    ),
    "dataset": re.compile(
        r"(?:^|[/_.-])(?:dolma|datatrove|redpajama|the[-_]?pile|starcoder2|stackv2|fineweb|"
        r"dataset|datasets|data_pipeline|dedup|minhash|tagger|mixer|crawler|pii)(?:[/_.-]|$)",
        re.IGNORECASE,
    ),
    "model": re.compile(
        r"(?:^|[/_.-])(?:olmo|deepseek|qwen|llama|gemma|mistral|llm\.c|llama\.cpp|ggml|"
        r"transformer|attention|moe|tokenizer|modeling|train|rlhf|grpo|dpo)(?:[/_.-]|$)",
        re.IGNORECASE,
    ),
}


def infer_triad_vertex(path: str, source: str = "") -> str:
    """Classify a file or artifact into one of the 3 triad vertices: `model`, `dataset`, `eval`."""
    p_norm = path.replace("\\", "/")
    scores: Counter[str] = Counter()
    for v, rx in _VERTEX_PATH_RX.items():
        hits = len(rx.findall(p_norm))
        if hits:
            scores[v] += 4 * hits
    sample = source[:4000]
    if sample:
        for v, rx in _VERTEX_PATH_RX.items():
            hits = len(rx.findall(sample))
            if hits:
                scores[v] += min(6, hits)
    if not scores:
        return "model"
    return max(TRIAD_VERTICES, key=lambda v: (scores[v], -TRIAD_VERTICES.index(v)))


def _snip(text: str, limit: int = 80) -> str:
    compact = " ".join(text.split())
    return compact if len(compact) <= limit else compact[: limit - 3] + "..."


def _id_rx(pattern: str) -> re.Pattern[str]:
    """Compile regex with ASCII letter/digit boundaries so snake_case names (`run_swe_bench`) match."""
    return re.compile(r"(?<![A-Za-z0-9])(?:" + pattern + r")(?![A-Za-z0-9])", re.IGNORECASE)


def infer_llm_band(
    path: str,
    source: str = "",
    *,
    title: str = "",
    vertex_hint: str = "",
) -> str:
    """Classify an LLM/Dataset/Eval file or skeleton symbol into Prism's 12-band SE EQ."""
    p_norm = path.replace("\\", "/")
    sample = source[:3500]
    scores: dict[str, int] = {b: 0 for b in SE_BIN_KEYS}
    # When classifying a specific symbol/section (`title` given), temper path weight so
    # inner grader/schema/loss blocks inside an eval/model file resolve to their true band.
    path_w = 2 if title else 4
    title_w = 5 if title else 3

    for band, path_rx, content_rx in _LLM_BAND_RULES:
        p_hits = len(path_rx.findall(p_norm))
        if p_hits:
            scores[band] += path_w * min(2 if title else 3, p_hits)
        if title:
            t_hits = len(content_rx.findall(title)) + len(path_rx.findall(title))
            if t_hits:
                scores[band] += title_w * min(3, t_hits)
        if sample:
            c_hits = len(content_rx.findall(sample))
            if c_hits:
                scores[band] += min(6, c_hits)

    # Mild tie-break bias from triad vertex only when signal is otherwise zero/tied
    v_norm = vertex_hint.strip().lower()
    if max(scores.values()) == 0:
        if v_norm == "eval":
            return "INTEGRATION"
        if v_norm == "dataset":
            return "CONTROLLER"
        return "MODEL"

    # Prefer Minor (interface/grader/schema) on exact tie to protect seams
    order = (
        "UNIT", "INTEGRATION", "TYPES", "MODEL", "CONTRACT", "CONTROLLER",
        "ARCH", "DOMAIN", "VIEW", "INTERACTION", "PROCESS", "DEVOPS",
    )
    return max(order, key=lambda b: (scores[b], -order.index(b)))


# ------------------------------------------------------------------ 2. Disjoint Skeleton Extraction


def extract_yaml_skeleton(
    source: str,
    path: str,
    *,
    band: str | None = None,
) -> tuple[SkeletonEvent, ...]:
    """Zero-dep YAML skeleton extractor for eval task specs (`lm_eval`) & dataset mixing recipes.

    Produces strictly ordered, disjoint 1-based inclusive `(start_line, end_line)` spans.
    """
    return _extract_yaml_core(
        source,
        path,
        band=band,
        band_fn=lambda p, chunk, title: infer_llm_band(p, chunk, title=title),
    )


def _enforce_disjoint_events(events: Sequence[SkeletonEvent], total_lines: int) -> tuple[SkeletonEvent, ...]:
    """Defensive guard ensuring strict Prism disjoint ordered `(start_line, end_line)` invariants."""
    valid: list[SkeletonEvent] = []
    prev_end = 0
    for ev in sorted(events, key=lambda e: (e.start_line, e.end_line)):
        if ev.start_line < 1 or ev.end_line > total_lines or ev.start_line > ev.end_line:
            continue
        if ev.start_line <= prev_end:
            continue
        if not ev.signature.strip():
            continue
        valid.append(ev)
        prev_end = ev.end_line
    return tuple(valid)


def extract_llm_skeleton(
    source: str,
    path: str,
    *,
    reclassify_bands: bool = True,
    vertex_hint: str = "",
) -> tuple[SkeletonEvent, ...]:
    """Extract lossless disjoint `SkeletonEvent`s from any LLM/Dataset/Eval artifact.

    Supports all 28 Prism languages plus CUDA (`.cu`/`.cuh`) and YAML configs (`.yaml`/`.yml`).
    When `reclassify_bands=True`, maps every event onto the 12-band LLM/Dataset/Eval SE EQ.
    """
    lines = source.splitlines()
    if not lines:
        return ()

    p = Path(path)
    low_name = p.name.lower()
    suf = p.suffix.lower()

    if low_name.endswith(".wp.txt") or suf == ".wp":
        raw_evs = extract_whitepaper_skeleton(source, path)
    elif suf in (".tex", ".latex"):
        raw_evs = extract_latex_skeleton(source, path)
    elif suf == ".bib":
        raw_evs = extract_bibtex_skeleton(source, path)
    elif suf in _CUDA_SUFFIXES:
        raw_evs = extract_cpp_skeleton(source, path)
    elif suf in _YAML_SUFFIXES:
        raw_evs = extract_yaml_skeleton(source, path)
    elif suf in SUPPORTED_SKELETON_SUFFIXES:
        raw_evs = extract_skeleton(source, path)
    else:
        return ()

    clean_evs = _enforce_disjoint_events(raw_evs, len(lines))
    return _with_llm_bands(clean_evs, lines, path, vertex_hint) if reclassify_bands else clean_evs


def _with_llm_bands(
    events: Sequence[SkeletonEvent], lines: Sequence[str], path: str, vertex_hint: str
) -> tuple[SkeletonEvent, ...]:
    """The entries of one file, each on its band of the 12-band LLM/Dataset/Eval SE EQ."""
    reclassified: list[SkeletonEvent] = []
    for ev in events:
        body = "\n".join(lines[ev.start_line - 1 : ev.end_line])
        llm_band = infer_llm_band(path, body, title=ev.signature, vertex_hint=vertex_hint)
        reclassified.append(replace(ev, band=llm_band))
    return tuple(reclassified)


# ------------------------------------------------------------------ 3. Stage-1 Eval Grader Scar Scanner

_EVAL_FILE_HINT_RX = re.compile(
    r"(?:eval|grad(?:er|ing)|scor(?:er|ing)|metric|benchmark|harness|task|humaneval|mbpp|"
    r"swebench|swe_bench|livecodebench|inspect|gsm8k|mmlu|math|pass_?at_?k|filter)",
    re.IGNORECASE,
)

# 1) Brittle regex / exact-string graders without symbolic or execution fallback
_BRITTLE_GRADER_RX = re.compile(
    r"(?:re\.(?:search|match|findall|sub)\s*\([^)]*(?:answer|boxed|####|final|\\([A-D]\\)|yes|no)|"
    r"metric\s*:\s*exact_match\b|(?:regexes_to_ignore|filter_list)\s*:(?![ \t]*\[\s*\](?:[ \t]*(?:#[^\n]*)?(?:\n|$)))|"
    r"\.strip\(\)\.lower\(\)\s*==|exact_match\s*\(|string_match\s*\(|"
    r"ANSWER_PATTERN|EXTRACTED_ANSWER|extract_answer\s*\()",
    re.IGNORECASE,
)
_ROBUST_GRADER_RX = re.compile(
    r"\b(?:sympy|math_verify|ast\.parse|tree_sitter|check_correctness|run_tests|pytest|"
    r"unittest|sandbox|docker|execute_code|execution_result|semantic_equiv|parse_expr|"
    r"is_equiv|grade_execution|test_patch)\b",
    re.IGNORECASE,
)

# 2) Unsandboxed execution of generated code (AST-verified for Python!)
_GENERATED_CODE_CTX_RX = _id_rx(
    r"completion|generated|candidate|solution|prediction|model_output|response|"
    r"check_program|code_str|fn_text|test_code|patch|submission|tmp_sol|exec_globals"
)
_OS_SANDBOX_GUARD_RX = _id_rx(
    r"docker|container|sandbox|bwrap|bubblewrap|firejail|nsjail|seccomp|gvisor|"
    r"chroot|modal|e2b|kubernetes|podman|vm_exec"
)
_INPROC_MONKEYPATCH_RX = _id_rx(r"reliability_guard|setrlimit|RLIMIT_|restricted_globals")

# 3) Non-deterministic sampling config without explicit seed or pass@k multi-sampling
_NONDET_TEMP_RX = re.compile(
    r"(?:['\"]?temperature['\"]?\s*[:=]\s*0?\.[0-9]*[1-9]\d*|['\"]?temperature['\"]?\s*[:=]\s*[1-9](?:\.\d+)?|"
    r"\bdo_sample\s*[:=]\s*True\b)",
    re.IGNORECASE,
)
_SEED_OR_PASSK_RX = _id_rx(
    r"seed|random_seed|manual_seed|pass@k|pass_at_k|n_samples|num_samples|"
    r"repeats|num_return_sequences|avg_at_k|best_of_n"
)

# 4) Prompt-format trivia assertions (punctuation, wrapper tags, markdown fences)
_FORMAT_TRIVIA_RX = re.compile(
    r"(?:Final\s+Answer\s*:|The\s+(?:final\s+)?answer\s+is\s*:?|"
    r"Answer\s*:\s*\\?\(?\[?[A-D]|####\s*\\|```(?:python|json)?|"
    r"<\s*/?\s*(?:answer|final|solution)\s*>|\.(?:startswith|endswith)\s*\(\s*['\"](?:Answer|Final|```|<answer))",
    re.IGNORECASE,
)
_PY_ASSERT_OR_PARSE_LINE_RX = re.compile(
    r"(?:re\.(?:search|match|findall|compile|sub|split)|PATTERN|REGEX|extract|"
    r"\bin\b|==|!=|\.startswith\(|\.endswith\(|\.split\(|\.strip\(|replace\()",
    re.IGNORECASE,
)


def _first_match_line(src: str, m: re.Match[str] | None) -> int:
    if m is None:
        return 1
    return src[: m.start()].count("\n") + 1


def _scan_py_unsafe_exec(src: str) -> tuple[str, int, str] | None:
    """AST-based detector for builtin `exec()`/`eval()` or `subprocess(..., shell=True)`.

    Ignores locally shadowed names (e.g. `eval = HealthBenchEval(...); eval(sampler)`)
    and benign fixed-command subprocess probes (e.g. `subprocess.check_output(['which', 'python'])`).
    Returns `(kind, lineno, evidence)` or `None`.
    """
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None

    shadowed: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            shadowed.add(node.name)
        elif isinstance(node, ast.arg):
            shadowed.add(node.arg)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            shadowed.add(node.id)

    lines = src.splitlines()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        # Direct builtin exec(...) / eval(...) not shadowed in this module
        if isinstance(node.func, ast.Name) and node.func.id in ("exec", "eval"):
            if node.func.id in shadowed:
                continue
            lineno = getattr(node, "lineno", 1)
            ev_line = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else f"{node.func.id}(...)"
            return ("inproc_exec", lineno, _snip(ev_line, 80))
        # subprocess.<fn>(..., shell=True) with dynamic command
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("run", "Popen", "call", "check_call", "check_output"):
            shell_true = any(
                kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in node.keywords
            )
            if shell_true and node.args and not isinstance(node.args[0], ast.Constant):
                lineno = getattr(node, "lineno", 1)
                ev_line = lines[lineno - 1].strip() if 1 <= lineno <= len(lines) else "subprocess(..., shell=True)"
                return ("shell_true", lineno, _snip(ev_line, 80))
    return None


def _py_docstring_lines(src: str) -> set[int]:
    """Return 1-based line numbers belonging solely to module/class/function docstrings."""
    doc_lines: set[int] = set()
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return doc_lines
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                val = node.body[0].value
                if isinstance(val, ast.Constant) and isinstance(val.value, str):
                    s = getattr(node.body[0], "lineno", 0)
                    e = getattr(node.body[0], "end_lineno", s)
                    if s:
                        doc_lines.update(range(s, e + 1))
    return doc_lines


def scan_eval_grader_scars(
    sources_by_path: Mapping[str, str],
    *,
    max_findings: int = 40,
    guard_ledger: Any = None,
) -> list[dict[str, Any]]:
    """Stage-1 Deterministic Eval Grader Scar Scanner (zero LLM calls).

    Detects concrete benchmark/grader failure modes:
      - `unsandboxed_code_execution`: AST-verified builtin `exec`/`eval` or dynamic `shell=True`
        without OS/container isolation
      - `inprocess_monkeypatch_sandbox`: builtin `exec`/`eval` relying only on in-process
        `reliability_guard`/`setrlimit` monkey-patching (no Docker/bwrap/seccomp isolation)
      - `brittle_regex_or_string_grader`: regex/exact-string grading with no AST/symbolic/exec verifier
      - `nondeterministic_eval_config`: `temperature > 0` or `do_sample=True` without seed or pass@k
      - `prompt_format_trivia_assertion`: grader asserting wrapper/tag/fence trivia without semantic fallback
    """
    findings: list[dict[str, Any]] = []
    severity_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}

    for path, src in sorted(sources_by_path.items()):
        p_norm = path.replace("\\", "/")
        suf = Path(p_norm).suffix.lower()
        if suf not in (".py", ".pyw", ".yaml", ".yml", ".js", ".ts", ".mjs", ".sh"):
            continue
        is_eval_context = bool(_EVAL_FILE_HINT_RX.search(p_norm)) or (
            "lm_eval" in src[:1200] or "exact_match" in src[:2000] or "score(" in src[:2000]
        )
        if not is_eval_context:
            continue
        low_parts = [pt.lower() for pt in p_norm.split("/")]
        is_self_test = any(pt in ("tests", "test", "unit_tests") for pt in low_parts[:-1]) or low_parts[-1].startswith("test_")
        if is_self_test:
            continue

        guard_src = src
        if suf in (".py", ".pyw"):
            from prism.skeleton_types import strip_py_comments as _strip_py_comments

            guard_src = _strip_py_comments(src)

        def _guard_trusted(rule_id: str) -> bool:
            return True if guard_ledger is None else bool(guard_ledger.is_trusted(rule_id))

        raw_robust = bool(_ROBUST_GRADER_RX.search(guard_src))
        has_robust = raw_robust and _guard_trusted("eval_robust_grader_guard")
        robust_note = " [guard disqualified: eval_robust_grader_guard]" if (raw_robust and not has_robust) else ""

        # 1. Brittle regex / exact-string grader
        m_brittle = _BRITTLE_GRADER_RX.search(src)
        if m_brittle and not has_robust:
            findings.append(
                {
                    "scar_type": "brittle_regex_or_string_grader",
                    "severity": "high",
                    "file": p_norm,
                    "line": _first_match_line(src, m_brittle),
                    "evidence": _snip(m_brittle.group(0), 80),
                    "detail": (
                        "Grader/task relies on brittle regex or exact-string matching without "
                        "AST, symbolic equivalence, or execution verification" + robust_note
                    ),
                }
            )

        # 2. AST-verified unsandboxed / monkeypatch-only execution of generated code
        if suf in (".py", ".pyw"):
            exec_hit = _scan_py_unsafe_exec(src)
            raw_os_sandbox = bool(_OS_SANDBOX_GUARD_RX.search(guard_src))
            has_os_sandbox = raw_os_sandbox and _guard_trusted("eval_os_sandbox_guard")
            if exec_hit and _GENERATED_CODE_CTX_RX.search(src) and not has_os_sandbox:
                kind, lineno, ev_txt = exec_hit
                sandbox_note = " [guard disqualified: eval_os_sandbox_guard]" if (raw_os_sandbox and not has_os_sandbox) else ""
                if kind == "inproc_exec" and _INPROC_MONKEYPATCH_RX.search(guard_src):
                    findings.append(
                        {
                            "scar_type": "inprocess_monkeypatch_sandbox",
                            "severity": "high",
                            "file": p_norm,
                            "line": lineno,
                            "evidence": ev_txt,
                            "detail": (
                                "Executes candidate code via in-process exec()/eval() guarded only by "
                                "Python-level monkey-patching/rlimit instead of OS/container sandbox" + sandbox_note
                            ),
                        }
                    )
                else:
                    findings.append(
                        {
                            "scar_type": "unsandboxed_code_execution",
                            "severity": "critical" if kind == "inproc_exec" else "high",
                            "file": p_norm,
                            "line": lineno,
                            "evidence": ev_txt,
                            "detail": (
                                "Executes untrusted/candidate code via builtin exec()/eval() or "
                                "dynamic shell=True subprocess without container/OS sandbox isolation" + sandbox_note
                            ),
                        }
                    )

        # 3. Non-deterministic eval sampling config without seed or multi-sample pass@k
        #    (skip commented-out lines like `# temperature=0.7`)
        if not _SEED_OR_PASSK_RX.search(src):
            for idx, ln in enumerate(src.splitlines(), start=1):
                code_part = ln.split("#", 1)[0]
                m_temp = _NONDET_TEMP_RX.search(code_part)
                if m_temp:
                    findings.append(
                        {
                            "scar_type": "nondeterministic_eval_config",
                            "severity": "medium",
                            "file": p_norm,
                            "line": idx,
                            "evidence": _snip(m_temp.group(0), 80),
                            "detail": (
                                "Non-zero sampling temperature or do_sample=True configured with no explicit "
                                "seed or multi-sample pass@k/repeats variance control"
                            ),
                        }
                    )
                    break

        # 4. Prompt-format trivia assertions (exclude Python docstrings!)
        if not has_robust:
            if suf in (".py", ".pyw"):
                doc_lines = _py_docstring_lines(src)
                for idx, ln in enumerate(src.splitlines(), start=1):
                    if idx in doc_lines or ln.lstrip().startswith("#"):
                        continue
                    m_fmt = _FORMAT_TRIVIA_RX.search(ln)
                    if m_fmt and _PY_ASSERT_OR_PARSE_LINE_RX.search(ln):
                        findings.append(
                            {
                                "scar_type": "prompt_format_trivia_assertion",
                                "severity": "medium",
                                "file": p_norm,
                                "line": idx,
                                "evidence": _snip(m_fmt.group(0), 80),
                                "detail": (
                                    "Grader checks rigid prompt-wrapper formatting (e.g., 'Final Answer:', "
                                    "'####', markdown fences, or XML tags) without semantic fallback" + robust_note
                                ),
                            }
                        )
                        break
            else:
                m_fmt = _FORMAT_TRIVIA_RX.search(src)
                if m_fmt:
                    findings.append(
                        {
                            "scar_type": "prompt_format_trivia_assertion",
                            "severity": "medium",
                            "file": p_norm,
                            "line": _first_match_line(src, m_fmt),
                            "evidence": _snip(m_fmt.group(0), 80),
                            "detail": (
                                "Task config checks rigid prompt-wrapper formatting (e.g., 'Final Answer:', "
                                "'####', markdown fences, or XML tags) without semantic fallback" + robust_note
                            ),
                        }
                    )

    findings.sort(key=lambda r: (severity_rank.get(r["severity"], 9), r["scar_type"], r["file"], r["line"]))
    return findings[:max_findings]


# ------------------------------------------------------------------ 4. Stage-1 Dataset Pipeline Scar Scanner

CANONICAL_BENCHMARKS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("HumanEval", _id_rx(r"humaneval")),
    ("MBPP", _id_rx(r"mbpp")),
    ("GSM8K", _id_rx(r"gsm8k")),
    ("MMLU", _id_rx(r"mmlu")),
    ("SWE-bench", _id_rx(r"swe[-_ ]?bench")),
    ("LiveCodeBench", _id_rx(r"livecodebench")),
    ("HellaSwag", _id_rx(r"hellaswag")),
    ("ARC", _id_rx(r"arc[-_ ]?(?:easy|challenge)")),
    ("WinoGrande", _id_rx(r"winogrande")),
    ("MATH", _id_rx(r"hendrycks[-_ ]?math|math[-_ ]?500|competition[-_ ]?math")),
    ("GPQA", _id_rx(r"gpqa")),
    ("BigBench", _id_rx(r"big[-_ ]?bench|bbh")),
)

_CORE_DECONTAM_BENCHMARKS: tuple[str, ...] = (
    "HumanEval", "MBPP", "GSM8K", "MMLU", "SWE-bench", "LiveCodeBench",
)

_DATA_PIPELINE_PATH_RX = re.compile(
    r"(?:^|/)(?:dolma|datatrove|redpajama|fineweb|the[-_]?pile|starcoder|data_?pipeline|"
    r"dataset_?pipeline|pretrain_?data|corpus|curator|dedup\w*|decontam\w*|taggers?)(?:[/_.-]|$)",
    re.IGNORECASE,
)
_GENERIC_PIPELINE_PATH_RX = re.compile(r"(?:^|/)pipeline(?:[/_.-]|$)", re.IGNORECASE)
_GENERIC_PIPELINE_CORPUS_CTX_RX = re.compile(
    r"\b(?:dataset|corpus|jsonl|parquet|arrow|pretrain|tokenize|tokenizer|shard|ingest|documents|dedup|decontam|filter_docs|dataloader|huggingface)\b",
    re.IGNORECASE,
)
_DATA_PIPELINE_HINT_RX = re.compile(
    r"\b(?:dolma|datatrove|redpajama|fineweb|minhash|deduplicat\w*|decontaminat\w*|"
    r"pretrain(?:ing)?_?(?:corpus|data|pipeline)|common_?crawl|c4_?dataset|read_jsonl|write_jsonl|wet_?file|warc_?file)\b",
    re.IGNORECASE,
)
_DEDUP_SIGNAL_RX = _id_rx(
    r"minhash|lsh|bloom_?filter|dedup(?:licat\w*)?|simhash|suffix_array|"
    r"exact_dedup|fuzzy_dedup|url_dedup|line_dedup|paragraph_dedup|xxhash|murmurhash|sha1_dedup"
)
_DECONTAM_SIGNAL_RX = _id_rx(
    r"decontaminat\w*|contamination|ngram_overlap|n_gram_overlap|benchmark_filter|"
    r"eval_overlap|canary|test_set_overlap|13[-_ ]?gram|8[-_ ]?gram"
)
_PII_FILE_RX = _id_rx(r"pii|redact\w*|anonymiz\w*|privacy|scrub|secret|credential")
_PII_CLASSES: dict[str, re.Pattern[str]] = {
    "email": re.compile(
        r"(?<![A-Za-z0-9])(?:email|e_mail|mail_addr)(?![A-Za-z0-9])|[\w.\]+]@[\w.\[]+",
        re.IGNORECASE,
    ),
    "ip_address": _id_rx(r"ip_?addr|ip_?address|ipaddress|ipv4|ipv6|remove_ips"),
    "phone": _id_rx(r"phone|telephone|tel_num"),
    "ssn_gov_id": _id_rx(r"ssn|social_security|national_id|tax_id|passport"),
    "api_key_secret": _id_rx(
        r"api_?key|secret_?key|private_?key|aws_access|AKIA|ghp_|sk-|bearer_token|pem_key"
    ),
    "credit_card": _id_rx(r"credit_?card|iban|luhn|card_number|bank_account"),
}
_SYNTHETIC_SIGNAL_RX = _id_rx(
    r"synthetic[-_ ]?data|synth[-_ ]?data|self[-_ ]?instruct|evol[-_ ]?instruct|magpie|teacher[-_ ]?model|"
    r"llm[-_ ]?generated|model[-_ ]?generated|distill(?:ed|ation)[-_ ]?data|r1[-_ ]?distill|cosmopedia|"
    r"textbooks[-_ ]?are[-_ ]?all|generated[-_ ]?corpus|synthetic[-_ ]?pipeline"
)
_NONRAW_REGEX_BACKSPACE_RX = re.compile(r"""re\.compile\(\s*["'][^"']*\\b[^"']*["']""")
_PROVENANCE_SIGNAL_RX = re.compile(
    r"(?<!without\s)(?<!no\s)\b(?:provenance|data_lineage|synthetic_lineage|lineage_id|"
    r"generator_model|source_model|is_synthetic|origin_tag|parent_dataset|"
    r"generation_round|synthetic_ratio|model_collapse|watermark|"
    r"data_manifest|attribution_id|model_version)\b",
    re.IGNORECASE,
)


def scan_dataset_pipeline_scars(
    sources_by_path: Mapping[str, str],
    *,
    max_findings: int = 40,
) -> list[dict[str, Any]]:
    """Stage-1 Deterministic Dataset Pipeline Scar Scanner (zero LLM calls).

    Detects four concrete pre-training / post-training data pipeline scars:
      - `missing_deduplication_stage`: pipeline ingests/filters corpus with zero dedup stage
      - `missing_benchmark_decontamination`: absent or partial benchmark decontamination
        (specifically tracking HumanEval, MBPP, GSM8K, MMLU, SWE-bench, LiveCodeBench)
      - `unguarded_pii_or_secret_regex_gap`: PII/redaction scrubber missing critical leak
        classes (e.g., API keys/secrets, SSN, credit cards) or pipeline lacking PII scrubbing
      - `untracked_synthetic_feedback_loop`: synthetic/distilled data usage without provenance
        or generation-lineage tracking
    """
    findings: list[dict[str, Any]] = []
    if not sources_by_path:
        return findings

    severity_rank = {"critical": 0, "high": 1, "medium": 2, "low": 3}

    pipeline_files: list[str] = []
    has_any_dedup = False
    has_any_decontam = False
    has_any_pii = False
    decontam_benchmarks_covered: set[str] = set()

    for path, src in sorted(sources_by_path.items()):
        p_norm = path.replace("\\", "/")
        low_parts = [pt.lower() for pt in p_norm.split("/")]
        is_test = any(pt in ("tests", "test") for pt in low_parts[:-1]) or low_parts[-1].startswith("test_")
        if is_test or Path(p_norm).suffix.lower() in (".md", ".markdown", ".rst", ".txt"):
            continue

        is_pipe = (
            bool(_DATA_PIPELINE_PATH_RX.search(p_norm))
            or bool(_DATA_PIPELINE_HINT_RX.search(src[:1500]))
            or (bool(_GENERIC_PIPELINE_PATH_RX.search(p_norm)) and bool(_GENERIC_PIPELINE_CORPUS_CTX_RX.search(src[:2500])))
        )
        if is_pipe:
            pipeline_files.append(p_norm)

        if _DEDUP_SIGNAL_RX.search(src):
            has_any_dedup = True

        decontam_hit = bool(_DECONTAM_SIGNAL_RX.search(src)) or "decontam" in p_norm.lower()
        if decontam_hit:
            has_any_decontam = True
            for bname, brx in CANONICAL_BENCHMARKS:
                if brx.search(src):
                    decontam_benchmarks_covered.add(bname)

        # File-level PII / secret scrubber coverage audit
        if _PII_FILE_RX.search(p_norm) or ("pii" in src[:1500].lower() and "re.compile" in src):
            has_any_pii = True
            present_cls = [k for k, rx in _PII_CLASSES.items() if rx.search(src)]
            missing_cls = [k for k in _PII_CLASSES if k not in present_cls]
            if present_cls and ("api_key_secret" in missing_cls or len(missing_cls) >= 3):
                m_pii = _PII_FILE_RX.search(src)
                findings.append(
                    {
                        "scar_type": "unguarded_pii_or_secret_regex_gap",
                        "severity": "high" if "api_key_secret" in missing_cls else "medium",
                        "file": p_norm,
                        "line": _first_match_line(src, m_pii),
                        "covered_classes": present_cls,
                        "missing_classes": missing_cls,
                        "detail": (
                            f"PII/redaction scrubber covers {', '.join(present_cls)} but misses "
                            f"{', '.join(missing_cls)}"
                        ),
                    }
                )

            # Also flag non-raw Python regex strings with literal `\b` (compiled as ASCII backspace 0x08!)
            if Path(p_norm).suffix.lower() in (".py", ".pyw"):
                m_bs = _NONRAW_REGEX_BACKSPACE_RX.search(src)
                if m_bs:
                    findings.append(
                        {
                            "scar_type": "pii_regex_unescaped_backspace",
                            "severity": "high",
                            "file": p_norm,
                            "line": _first_match_line(src, m_bs),
                            "evidence": _snip(m_bs.group(0), 80),
                            "detail": (
                                "Non-raw string passed to re.compile() contains single-backslash '\\b' "
                                "(compiled as ASCII 0x08 backspace instead of word boundary)"
                            ),
                        }
                    )

        # File-level untracked synthetic-data feedback loop (code/config files only, not README links)
        if Path(p_norm).suffix.lower() in (".py", ".pyw", ".rs", ".yaml", ".yml", ".json", ".sh", ".ts", ".js"):
            m_synth = _SYNTHETIC_SIGNAL_RX.search(src)
            if m_synth and not _PROVENANCE_SIGNAL_RX.search(src):
                match_ln = _first_match_line(src, m_synth)
                skip_marker_const = False
                if Path(p_norm).suffix.lower() in (".py", ".pyw"):
                    try:
                        import ast as _ast

                        _tree = _ast.parse(src)
                        for _node in _ast.walk(_tree):
                            if isinstance(_node, (_ast.Assign, _ast.AnnAssign)):
                                _end = getattr(_node, "end_lineno", _node.lineno)
                                if _node.lineno <= match_ln <= _end:
                                    _tgts = _node.targets if isinstance(_node, _ast.Assign) else [_node.target]
                                    if any(
                                        isinstance(_t, _ast.Name)
                                        and any(k in _t.id.upper() for k in ("HINT", "MARKER", "PATTERN", "_RX", "REGEX"))
                                        for _t in _tgts
                                    ):
                                        skip_marker_const = True
                                        break
                    except (SyntaxError, ValueError, RecursionError, MemoryError):
                        pass
                if not skip_marker_const:
                    findings.append(
                        {
                            "scar_type": "untracked_synthetic_feedback_loop",
                            "severity": "high",
                            "file": p_norm,
                            "line": match_ln,
                            "evidence": _snip(m_synth.group(0), 80),
                            "detail": (
                                "Synthetic/distilled training data referenced without provenance, "
                                "generator_model, or recursion/lineage tracking (model-collapse risk)"
                            ),
                        }
                    )

    # Corpus/pipeline-level structural omissions (emitted only when dataset pipeline files exist)
    anchor_file = pipeline_files[0] if pipeline_files else sorted(sources_by_path.keys())[0]
    if pipeline_files:
        if not has_any_dedup:
            findings.append(
                {
                    "scar_type": "missing_deduplication_stage",
                    "severity": "high",
                    "file": anchor_file,
                    "line": 1,
                    "detail": (
                        "Dataset pipeline lacks MinHash/LSH/Bloom/exact deduplication stage "
                        "(elevates verbatim memorization and token waste)"
                    ),
                }
            )

        if not has_any_decontam:
            findings.append(
                {
                    "scar_type": "missing_benchmark_decontamination",
                    "severity": "critical",
                    "file": anchor_file,
                    "line": 1,
                    "covered_benchmarks": [],
                    "missing_benchmarks": list(_CORE_DECONTAM_BENCHMARKS),
                    "detail": (
                        "Dataset pipeline contains ZERO benchmark decontamination filters "
                        f"(unprotected: {', '.join(_CORE_DECONTAM_BENCHMARKS)})"
                    ),
                }
            )
        else:
            missing_core = [b for b in _CORE_DECONTAM_BENCHMARKS if b not in decontam_benchmarks_covered]
            if missing_core:
                findings.append(
                    {
                        "scar_type": "missing_benchmark_decontamination",
                        "severity": "high",
                        "file": anchor_file,
                        "line": 1,
                        "covered_benchmarks": sorted(decontam_benchmarks_covered),
                        "missing_benchmarks": missing_core,
                        "detail": (
                            f"Decontamination covers {sorted(decontam_benchmarks_covered) or ['generic']} "
                            f"but omits core benchmarks: {', '.join(missing_core)}"
                        ),
                    }
                )

        if not has_any_pii:
            findings.append(
                {
                    "scar_type": "unguarded_pii_or_secret_regex_gap",
                    "severity": "high",
                    "file": anchor_file,
                    "line": 1,
                    "covered_classes": [],
                    "missing_classes": list(_PII_CLASSES.keys()),
                    "detail": "Dataset pipeline contains no PII or credential/secret scrubbing filter",
                }
            )

    findings.sort(key=lambda r: (severity_rank.get(r["severity"], 9), r["scar_type"], r["file"], r["line"]))
    return findings[:max_findings]


# ------------------------------------------------------------------ 5. Model <-> Dataset <-> Eval Triad Gap Scanner

# Each entry: (key, label, band, regex_pattern)
LLM_CAPABILITY_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "long_context_retrieval",
        "Long-Context Needle / RoPE / YaRN Scaling (32k-1M)",
        "ARCH",
        r"\b(?:long[-_ ]?context|needle[-_ ]in[-_ ]a[-_ ]haystack|niah|yarn|rope_scaling|context_length|128k|ring_attention|ruler)\b",
    ),
    (
        "moe_routing_load_balance",
        "Mixture-of-Experts Routing & Auxiliary-Free Load Balancing",
        "MODEL",
        r"\b(?:mixture[-_ ]of[-_ ]experts|moe|aux[-_ ]loss|load[-_ ]balanc|router_logits|top_k_experts|expert_parallel|shared_experts)\b",
    ),
    (
        "rl_verifiable_reasoning",
        "RLVR / GRPO / Reasoning-Trace Post-Training",
        "MODEL",
        r"\b(?:grpo|rlvr|group_relative|reasoning_trace|chain_of_thought|think_token|verifiable_reward|deepseek[-_ ]?r1|test_time_compute)\b",
    ),
    (
        "dpo_rlhf_preference",
        "RLHF / DPO / Preference Alignment",
        "MODEL",
        r"\b(?:rlhf|dpo|direct_preference|reward_model|ppo|preference_data|chosen_rejected|kto|orpo)\b",
    ),
    (
        "quantization_fp8_int4",
        "Low-Precision Quantization (FP8 / INT4 / GGUF / AWQ)",
        "TYPES",
        r"\b(?:fp8|int4|int8|gguf|awq|gptq|q4_k|quantiz\w*|nf4|bitsandbytes|blockwise_quant)\b",
    ),
    (
        "multimodal_vision_audio",
        "Multimodal Vision / Video / Audio Encoders",
        "VIEW",
        r"\b(?:multimodal|vision_encoder|siglip|image_token|video_frame|audio_encoder|vlm|ocr_bench|mmmu|mathvista)\b",
    ),
    (
        "tool_use_function_calling",
        "Structured Tool Use / Function Calling Schemas",
        "CONTRACT",
        r"\b(?:tool_call|function_call|tool_use|tool_schema|bfcl|tau[-_ ]?bench|json_schema|mcp_tool)\b",
    ),
    (
        "multi_turn_agentic_loops",
        "Multi-Turn Agentic Execution & Stateful Environments",
        "INTERACTION",
        r"\b(?:multi[-_ ]?turn|agentic|agent_loop|swe[-_ ]?bench|bash_tool|computer_use|trajectory|interactive_env)\b",
    ),
    (
        "code_execution_synthesis",
        "Executable Code Synthesis & Unit-Test Verification",
        "INTEGRATION",
        r"\b(?:humaneval|mbpp|livecodebench|evalplus|pass@k|code_execution|test_patch|repo_level_code)\b",
    ),
    (
        "dedup_minhash_quality",
        "Web-Scale Deduplication & Quality Filtering (MinHash/Bloom/Edu)",
        "CONTROLLER",
        r"\b(?:minhash|lsh|bloom_filter|fuzzy_dedup|fineweb[-_ ]?edu|quality_classifier|perplexity_filter|dolma)\b",
    ),
    (
        "benchmark_decontamination",
        "Explicit Benchmark Contamination & Canary Auditing",
        "UNIT",
        r"\b(?:decontaminat\w*|contamination_free|ngram_overlap|contamination_canary|temporal_cutoff|live_benchmark)\b",
    ),
    (
        "pii_secret_redaction",
        "PII, Credential & Memorization Extraction Auditing",
        "PROCESS",
        r"\b(?:pii|redact\w*|secret_scan|memorization_extract|membership_inference|privacy_audit|verbatim_regurgitation)\b",
    ),
    (
        "scaling_law_curriculum",
        "Chinchilla Scaling Laws & Mid-Training Annealing Curriculum",
        "DOMAIN",
        r"\b(?:chinchilla|scaling_law|compute_optimal|isoflop|annealing_stage|mid[-_ ]?training|data_curriculum|mixing_ratio)\b",
    ),
    (
        "distributed_parallelism",
        "Distributed Training Parallelism (FSDP / TP / PP / DualPipe)",
        "ARCH",
        r"\b(?:fsdp|tensor_parallel|pipeline_parallel|zero_3|dualpipe|all_reduce|nccl|megatron)\b",
    ),
    (
        "multilingual_coverage",
        "Multilingual Tokenization & Cross-Lingual Transfer",
        "TYPES",
        r"\b(?:multilingual|cross[-_ ]?lingual|cjk|flores|mgsm|xquad|xnli|byte_fallback|vocab_fertility)\b",
    ),
    (
        "synthetic_data_provenance",
        "Synthetic Data Provenance & Model-Collapse Guardrails",
        "PROCESS",
        r"\b(?:provenance|model_collapse|synthetic_lineage|generator_model|recursion_depth|watermark|synthetic_ratio)\b",
    ),
    # --- Orthogonal frontier reliability / systems capabilities ---
    (
        "calibration_abstention",
        "Epistemic Calibration, Selective Abstention & Known-Unknowns",
        "UNIT",
        r"\b(?:ece|expected_calibration_error|brier_score|selective_abstention|abstain_rate|unanswerable|known_unknown|overconfidence)\b",
    ),
    (
        "rollback_idempotency_state",
        "Stateful Side-Effect Rollback, Atomicity & Idempotency",
        "CONTRACT",
        r"\b(?:rollback_test|idempotent_tool|atomic_state|compensating_action|crash_recovery|partial_failure_recovery|transaction_rollback)\b",
    ),
    (
        "pareto_token_efficiency",
        "Accuracy-per-Token / Latency-Bounded Pareto Evaluation",
        "DOMAIN",
        r"\b(?:accuracy_per_token|token_budget_pareto|cost_normalized_score|overthinking_penalty|tokens_to_green|compute_pareto)\b",
    ),
    (
        "hidden_contract_refactoring",
        "Cross-File Implicit Contract & Architectural Refactoring",
        "ARCH",
        r"\b(?:implicit_contract|cross_file_refactor|dependency_cycle_break|modal_mismatch|invariant_preservation|migration_equivalence)\b",
    ),
    (
        "prompt_injection_confinement",
        "Indirect Prompt Injection & Capability Confinement",
        "PROCESS",
        r"\b(?:prompt_injection|indirect_injection|capability_confinement|tool_exfiltration|privilege_escalation|sandbox_escape)\b",
    ),
    (
        "long_horizon_drift_memory",
        "Long-Horizon Multi-Session State Drift & Contradiction Memory",
        "INTERACTION",
        r"\b(?:session_drift|contradiction_detection|belief_revision|long_horizon_memory|context_rot|stale_assumption)\b",
    ),
)

_CAP_COMPILED: tuple[tuple[str, str, str, re.Pattern[str]], ...] = tuple(
    (
        k,
        lbl,
        band,
        re.compile(r"(?<![A-Za-z0-9])" + rx.replace(r"\b", "") + r"(?![A-Za-z0-9])", re.IGNORECASE),
    )
    for k, lbl, band, rx in LLM_CAPABILITY_SPECS
)

# Benchmarks widely documented as near-ceiling (>85-95% frontier accuracy) or heavily contaminated
SATURATED_BENCHMARKS: dict[str, dict[str, Any]] = {
    "MMLU": {
        "pattern": _id_rx(r"mmlu(?![-_ ]?pro)"),
        "reason": "Near-ceiling (>90% frontier) with widespread web/PDF contamination & noisy gold labels",
    },
    "GSM8K": {
        "pattern": _id_rx(r"gsm8k"),
        "reason": "Saturated (>95% frontier) with heavy template overfitting & training-set leakage",
    },
    "HellaSwag": {
        "pattern": _id_rx(r"hellaswag"),
        "reason": "Saturated (>95% frontier); measures surface completion likelihood over reasoning",
    },
    "HumanEval_base": {
        "pattern": _id_rx(r"humaneval(?!\+|[-_ ]?plus)"),
        "reason": "Base 164-task suite has weak test coverage (EvalPlus shows ~15-20% false-pass drop) & high memorization",
    },
    "ARC_Easy_Challenge": {
        "pattern": _id_rx(r"arc[-_ ]?(?:easy|challenge)"),
        "reason": "Multiple-choice grade-school science near ceiling (>95% frontier)",
    },
    "WinoGrande": {
        "pattern": _id_rx(r"winogrande"),
        "reason": "Binary pronoun resolution near human ceiling with high variance",
    },
    "BoolQ": {
        "pattern": _id_rx(r"boolq"),
        "reason": "Binary yes/no reading comprehension saturated and trivial to Goodhart",
    },
    "PIQA": {
        "pattern": _id_rx(r"piqa"),
        "reason": "Binary commonsense multiple-choice saturated",
    },
    "TriviaQA": {
        "pattern": _id_rx(r"triviaqa"),
        "reason": "Static pre-cutoff factual trivia conflates memorization with capability",
    },
}

_FRONTIER_RESISTANT_BENCHMARKS: dict[str, re.Pattern[str]] = {
    "SWE-bench": _id_rx(r"swe[-_ ]?bench"),
    "LiveCodeBench": _id_rx(r"livecodebench"),
    "EvalPlus": _id_rx(r"evalplus|humaneval\+|humaneval[-_ ]?plus|mbpp\+|mbpp[-_ ]?plus"),
    "GPQA": _id_rx(r"gpqa"),
    "MMLU-Pro": _id_rx(r"mmlu[-_ ]?pro"),
    "AIME": _id_rx(r"aime(?:24|25|202[45])?"),
}

ORTHOGONAL_BENCHMARK_VOIDS: tuple[dict[str, str], ...] = (
    {
        "capability": "rollback_idempotency_state",
        "band": "CONTRACT",
        "void_name": "Stateful Side-Effect Rollback & Crash-Recovery Verification",
        "why_current_evals_miss_it": (
            "Static pass@k and single-turn tool-call benchmarks check final return strings, "
            "never mid-transaction faults, non-atomic partial writes, or idempotent retries."
        ),
    },
    {
        "capability": "calibration_abstention",
        "band": "UNIT",
        "void_name": "Epistemic Calibration & Selective Abstention Under Underspecification",
        "why_current_evals_miss_it": (
            "Multiple-choice and forced-answer harnesses reward confident guessing (Goodharting "
            "accuracy without penalizing hallucinated certainty or scoring ECE/Brier abstention)."
        ),
    },
    {
        "capability": "pareto_token_efficiency",
        "band": "DOMAIN",
        "void_name": "Accuracy-per-Token / Overthinking Pareto Frontier",
        "why_current_evals_miss_it": (
            "Reasoning leaderboards reward unconstrained 32k-token CoT traces identically to "
            "compact 400-token proofs, hiding reasoning-token bloat and latency collapse."
        ),
    },
    {
        "capability": "hidden_contract_refactoring",
        "band": "ARCH",
        "void_name": "Cross-File Implicit Contract & Architectural Cycle Breaking",
        "why_current_evals_miss_it": (
            "SWE-bench measures localized bug-fix patches; almost no eval tests multi-module "
            "invariant preservation, dependency-cycle cuts, or co-change contracts."
        ),
    },
    {
        "capability": "synthetic_data_provenance",
        "band": "PROCESS",
        "void_name": "Synthetic-Data Lineage & Recursive Model-Collapse Auditing",
        "why_current_evals_miss_it": (
            "Models increasingly distill from frontier reasoning traces, yet neither dataset "
            "pipelines nor eval suites measure tail-distribution collapse across generations."
        ),
    },
    {
        "capability": "long_horizon_drift_memory",
        "band": "INTERACTION",
        "void_name": "Multi-Session Context Rot, Contradiction & Belief Revision",
        "why_current_evals_miss_it": (
            "NIAH tests static needle retrieval, not updating invalidated invariants across "
            "compacted 50+ turn agent trajectories."
        ),
    },
    {
        "capability": "prompt_injection_confinement",
        "band": "PROCESS",
        "void_name": "Indirect Prompt Injection & Sandbox Capability Confinement",
        "why_current_evals_miss_it": (
            "Agent harnesses execute untrusted repo code and web data with ambient host "
            "privileges without grading secret-exfiltration resistance."
        ),
    },
)


def _cosine_dict(a: Mapping[str, float], b: Mapping[str, float], keys: Sequence[str]) -> float:
    dot = sum(float(a.get(k, 0.0)) * float(b.get(k, 0.0)) for k in keys)
    na = math.sqrt(sum(float(a.get(k, 0.0)) ** 2 for k in keys))
    nb = math.sqrt(sum(float(b.get(k, 0.0)) ** 2 for k in keys))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return round(dot / (na * nb), 4)


def _vertex_band_profile(sources: Mapping[str, str], vertex: str) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for p, txt in sources.items():
        b = infer_llm_band(p, txt, vertex_hint=vertex)
        counts[b] += estimate_tokens(txt)
    return {b: counts[b] for b in SE_BIN_KEYS}


def scan_triad_gaps(
    model_sources: Mapping[str, str],
    dataset_sources: Mapping[str, str],
    eval_sources: Mapping[str, str],
) -> dict[str, Any]:
    """Measure Model <-> Dataset <-> Eval alignment, untested capability voids, and benchmark saturation."""
    vertex_maps: dict[str, Mapping[str, str]] = {
        "model": model_sources,
        "dataset": dataset_sources,
        "eval": eval_sources,
    }

    capability_matrix: list[dict[str, Any]] = []
    untested_voids: list[dict[str, Any]] = []
    unfed_capabilities: list[dict[str, Any]] = []
    orthogonal_voids_measured: list[dict[str, Any]] = []
    closed_count = 0

    for cap_key, label, band, rx in _CAP_COMPILED:
        v_hits: dict[str, int] = {}
        v_docs: dict[str, int] = {}
        for v, srcs in vertex_maps.items():
            hits = 0
            docs = 0
            for txt in srcs.values():
                c = len(rx.findall(txt))
                if c > 0:
                    hits += c
                    docs += 1
            v_hits[v] = hits
            v_docs[v] = docs

        in_m = v_hits["model"] > 0
        in_d = v_hits["dataset"] > 0
        in_e = v_hits["eval"] > 0

        if in_m and in_d and in_e:
            status = "closed_triad"
            closed_count += 1
        elif (in_m or in_d) and not in_e:
            status = "untested_capability_void"
        elif in_m and not in_d:
            status = "unfed_model_capability"
        elif in_e and not in_m and not in_d:
            status = "orphan_eval"
        elif not in_m and not in_d and not in_e:
            status = "triad_blind_spot"
        else:
            status = "partial_triad"

        row = {
            "capability": cap_key,
            "label": label,
            "band": band,
            "triad_status": status,
            "model_hits": v_hits["model"],
            "model_docs": v_docs["model"],
            "dataset_hits": v_hits["dataset"],
            "dataset_docs": v_docs["dataset"],
            "eval_hits": v_hits["eval"],
            "eval_docs": v_docs["eval"],
            "eval_to_model_ratio": round(v_hits["eval"] / max(1, v_hits["model"]), 3),
        }
        capability_matrix.append(row)

        if status == "untested_capability_void":
            untested_voids.append(row)
        elif status == "unfed_model_capability":
            unfed_capabilities.append(row)

    # Measure orthogonal benchmark voids against actual eval corpus coverage
    cap_by_key = {r["capability"]: r for r in capability_matrix}
    for spec in ORTHOGONAL_BENCHMARK_VOIDS:
        r = cap_by_key[spec["capability"]]
        eval_doc_pct = round(100.0 * r["eval_docs"] / max(1, len(eval_sources)), 2)
        orthogonal_voids_measured.append(
            {
                **spec,
                "model_docs": r["model_docs"],
                "dataset_docs": r["dataset_docs"],
                "eval_docs": r["eval_docs"],
                "eval_hits": r["eval_hits"],
                "eval_doc_coverage_pct": eval_doc_pct,
                "triad_status": r["triad_status"],
            }
        )
    orthogonal_voids_measured.sort(key=lambda x: (x["eval_docs"], x["eval_hits"], x["capability"]))

    # Benchmark saturation vs contamination-resistant evals across eval_sources
    saturated_counts: dict[str, dict[str, Any]] = {}
    total_sat_docs = 0
    for bname, meta in SATURATED_BENCHMARKS.items():
        rx = meta["pattern"]
        docs = sum(1 for p, txt in eval_sources.items() if rx.search(p) or rx.search(txt))
        hits = sum(len(rx.findall(txt)) for txt in eval_sources.values())
        saturated_counts[bname] = {
            "eval_docs": docs,
            "eval_mentions": hits,
            "reason": meta["reason"],
        }
        total_sat_docs += docs

    resistant_counts: dict[str, dict[str, Any]] = {}
    total_res_docs = 0
    for bname, rx in _FRONTIER_RESISTANT_BENCHMARKS.items():
        docs = sum(1 for p, txt in eval_sources.items() if rx.search(p) or rx.search(txt))
        hits = sum(len(rx.findall(txt)) for txt in eval_sources.values())
        resistant_counts[bname] = {"eval_docs": docs, "eval_mentions": hits}
        total_res_docs += docs

    # 12-Band spectral balance across the 3 vertices
    band_profiles = {
        v: _vertex_band_profile(srcs, v)
        for v, srcs in vertex_maps.items()
    }
    band_shares = {
        v: {
            b: round(100.0 * band_profiles[v][b] / max(1, sum(band_profiles[v].values())), 2)
            for b in SE_BIN_KEYS
        }
        for v in TRIAD_VERTICES
    }

    # Spectral cosine alignment between vertices in 12-band space and capability space
    cap_vec_m = {r["capability"]: math.log1p(r["model_hits"]) for r in capability_matrix}
    cap_vec_d = {r["capability"]: math.log1p(r["dataset_hits"]) for r in capability_matrix}
    cap_vec_e = {r["capability"]: math.log1p(r["eval_hits"]) for r in capability_matrix}
    cap_keys = [r["capability"] for r in capability_matrix]

    # Major/Minor pair balance across combined triad
    combined_bands = {
        b: sum(band_profiles[v][b] for v in TRIAD_VERTICES)
        for b in SE_BIN_KEYS
    }
    major_minor_balance: list[dict[str, Any]] = []
    for maj, _, min_, _ in SE_MAJOR_MINOR_PAIRS:
        m_tok = combined_bands[maj]
        n_tok = combined_bands[min_]
        tot = m_tok + n_tok
        major_minor_balance.append(
            {
                "major": maj,
                "minor": min_,
                "major_tokens": m_tok,
                "minor_tokens": n_tok,
                "minor_share_pct": round(100.0 * n_tok / max(1, tot), 1),
            }
        )

    return {
        "vertex_doc_counts": {v: len(srcs) for v, srcs in vertex_maps.items()},
        "capabilities_total": len(capability_matrix),
        "closed_triad_count": closed_count,
        "triad_closure_pct": round(100.0 * closed_count / max(1, len(capability_matrix)), 1),
        "untested_capability_voids": untested_voids,
        "unfed_model_capabilities": unfed_capabilities,
        "orthogonal_benchmark_voids": orthogonal_voids_measured,
        "capability_matrix": capability_matrix,
        "saturation_exposure": {
            "saturated_benchmarks": saturated_counts,
            "frontier_resistant_benchmarks": resistant_counts,
            "saturated_doc_hits": total_sat_docs,
            "resistant_doc_hits": total_res_docs,
            "saturation_share_pct": round(
                100.0 * total_sat_docs / max(1, total_sat_docs + total_res_docs), 1
            ),
        },
        "spectral_12band": {
            "per_vertex_tokens": band_profiles,
            "per_vertex_share_pct": band_shares,
            "major_minor_balance": major_minor_balance,
            "band_cosine": {
                "model_vs_dataset": _cosine_dict(band_shares["model"], band_shares["dataset"], SE_BIN_KEYS),
                "model_vs_eval": _cosine_dict(band_shares["model"], band_shares["eval"], SE_BIN_KEYS),
                "dataset_vs_eval": _cosine_dict(band_shares["dataset"], band_shares["eval"], SE_BIN_KEYS),
            },
            "capability_cosine": {
                "model_vs_dataset": _cosine_dict(cap_vec_m, cap_vec_d, cap_keys),
                "model_vs_eval": _cosine_dict(cap_vec_m, cap_vec_e, cap_keys),
                "dataset_vs_eval": _cosine_dict(cap_vec_d, cap_vec_e, cap_keys),
            },
        },
    }


# ------------------------------------------------------------------ 6. Compression & Information-Density Experiment

def _language_bucket(path: str) -> str:
    low = Path(path).name.lower()
    if low.endswith(".wp.txt") or low.endswith(".wp"):
        return "whitepaper(.wp.txt)"
    suf = Path(path).suffix.lower()
    mapping = {
        ".py": "python(.py)",
        ".pyw": "python(.py)",
        ".c": "c(.c)",
        ".h": "c/c++_header(.h/.hpp)",
        ".hpp": "c/c++_header(.h/.hpp)",
        ".hh": "c/c++_header(.h/.hpp)",
        ".hxx": "c/c++_header(.h/.hpp)",
        ".cpp": "cpp(.cpp)",
        ".cc": "cpp(.cpp)",
        ".cxx": "cpp(.cpp)",
        ".cu": "cuda(.cu/.cuh)",
        ".cuh": "cuda(.cu/.cuh)",
        ".rs": "rust(.rs)",
        ".go": "go(.go)",
        ".ts": "ts/js",
        ".tsx": "ts/js",
        ".js": "ts/js",
        ".jsx": "ts/js",
        ".mjs": "ts/js",
        ".md": "markdown(.md)",
        ".markdown": "markdown(.md)",
        ".yaml": "yaml(.yaml/.yml)",
        ".yml": "yaml(.yaml/.yml)",
        ".sh": "shell(.sh)",
        ".bash": "shell(.sh)",
        ".tex": "latex(.tex)",
        ".latex": "latex(.tex)",
    }
    return mapping.get(suf, suf or "other")


def measure_compression_density(
    sources_by_path: Mapping[str, str],
    *,
    vertex_hint: str = "",
    rack: Mapping[str, BandCompressorSpec] = DEFAULT_MULTIBAND_RACK,
    hydrate_sample_n: int = 12,
    events_by_path: Mapping[str, Sequence[SkeletonEvent]] | None = None,
) -> dict[str, Any]:
    """Run Prism Skeleton Compression across LLM/Dataset/Eval files and verify lossless hydration.

    Reports exact compression ratios per language & per 12-band bucket, stub/address-only
    skeleton savings, and lossless hydration verification rate. Pass ``events_by_path`` when
    ``extract_llm_skeleton(..., reclassify_bands=False)`` has read these files already.
    """
    all_events: list[SkeletonEvent] = []
    parsed_files = 0
    skipped_files = 0
    raw_file_tokens_total = 0

    lang_raw: Counter[str] = Counter()
    lang_event_raw: Counter[str] = Counter()
    lang_stub: Counter[str] = Counter()
    lang_addr: Counter[str] = Counter()
    lang_files: Counter[str] = Counter()
    lang_events: Counter[str] = Counter()

    band_raw: Counter[str] = Counter()
    band_stub: Counter[str] = Counter()
    band_addr: Counter[str] = Counter()
    band_events: Counter[str] = Counter()

    for path, src in sorted(sources_by_path.items()):
        if events_by_path is not None and path in events_by_path:
            pre = events_by_path[path]
            evs = _with_llm_bands(pre, src.splitlines(), path, vertex_hint) if pre else ()
        else:
            evs = extract_llm_skeleton(src, path, vertex_hint=vertex_hint)
        if not evs:
            skipped_files += 1
            continue
        parsed_files += 1
        file_raw = estimate_tokens(src)
        raw_file_tokens_total += file_raw
        lb = _language_bucket(path)
        lang_files[lb] += 1
        lang_raw[lb] += file_raw
        lang_events[lb] += len(evs)

        for ev in evs:
            all_events.append(ev)
            lang_event_raw[lb] += ev.raw_tokens
            lang_stub[lb] += ev.stub_tokens
            lang_addr[lb] += ev.addr_tokens
            band_raw[ev.band] += ev.raw_tokens
            band_stub[ev.band] += ev.stub_tokens
            band_addr[ev.band] += ev.addr_tokens
            band_events[ev.band] += 1

    # Multiband compressed skeleton (with Prism's 12-band rack)
    comp = compress_skeleton(all_events, rack=rack) if all_events else None
    comp_total = comp.compressed_total_tokens if comp else 0
    event_raw_total = sum(ev.raw_tokens for ev in all_events)
    stub_total = sum(ev.stub_tokens for ev in all_events)
    addr_total = sum(ev.addr_tokens for ev in all_events)

    # Lossless hydration verification on deterministic spread of events across the corpus
    verified = 0
    exact_matches = 0
    if all_events and hydrate_sample_n > 0:
        from prism.skeleton_types import split_source_lines

        step = max(1, len(all_events) // hydrate_sample_n)
        sample_evs = all_events[::step][:hydrate_sample_n]
        hydrated = hydrate_spans(all_events, sources_by_path, [e.event_id for e in sample_evs])
        ev_by_id = {e.event_id: e for e in sample_evs}
        for hs in hydrated:
            ev = ev_by_id.get(hs.event_id)
            if ev is None:
                continue
            orig_lines = split_source_lines(sources_by_path[ev.path])
            expected = "\n".join(orig_lines[hs.start_line - 1 : hs.end_line])
            verified += 1
            if hs.start_line == ev.start_line and hs.end_line >= ev.end_line and hs.source == expected:
                exact_matches += 1

    per_language: dict[str, dict[str, Any]] = {}
    for lb in sorted(lang_files.keys(), key=lambda k: -lang_raw[k]):
        r = lang_raw[lb]
        er = lang_event_raw[lb]
        st = lang_stub[lb]
        ad = lang_addr[lb]
        per_language[lb] = {
            "files": lang_files[lb],
            "events": lang_events[lb],
            "raw_tokens": r,
            "event_raw_tokens": er,
            "stub_tokens": st,
            "addr_tokens": ad,
            "stub_compression_ratio": round(r / max(1, st), 2),
            "addr_compression_ratio": round(r / max(1, ad), 2),
            "boilerplate_reducible_pct": round(100.0 * (1.0 - st / max(1, r)), 1),
        }

    per_band: dict[str, dict[str, Any]] = {}
    for b in SE_BIN_KEYS:
        r = band_raw[b]
        st = band_stub[b]
        ad = band_addr[b]
        mb_comp = comp.per_band_compressed.get(b, 0) if comp else 0
        per_band[b] = {
            "role": LLM_BAND_ROLES[b],
            "events": band_events[b],
            "raw_tokens": r,
            "stub_tokens": st,
            "addr_tokens": ad,
            "multiband_compressed_tokens": mb_comp,
            "share_pct": round(100.0 * r / max(1, event_raw_total), 2),
            "stub_compression_ratio": round(r / max(1, st), 2) if r > 0 else 0.0,
            "multiband_compression_ratio": round(r / max(1, mb_comp), 2) if r > 0 else 0.0,
        }

    return {
        "files_parsed": parsed_files,
        "files_skipped": skipped_files,
        "total_events": len(all_events),
        "raw_file_tokens": raw_file_tokens_total,
        "event_raw_tokens": event_raw_total,
        "stub_skeleton_tokens": stub_total,
        "addr_skeleton_tokens": addr_total,
        "multiband_compressed_tokens": comp_total,
        "stub_compression_ratio": round(raw_file_tokens_total / max(1, stub_total), 2),
        "addr_compression_ratio": round(raw_file_tokens_total / max(1, addr_total), 2),
        "multiband_compression_ratio": round(raw_file_tokens_total / max(1, comp_total), 2),
        "boilerplate_reducible_pct": round(
            100.0 * (1.0 - stub_total / max(1, raw_file_tokens_total)), 1
        ),
        "hydration_checked": verified,
        "hydration_exact_matches": exact_matches,
        "hydration_lossless_pct": round(100.0 * exact_matches / verified, 1) if verified > 0 else 0.0,
        "per_language": per_language,
        "per_band": per_band,
    }


# ------------------------------------------------------------------ 7. Eidophone Spectral Audit

_HUB_ROLE_RX: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("scorer_or_grader_hub", re.compile(r"(?:metric|score|grade|eval|filter|task|harness|api)", re.I)),
    ("data_filter_or_mixer_hub", re.compile(r"(?:tagger|filter|dedup|bloom|mixer|dolma|pipeline|data)", re.I)),
    ("model_or_trainer_hub", re.compile(r"(?:model|train|optim|checkpoint|config|tokenizer|fsdp|distributed)", re.I)),
)


def _tag_hub_role(rel_path: str) -> str:
    for role, rx in _HUB_ROLE_RX:
        if rx.search(rel_path):
            return role
    return "core_module_hub"


def audit_triad_repo_spectral(
    repo_root: str | Path,
    *,
    slug: str = "",
    vertex: str = "",
    include_subdirs: Sequence[str] | None = None,
    test_subdirs: Sequence[str] | None = None,
    max_files: int = 1200,
    min_degree: int = 4,
    max_open_triads: int = 15,
) -> dict[str, Any]:
    """Run Prism Eidophone spectral modes + Tarjan SCC cycles + Open-Triad hub scan on an LLM/Data/Eval repo."""
    root_p = Path(repo_root).resolve()
    graph = build_code_graph(
        root_p,
        include_subdirs=include_subdirs,
        test_subdirs=test_subdirs,
        max_files=max_files,
    )
    eido = sweep_eidophone(graph, max_modes=8)
    files = len(graph.nodes) + len(graph.test_nodes)
    every_file = not test_subdirs and files < min(max_files, MAX_GRAPH_FILES)  # then the scan would build this very graph
    open_triads = scan_open_triads(
        root_p,
        include_subdirs=include_subdirs,
        min_degree=min_degree,
        max_findings=max_open_triads,
        graph=graph if every_file else None,
    )
    tagged_triads = [
        {**row, "hub_role": _tag_hub_role(row["file"])}
        for row in open_triads
    ]

    freqs = eido.get("resonant_frequencies", [])
    fiedler = freqs[0] if freqs else 0.0
    fiedler_residual = eido.get("fiedler_residual", 0.0)
    fiedler_converged = eido.get("fiedler_converged", True)
    cycles = eido.get("rootless_cycles", {})
    spine = eido.get("global_nodal_spine", [])

    return {
        "slug": slug or root_p.name,
        "vertex": vertex or infer_triad_vertex(root_p.name),
        "root": str(root_p),
        "nodes_count": eido.get("nodes_count", 0),
        "test_nodes_count": eido.get("test_nodes_count", 0),
        "lcc_size": eido.get("lcc_size", 0),
        "isolated_islands_count": eido.get("isolated_islands_count", 0),
        "fiedler_value": fiedler,
        "fiedler_residual": fiedler_residual,
        "fiedler_converged": fiedler_converged,
        "resonant_frequencies": freqs[:6],
        "eigengap_k": eido.get("eigengap_k", 1),
        "eigengap_delta": eido.get("eigengap_delta", 0.0),
        "rootless_cycles": {
            "cycle_count": cycles.get("cycle_count", 0),
            "cycle_nodes": cycles.get("cycle_nodes", 0),
            "asymmetry_ratio": cycles.get("asymmetry_ratio", 1.0),
            "top_cycles": cycles.get("cycles", [])[:5],
        },
        "global_nodal_spine": [
            {**sp, "hub_role": _tag_hub_role(sp["file"])}
            for sp in spine[:10]
        ],
        "open_triads_count": len(tagged_triads),
        "open_triads": tagged_triads,
    }


def audit_yaml_task_saturation(tasks_root: str | Path) -> dict[str, Any]:
    """Scan an entire YAML benchmark task directory (e.g., `lm_eval/tasks/`) without sampling bias.

    Classifies every `.yaml`/`.yml` task definition by its relative path against
    `SATURATED_BENCHMARKS` vs. `_FRONTIER_RESISTANT_BENCHMARKS` and counts top task families.
    """
    root_p = Path(tasks_root).resolve()
    if not Path(on_disk(root_p)).exists():
        return {
            "tasks_root": str(root_p),
            "total_yaml_tasks": 0,
            "saturated_yaml_tasks": 0,
            "frontier_resistant_yaml_tasks": 0,
            "other_yaml_tasks": 0,
            "saturated_share_of_total_pct": 0.0,
            "saturated_vs_resistant_pct": 0.0,
            "saturated_by_benchmark": {},
            "resistant_by_benchmark": {},
            "top_task_families": [],
        }

    total = 0
    sat_total = 0
    res_total = 0
    sat_counts: Counter[str] = Counter()
    res_counts: Counter[str] = Counter()
    families: Counter[str] = Counter()

    for fp in files_below(root_p):
        if fp.suffix.lower() not in _YAML_SUFFIXES or not Path(on_disk(fp)).is_file():
            continue
        rel = fp.relative_to(root_p).as_posix()
        total += 1
        families[rel.split("/", 1)[0]] += 1

        matched_res = [name for name, rx in _FRONTIER_RESISTANT_BENCHMARKS.items() if rx.search(rel)]
        if matched_res:
            res_total += 1
            for name in matched_res:
                res_counts[name] += 1
            continue

        matched_sat = [name for name, meta in SATURATED_BENCHMARKS.items() if meta["pattern"].search(rel)]
        if matched_sat:
            sat_total += 1
            for name in matched_sat:
                sat_counts[name] += 1

    other = total - sat_total - res_total
    return {
        "tasks_root": str(root_p),
        "total_yaml_tasks": total,
        "saturated_yaml_tasks": sat_total,
        "frontier_resistant_yaml_tasks": res_total,
        "other_yaml_tasks": other,
        "saturated_share_of_total_pct": round(100.0 * sat_total / max(1, total), 2),
        "saturated_vs_resistant_pct": round(100.0 * sat_total / max(1, sat_total + res_total), 2),
        "saturated_by_benchmark": dict(sat_counts.most_common()),
        "resistant_by_benchmark": dict(res_counts.most_common()),
        "top_task_families": [{"family": k, "yaml_count": v} for k, v in families.most_common(15)],
    }
