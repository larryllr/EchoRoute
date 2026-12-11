#!/usr/bin/env python3
"""
run_strata_q4_planb.py
======================
Crash-safe, resumable end-to-end NVIDIA L4 (SM89) pipeline for Qwen4-35B-A3B Plan B on Strata:
  Stage 0: Setup & SM89 q4_lite Strata build (+ patch_strata_q4.py), GGUF trunk40 + iq_pack + native MTP rt
  Stage 1: Strata Baselines on Bilingual-14 (AR + Native MTP 248K Q8_0 for N=2,4,6,8)
  Stage 2: Zero-Contamination 5-Domain On-Policy Rollout (--batch 8) + 32K d2t draft_vocab.bin + Exact BF16 R_final Harvest
  Stage 3: Zero-Train Compression Ablation (Native MTP + 32K d2t + --mtp-q4 all, N=2,4,6,8)
  Stage 4: Train Stage 1 LLR-MTP-32K on L4 (train_mtp_qwen4_l4.py) + WiSE-FT x Kd x ExpertFmt sweep
  Stage 5: Full Version-Bound Showdown (AR -> Native MTP -> Native+32K+Q4 -> Stage 1 LLR-MTP-32K ->
           Stage 1 + Stage 2 EchoRoute gamma0/balanced/fast/fast_prune) on:
             - Bilingual-14 (dec_tps, wall_tps, tpw, acc%, X/14 exact parity, GPU |U| stats)
             - Batched serving (--batch 4, --batch 8)
             - Real zero-contamination quality: WikiText-2 PPL (STRATA_LOGPOS), ARC-Challenge (200q), GSM8K (100q)
  Stage 6: Pack all JSONs, logs, train_history, sigma_40, git diff + SHA256SUMS.txt
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

WORK = Path("/content/strata_work")
SCRIPTS = Path("/content/strata_scripts")
REPO = WORK / "Strata"
BUILD = REPO / "build-q4lite"
BIN = BUILD / "strata"
MODELS = WORK / "models"
TRUNK_GGUF = WORK / "qwen4-35b-a3b-trunk40.gguf"
PACK_DIR = WORK / "pack-trunk40"
PROFILE_BIN = WORK / "expert-profile.bin"
MTP_NATIVE = WORK / "mtp_native_rt"
HARVEST_DIR = WORK / "harvest"
TRAIN_OUT = WORK / "llr_mtp_32k_rt"
OUT_DIR = WORK / "outputs"
LOG_FILE = OUT_DIR / "planb_master.log"

for d in (WORK, MODELS, HARVEST_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] [STRATA-PLANB] {msg}"
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def sh(cmd: List[str] | str, cwd: Optional[Path] = None, env: Optional[dict] = None, check: bool = True) -> str:
    shell = isinstance(cmd, str)
    log(f"$ {cmd if shell else ' '.join(cmd)}")
    p = subprocess.run(cmd, cwd=cwd, env=env, shell=shell, text=True, capture_output=True)
    out = (p.stdout or "") + (p.stderr or "")
    if p.returncode != 0 and check:
        log(f"ERROR rc={p.returncode}:\n{out[-3000:]}")
        raise RuntimeError(f"Command failed (rc={p.returncode}): {cmd}")
    return out


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(4 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# Exact Bilingual-14 evaluation prompts (import Paper 1's exact list if available so EN-11/ZH-3 are 100% identical!)
_FALLBACK_B14 = [
    "Explain the concept of quantum entanglement and how Bell's inequality rules out local hidden variable theories.",
    "Write a Python function to solve the 0/1 knapsack problem using dynamic programming with space optimization, and analyze its time and space complexity.",
    "请详细解释Transformer架构中的自注意力机制（Self-Attention）及其计算复杂度，并说明KV Cache如何加速自回归解码。",
    "A train leaves Station A at 8:00 AM traveling at 60 mph. Another train leaves Station B (300 miles away) at 9:00 AM traveling toward Station A at 90 mph. At what time do they meet, and how far from Station A?",
    "Compare B-trees and LSM-trees for database storage engines in terms of write amplification, read amplification, space amplification, and compaction overhead.",
    "请用中文写一篇关于人工智能在医疗影像诊断中应用现状、核心挑战与未来发展趋势的深度分析报告。",
    "Implement a thread-safe bounded blocking queue in C++17 using std::mutex and std::condition_variable, including both push and pop with timeout support.",
    "Derive the backpropagation gradient equations for a multi-head attention layer followed by RMSNorm and SwiGLU feed-forward network.",
    "请解释中国古代科举制度从隋唐到明清的演变历程，以及它对社会阶层流动和文化教育的深远影响。",
    "Design a distributed rate limiter for an API gateway handling 100,000 requests per second across multiple regions, discussing token bucket vs sliding window log and Redis cluster failure modes.",
    "Solve the differential equation y'' - 4y' + 4y = e^{2x} with initial conditions y(0) = 1 and y'(0) = 3, showing every step clearly.",
    "请编写一个高效的Python异步爬虫框架设计方案，说明如何处理并发限流、断点续传、反爬代理池和数据去重。",
    "Explain how speculative decoding guarantees exact output distribution equivalence with the target model via rejection sampling, and analyze what factors limit its speedup on Mixture-of-Experts models.",
    "Write a concise JSON schema and corresponding valid example payload for an airline booking system containing passenger info, multi-leg flights, baggage allowances, and payment status.",
]
try:
    sys.path.insert(0, "/content/luckyspec_l4/eval")
    from run_g4_full_125b import BILINGUAL_14 as _P1_B14  # type: ignore
    BILINGUAL_14 = [p["prompt"] if isinstance(p, dict) else str(p) for p in _P1_B14]
except Exception:
    BILINGUAL_14 = _FALLBACK_B14

REDZONE_BIN = WORK / "redzone_mask.bin"


def build_redzone_mask(tok, n_vocab: int, out_path: Path) -> Path:
    """Bit-exact Python port of Paper 1's ls_is_red_token_text for Strata DriftGuard."""
    if out_path.exists() and out_path.stat().st_size == n_vocab:
        return out_path
    red_chars = set("0123456789+-*/%=<>!&|^~()[]{}:;\\\"'`$#@\n\r\t")
    red_kw = {
        "not", "no", "never", "none", "null", "nil", "true", "false",
        "if", "else", "elif", "for", "while", "return", "break", "continue",
        "def", "class", "import", "from", "try", "except", "raise", "assert",
        "yield", "lambda", "pass", "in", "is", "and", "or", "with", "as",
        "const", "let", "var", "fn", "func", "async", "await", "boxed",
    }
    red_zh = set("０１２３４５６７８９不没非无否未别勿零一二三四五六七八九十百千万亿")
    mask = bytearray(n_vocab)
    n_red = 0
    for tid in range(n_vocab):
        is_red = False
        try:
            s = tok.token_bytes(tid).decode("utf-8", errors="ignore")
        except Exception:
            s = ""
        if not s or (s.startswith("<|") and s.endswith("|>")):
            is_red = True
        else:
            lead = 0
            for ch in s:
                if ch in (" ", "\t"):
                    lead += 1
                else:
                    break
            if lead >= 2 or any(ch in red_chars or ch in red_zh for ch in s):
                is_red = True
            else:
                low = s.replace(" ", "").lower()
                if low in red_kw:
                    is_red = True
        if is_red:
            mask[tid] = 1
            n_red += 1
    out_path.write_bytes(bytes(mask))
    log(f"[REDZONE] Built {out_path} ({n_red}/{n_vocab} = {100.0*n_red/max(1,n_vocab):.1f}% tokens protected)")
    return out_path


def parse_luckyspec_stats(stderr_txt: str) -> dict:
    out: dict = {}
    m = re.search(
        r"\[LuckySpec-MoE\]\s+calls=(\d+)\s+raw_uniq=([\d.]+)\s+kept_uniq=([\d.]+)\s+\(([\d.]+)%\)\s+raw_ent=([\d.]+)\s+kept_ent=([\d.]+)\s+starved_pct=([\d.]+)",
        stderr_txt,
    )
    if m:
        out["moe"] = {
            "calls": int(m.group(1)),
            "raw_uniq": float(m.group(2)),
            "kept_uniq": float(m.group(3)),
            "kept_uniq_pct": float(m.group(4)),
            "raw_ent": float(m.group(5)),
            "kept_ent": float(m.group(6)),
            "starved_pct": float(m.group(7)),
        }
    m2 = re.search(
        r"\[LuckySpec-DG\]\s+relaxed=(\d+)/(\d+)\s+accepted\s+\(([\d.]+)%\)\s+blk:\s+red=(\d+)\s+sharp=(\d+)\s+prob=(\d+)\s+consec=(\d+)\s+ledger=(\d+)\s+max_L=([\d.]+)",
        stderr_txt,
    )
    if m2:
        out["dg"] = {
            "relaxed": int(m2.group(1)),
            "accepted": int(m2.group(2)),
            "relaxed_pct": float(m2.group(3)),
            "blk_red": int(m2.group(4)),
            "blk_sharp": int(m2.group(5)),
            "blk_prob": int(m2.group(6)),
            "blk_consec": int(m2.group(7)),
            "blk_ledger": int(m2.group(8)),
            "max_L": float(m2.group(9)),
        }
    return out


def load_strata_tokenizer():
    sys.path.insert(0, str(REPO / "terminal/tools"))
    import strata_tokenizer as ST  # type: ignore
    return ST.Tokenizer.from_gguf(str(TRUNK_GGUF))


def format_chat_qwen4(tok, user_prompt: str, enable_thinking: bool = False) -> List[int]:
    """Exact Qwen4 chat format matching enable_thinking=False evaluation."""
    if enable_thinking:
        text = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n"
    else:
        text = f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tok.encode(text, parse_special=True)


def locate_qwen4_ggufs() -> Tuple[List[Path], Path, Path]:
    """Locate trunk GGUF shard(s), PLE shard, and MTP Q8_0 sidecar (reusing peer cache if present)."""
    # 1. Check peer cache from luckyspec-qwen4-l4 (/content/luckyspec_l4/models) or our own MODELS dir
    candidates_dirs = [MODELS, Path("/content/luckyspec_l4/models"), Path("/content/models")]
    trunk_shards: List[Path] = []
    ple_shard: Optional[Path] = None

    for d in candidates_dirs:
        if not d.exists():
            continue
        # Look for unsloth 2-shard OR ggml-org 3-shard Q4_K_M
        ggufs = sorted(p for p in d.rglob("*.gguf") if "mtp" not in p.name.lower() and "mmproj" not in p.name.lower() and "trunk40" not in p.name.lower())
        if ggufs:
            # Verify which shard holds per_layer_token_embd.weight
            sys.path.insert(0, str(REPO / "terminal/tools"))
            import gguf_reader as GR  # type: ignore
            valid = []
            for p in ggufs:
                if p.stat().st_size < 500_000_000:
                    continue
                try:
                    r = GR.GGUFReader(str(p))
                    names = {t.name for t in r.tensors}
                    if "per_layer_token_embd.weight" in names:
                        ple_shard = p
                    valid.append(p)
                except Exception:
                    pass
            if valid and ple_shard is not None:
                trunk_shards = sorted(valid, key=lambda x: x.name)
                log(f"[ASSETS] Reusing GGUFs from {d}: {[p.name for p in trunk_shards]} | PLE={ple_shard.name}")
                break

    from huggingface_hub import hf_hub_download

    if not trunk_shards or ple_shard is None:
        log("[ASSETS] Downloading unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M shards...")
        s1 = Path(hf_hub_download(
            repo_id="unsloth/Qwen4-35B-A3B-GGUF",
            filename="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
            local_dir=str(MODELS),
        ))
        s2 = Path(hf_hub_download(
            repo_id="unsloth/Qwen4-35B-A3B-GGUF",
            filename="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
            local_dir=str(MODELS),
        ))
        trunk_shards = [s1]
        ple_shard = s2

    # Download Q8_0 MTP sidecar (2.0 GB) needed by mtp_qwen4_rt.py
    mtp_q8 = None
    for d in candidates_dirs:
        if d.exists():
            hits = list(d.rglob("*mtp*Q8_0*.gguf"))
            if hits:
                mtp_q8 = hits[0]
                break
    if mtp_q8 is None:
        log("[ASSETS] Downloading unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf...")
        mtp_q8 = Path(hf_hub_download(
            repo_id="unsloth/Qwen4-35B-A3B-GGUF",
            filename="MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
            local_dir=str(MODELS),
        ))
    log(f"[ASSETS] MTP Q8_0 sidecar: {mtp_q8} ({mtp_q8.stat().st_size / 1e9:.2f} GB)")
    return trunk_shards, ple_shard, mtp_q8


def warm_file_ram(p: Path) -> None:
    t0 = time.time()
    sz = p.stat().st_size
    with p.open("rb") as f:
        while f.read(32 * 1024 * 1024):
            pass
    log(f"[WARM-RAM] Pre-warmed {p.name} ({sz / 1e9:.2f} GB) into Linux page cache in {time.time()-t0:.1f}s")


def export_target_head_and_embed() -> None:
    """Export frozen embed_tokens.bf16, lm_head.bf16, output_hc/*, and meta.json directly from TRUNK_GGUF."""
    meta_path = HARVEST_DIR / "meta.json"
    emb_path = HARVEST_DIR / "embed_tokens.bf16"
    head_path = HARVEST_DIR / "lm_head.bf16"
    ohc_dir = HARVEST_DIR / "output_hc"
    if meta_path.exists() and emb_path.exists() and head_path.exists() and (ohc_dir / "output_hc_norm.f32").exists():
        log("[EXPORT] Frozen embed_tokens.bf16 / lm_head.bf16 / output_hc already exist, skipping.")
        return

    import torch
    sys.path.insert(0, str(REPO / "terminal/tools"))
    from _paths import gguf_lib  # type: ignore
    gguf = gguf_lib()

    t0 = time.time()
    r = gguf.GGUFReader(str(TRUNK_GGUF))
    T = {t.name: t for t in r.tensors}
    kv = {k: f.contents() for k, f in r.fields.items() if not k.startswith("GGUF.")}

    def deq_f32(name: str) -> np.ndarray:
        t = T[name]
        return gguf.quants.dequantize(np.asarray(t.data).reshape(-1), t.tensor_type).astype(np.float32)

    def write_bf16(arr_f32: np.ndarray, path: Path) -> None:
        t_bf16 = torch.from_numpy(arr_f32).to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
        path.write_bytes(t_bf16.tobytes())

    te = T["token_embd.weight"]
    H = int(te.shape[0])
    V = int(te.shape[1])
    log(f"[EXPORT] Dequantizing token_embd [{V}, {H}] and output [{V}, {H}] to BF16...")
    # Chunked dequantization to keep RAM low
    def export_mat_bf16(name: str, out_p: Path) -> None:
        t = T[name]
        rows = int(t.shape[1])
        cols = int(t.shape[0])
        raw = np.asarray(t.data).reshape(rows, -1)
        with out_p.open("wb") as f:
            step = 4096
            for r0 in range(0, rows, step):
                r1 = min(rows, r0 + step)
                vals = gguf.quants.dequantize(raw[r0:r1].reshape(-1), t.tensor_type).astype(np.float32)
                bf = torch.from_numpy(vals).to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
                f.write(bf.tobytes())

    export_mat_bf16("token_embd.weight", emb_path)
    export_mat_bf16("output.weight", head_path)

    ohc_dir.mkdir(parents=True, exist_ok=True)
    # Check whether Qwen4 norms need +1 or are plain (matches mtp_qwen4_rt.py: default plain!)
    norm_w = deq_f32("output_hc_norm.weight")
    down_w = deq_f32("output_hc_down.weight")
    up_w = deq_f32("output_hc_up.weight")
    (ohc_dir / "output_hc_norm.f32").write_bytes(norm_w.astype("<f4").tobytes())
    write_bf16(down_w, ohc_dir / "output_hc_down.bf16")
    write_bf16(up_w, ohc_dir / "output_hc_up.bf16")

    p = "qwen4exp."
    meta = {
        "n_vocab": V,
        "hidden_size": H,
        "hc": int(kv.get(p + "hyper_connection.count", 4)),
        "hc_lr": int(kv.get(p + "hyper_connection.low_rank", 256)),
        "n_head": int(kv.get(p + "attention.head_count", 16)),
        "n_head_kv": int(kv.get(p + "attention.head_count_kv", 2)),
        "head_dim": int(kv.get(p + "attention.key_length", 256)),
        "n_rot": int(kv.get(p + "rope.dimension_count", 64)),
        "n_expert": int(kv.get(p + "expert_count", 256)),
        "n_expert_used": int(kv.get(p + "expert_used_count", 8)),
        "moe_ff": int(kv.get(p + "expert_feed_forward_length", 512)),
        "rms_norm_eps": float(kv.get(p + "attention.layer_norm_rms_epsilon", 1e-6)),
        "rope_theta": float(kv.get(p + "rope.freq_base", 10000000.0)),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log(f"[EXPORT] Done in {time.time()-t0:.1f}s | meta={json.dumps(meta)}")


class StrataServeClient:
    """Direct stdin/stdout client for `strata --serve` with zero HTTP overhead and full telemetry."""

    def __init__(self, ple_gguf: Path, extra_args: List[str], env_extra: Optional[dict] = None, max_ctx: int = 8192):
        cmd = [
            str(BIN),
            "--pack", str(PACK_DIR),
            "--native", str(TRUNK_GGUF),
            "--native-dense-gguf", str(TRUNK_GGUF),
            "--ple-gguf", str(ple_gguf),
            "--expert-profile", str(PROFILE_BIN),
            "--expert-cache", "auto",
            "--prefill", "2048",
            "--max-context", str(max_ctx),
            "--kv", "int8",
            "--prompt-cache", "0",
            "--conversation-cache-mib", "0",
            "--suffix-draft", "0",
            "--vram-reserve-mib", "512",
            "--serve",
            *extra_args,
        ]
        env = os.environ.copy()
        env["STRATA_NO_ARENA_THP"] = "1"
        if env_extra:
            env.update({k: str(v) for k, v in env_extra.items()})
        log(f"[STRATA-START] {' '.join(extra_args)} | env={env_extra or {}}")
        self.stderr_path = OUT_DIR / f"strata_stderr_{int(time.time()*1000)}.log"
        self.stderr_f = self.stderr_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr_f,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        t0 = time.time()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                err_tail = self.stderr_path.read_text(encoding="utf-8", errors="ignore")[-2000:]
                raise RuntimeError(f"strata exited before READY (rc={rc}):\n{err_tail}")
            if line.startswith("READY"):
                log(f"[STRATA-READY] {line.strip()} ({time.time()-t0:.1f}s)")
                break

    def gen(
        self,
        prompt_ids: List[int],
        max_new: int = 256,
        kv_opts: Optional[List[str]] = None,
    ) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        opts = ["ckpt=0"] + (kv_opts or [])
        ids_s = ",".join(str(x) for x in prompt_ids)
        cmd = f"GEN {max_new} {' '.join(opts)} {ids_s}\n"
        t0 = time.perf_counter()
        self.proc.stdin.write(cmd)
        self.proc.stdin.flush()

        tokens: List[int] = []
        lps: List[str] = []
        done_line = ""
        while True:
            line = self.proc.stdout.readline()
            if not line:
                err_tail = self.stderr_path.read_text(encoding="utf-8", errors="ignore")[-2000:]
                raise RuntimeError(f"strata died during GEN:\n{err_tail}")
            line = line.strip()
            if line.startswith("T "):
                tokens.append(int(line.split()[1]))
            elif line.startswith("LP "):
                lps.append(line)
            elif line.startswith("DONE "):
                done_line = line
                break
            elif line.startswith("ERR "):
                raise RuntimeError(f"strata GEN error: {line}")
        wall_ms = (time.perf_counter() - t0) * 1000.0
        parts = done_line.split()
        # DONE n_gen n_prompt prompt_ms decode_ms finish draft_acc draft_off ...
        n_gen = int(parts[1])
        n_prompt = int(parts[2])
        prompt_ms = float(parts[3])
        decode_ms = float(parts[4])
        finish = parts[5]
        draft_acc = int(parts[6]) if len(parts) > 6 else 0
        draft_off = int(parts[7]) if len(parts) > 7 else 0
        return {
            "tokens": tokens,
            "lps": lps,
            "n_gen": n_gen,
            "n_prompt": n_prompt,
            "prompt_ms": prompt_ms,
            "decode_ms": decode_ms,
            "wall_ms": wall_ms,
            "finish": finish,
            "draft_acc": draft_acc,
            "draft_off": draft_off,
        }

    def close(self) -> str:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=15)
            except Exception:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except Exception:
                    self.proc.kill()
        self.stderr_f.close()
        txt = self.stderr_path.read_text(encoding="utf-8", errors="ignore")
        return txt


def parse_echoroute_stats(stderr_txt: str) -> Dict[str, dict]:
    out: Dict[str, dict] = {}
    for m in re.finditer(r"T=(\d+):\s+windows=(\d+)\s+avg_U=([\d.]+)\s+kept_pairs=([\d.]+)%", stderr_txt):
        out[f"T{m.group(1)}"] = {
            "windows": int(m.group(2)),
            "avg_U": float(m.group(3)),
            "kept_pairs_pct": float(m.group(4)),
        }
    return out


def eval_bilingual14(
    ple_gguf: Path,
    tok,
    arm_name: str,
    extra_args: List[str],
    env_extra: Optional[dict] = None,
    ref_tokens: Optional[List[List[int]]] = None,
    max_new: int = 256,
) -> dict:
    cli = StrataServeClient(ple_gguf, extra_args, env_extra=env_extra, max_ctx=4096)
    # Warmup 1 short call (16 tokens) so CUDA graphs are captured before timing
    w_ids = format_chat_qwen4(tok, "Count from 1 to 10.")
    _ = cli.gen(w_ids, max_new=16)

    per_prompt = []
    tot_gen = 0
    tot_dec_ms = 0.0
    tot_wall_ms = 0.0
    tot_acc = 0
    tot_off = 0
    parity_matches = 0
    all_toks: List[List[int]] = []

    for i, p in enumerate(BILINGUAL_14):
        pids = format_chat_qwen4(tok, p)
        res = cli.gen(pids, max_new=max_new)
        all_toks.append(res["tokens"])
        tot_gen += res["n_gen"]
        tot_dec_ms += res["decode_ms"]
        tot_wall_ms += res["wall_ms"]
        tot_acc += res["draft_acc"]
        tot_off += res["draft_off"]
        exact = None
        if ref_tokens is not None:
            exact = (res["tokens"] == ref_tokens[i])
            if exact:
                parity_matches += 1
        per_prompt.append({
            "idx": i,
            "n_gen": res["n_gen"],
            "prompt_ms": round(res["prompt_ms"], 2),
            "decode_ms": round(res["decode_ms"], 2),
            "wall_ms": round(res["wall_ms"], 2),
            "draft_acc": res["draft_acc"],
            "draft_off": res["draft_off"],
            "exact_vs_ar": exact,
        })

    stderr_txt = cli.close()
    er_stats = parse_echoroute_stats(stderr_txt)
    ls_stats = parse_luckyspec_stats(stderr_txt)
    dec_tps = tot_gen / max(tot_dec_ms / 1000.0, 1e-6)
    wall_tps = tot_gen / max(tot_wall_ms / 1000.0, 1e-6)
    # Split EN vs ZH prompts cleanly
    en_tok = sum(x["n_gen"] for i, x in enumerate(per_prompt) if not any("\u4e00" <= c <= "\u9fff" for c in BILINGUAL_14[i]))
    en_ms = sum(x["decode_ms"] for i, x in enumerate(per_prompt) if not any("\u4e00" <= c <= "\u9fff" for c in BILINGUAL_14[i]))
    zh_tok = sum(x["n_gen"] for i, x in enumerate(per_prompt) if any("\u4e00" <= c <= "\u9fff" for c in BILINGUAL_14[i]))
    zh_ms = sum(x["decode_ms"] for i, x in enumerate(per_prompt) if any("\u4e00" <= c <= "\u9fff" for c in BILINGUAL_14[i]))
    en_dec_tps = en_tok / max(en_ms / 1000.0, 1e-6)
    zh_dec_tps = zh_tok / max(zh_ms / 1000.0, 1e-6)
    acc_rate = (tot_acc / tot_off) if tot_off > 0 else 0.0
    verify_rounds = max(1, tot_gen - tot_acc)
    tpw = tot_gen / verify_rounds if tot_off > 0 else 1.0

    summary = {
        "arm": arm_name,
        "extra_args": extra_args,
        "env": env_extra or {},
        "total_tokens": tot_gen,
        "dec_tps": round(dec_tps, 2),
        "en_dec_tps": round(en_dec_tps, 2),
        "zh_dec_tps": round(zh_dec_tps, 2),
        "wall_tps": round(wall_tps, 2),
        "draft_acc": tot_acc,
        "draft_off": tot_off,
        "acc_rate": round(acc_rate, 4),
        "tpw": round(tpw, 3),
        "parity_vs_ar": f"{parity_matches}/14" if ref_tokens is not None else "ref",
        "echoroute_stats": er_stats,
        "luckyspec_stats": ls_stats,
        "per_prompt": per_prompt,
    }
    log(
        f"[B14] {arm_name:38s} | dec={dec_tps:6.2f} (EN={en_dec_tps:5.1f} ZH={zh_dec_tps:5.1f}) | "
        f"wall={wall_tps:6.2f} | acc={acc_rate*100:5.1f}% ({tot_acc}/{tot_off}) | tpw={tpw:.2f} | parity={summary['parity_vs_ar']}"
    )
    if ls_stats:
        log(f"      LS-STATS: {json.dumps(ls_stats)}")
    if er_stats:
        log(f"      ER-STATS: {json.dumps(er_stats)}")
    return summary, all_toks


def eval_batched_serving(
    ple_gguf: Path,
    tok,
    arm_name: str,
    batch_size: int,
    extra_args: List[str],
    env_extra: Optional[dict] = None,
    max_new: int = 128,
) -> dict:
    """Measure multi-request batched throughput using Strata's native --batch B + BGEN protocol."""
    cli = StrataServeClient(ple_gguf, ["--batch", str(batch_size), *extra_args], env_extra=env_extra, max_ctx=4096)
    assert cli.proc.stdin is not None and cli.proc.stdout is not None
    # Warmup 1 request
    _ = cli.gen(format_chat_qwen4(tok, "Hello!"), max_new=8)

    prompts = [format_chat_qwen4(tok, BILINGUAL_14[i % len(BILINGUAL_14)]) for i in range(batch_size)]
    t0 = time.perf_counter()
    # Admit all B slots sequentially (BGEN admits each slot after prefill), then wait for all B BDONE lines
    active_slots = set()
    for b, pids in enumerate(prompts):
        ids_s = ",".join(str(x) for x in pids)
        cli.proc.stdin.write(f"BGEN {b} {max_new} ckpt=0 {ids_s}\n")
        cli.proc.stdin.flush()
        # Read until BADM b ...
        while True:
            line = cli.proc.stdout.readline()
            if not line:
                raise RuntimeError("strata died during BGEN admit")
            s = line.strip()
            if s.startswith(f"BADM {b} "):
                if int(s.split()[2]) == 1:
                    active_slots.add(b)
                break
            elif s.startswith("ERR "):
                raise RuntimeError(f"strata BGEN error: {s}")

    t_decode_start = time.perf_counter()
    slot_tokens = {b: 0 for b in range(batch_size)}
    slot_ms = {}
    while active_slots:
        line = cli.proc.stdout.readline()
        if not line:
            raise RuntimeError("strata died during batch decode")
        s = line.strip()
        if s.startswith("BT "):
            b = int(s.split()[1])
            slot_tokens[b] += 1
        elif s.startswith("BDONE "):
            parts = s.split()
            b = int(parts[1])
            slot_tokens[b] = int(parts[2])
            slot_ms[b] = float(parts[4])
            active_slots.discard(b)
    t_end = time.perf_counter()
    stderr_txt = cli.close()

    tot_tok = sum(slot_tokens.values())
    dec_wall_s = max(t_end - t_decode_start, 1e-6)
    total_wall_s = max(t_end - t0, 1e-6)
    res = {
        "arm": arm_name,
        "batch": batch_size,
        "total_tokens": tot_tok,
        "agg_dec_tps": round(tot_tok / dec_wall_s, 2),
        "agg_wall_tps": round(tot_tok / total_wall_s, 2),
        "per_slot_tokens": slot_tokens,
        "echoroute_stats": parse_echoroute_stats(stderr_txt),
    }
    log(f"[BATCH B={batch_size}] {arm_name:32s} | agg_dec={res['agg_dec_tps']:6.2f} tok/s | agg_wall={res['agg_wall_tps']:6.2f} tok/s")
    return res


def run_stage0_setup() -> Tuple[Path, Path]:
    log("=== STAGE 0: Build Strata q4_lite (SM89) + Convert Qwen4-35B-A3B Assets ===")
    sh([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub", "datasets", "gguf"])
    if not (REPO / ".git").exists():
        sh(["git", "clone", "--depth", "1", "https://github.com/Niko1221/Strata.git", str(REPO)])

    # Apply surgical EchoRoute + LDCA + multi-shard patches
    sh([sys.executable, str(SCRIPTS / "patch_strata_q4.py"), str(REPO), str(SCRIPTS / "echoroute_strata.cuh")])

    if not BIN.exists():
        t0 = time.time()
        sh([
            "cmake", "-S", str(REPO / "engine"), "-B", str(BUILD), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DSTRATA_ENABLE_CUDA=ON",
            "-DSTRATA_NATIVE_EXPERTS=ON",
            "-DSTRATA_BUILD_TESTS=OFF",
            "-DSTRATA_BUILD_INKLING=OFF",
            "-DSTRATA_BUILD_INKLING2=OFF",
            "-DCMAKE_CUDA_ARCHITECTURES=89",
            "-DSTRATA_GEOMETRY=q4_lite",
        ])
        ncpu = str(os.cpu_count() or 12)
        sh(["cmake", "--build", str(BUILD), "--target", "strata", "-j", ncpu])
        log(f"[STAGE 0] Built strata q4_lite SM89 in {time.time()-t0:.1f}s -> {BIN}")

    trunk_shards, ple_shard, mtp_q8 = locate_qwen4_ggufs()

    if not TRUNK_GGUF.exists():
        sh([sys.executable, str(REPO / "terminal/tools/qwen4_split_gguf.py"), "--gguf", *[str(p) for p in trunk_shards], "--out", str(TRUNK_GGUF)])
    if not (PACK_DIR / "native_experts.txt").exists():
        sh([sys.executable, str(REPO / "terminal/tools/iq_pack.py"), "--gguf", str(TRUNK_GGUF), "--out", str(PACK_DIR), "--compat-bf16"])
    if not PROFILE_BIN.exists():
        sh([sys.executable, str(REPO / "terminal/tools/make_profile.py"), "--no-base", "--n-layer", "40", "--n-expert", "256", "--out", str(PROFILE_BIN)])
    if not (MTP_NATIVE / "experts.bin").exists():
        sh([sys.executable, str(REPO / "terminal/tools/mtp_qwen4_rt.py"), "--gguf", str(mtp_q8), "--out", str(MTP_NATIVE)])

    export_target_head_and_embed()
    warm_file_ram(ple_shard)
    return ple_shard, mtp_q8


def run_stage2_harvest_and_32k_vocab(ple_gguf: Path, tok, n_onpolicy: int = 350, max_gen: int = 448) -> Path:
    """Generate zero-contamination 5-domain on-policy rollouts, build 32K d2t draft_vocab.bin,
    and harvest exact BF16 R_final via Strata's built-in STRATA_PREFILL_DUMP_R_ALL!"""
    dvocab_path = HARVEST_DIR / "draft_vocab_32k.bin"
    r_all_path = HARVEST_DIR / "r_all.bf16"
    seqs_path = HARVEST_DIR / "seqs.json"
    rollouts_path = HARVEST_DIR / "onpolicy_rollouts.json"

    if dvocab_path.exists() and r_all_path.exists() and seqs_path.exists():
        log("[STAGE 2] Harvest + draft_vocab_32k.bin already complete, reusing.")
        return dvocab_path

    # Step 2a: Generate balanced 5-domain on-policy continuations (disjoint from all eval benchmarks!)
    if not rollouts_path.exists():
        prompts_file = SCRIPTS / "prompts_5dom_qwen4.jsonl"
        if not prompts_file.exists():
            sh([sys.executable, str(SCRIPTS / "build_5dom_prompts.py")])
            prompts_file = SCRIPTS / "prompts_5dom_qwen4.jsonl"
        rows = [json.loads(line) for line in prompts_file.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = rows[:n_onpolicy]
        log(f"[STAGE 2a] Generating {len(rows)} 5-domain on-policy rollouts (max_new={max_gen}) via Strata native MTP...")

        # Use batched --batch 6 for ~220+ tok/s! Native IQ pack needs --spec >= 2.
        B = 6
        cli = StrataServeClient(ple_gguf, ["--spec", "2", "--suffix-draft", "0", "--batch", str(B)], max_ctx=2048)
        assert cli.proc.stdin is not None and cli.proc.stdout is not None
        rollouts: List[dict] = []
        t0 = time.time()
        total_tok = 0

        for chunk_start in range(0, len(rows), B):
            batch_rows = rows[chunk_start : chunk_start + B]
            active: Dict[int, dict] = {}
            for b, item in enumerate(batch_rows):
                pids = format_chat_qwen4(tok, item["prompt"])
                # Mix greedy (40%) and light sampling temp=0.6 (60%) for rich coverage without nonsense
                use_sample = ((chunk_start + b) % 5) >= 2
                kv = f"ckpt=0 temperature=0.6 top_p=0.95 top_k=40 seed={202600 + chunk_start + b}" if use_sample else "ckpt=0"
                ids_s = ",".join(str(x) for x in pids)
                cli.proc.stdin.write(f"BGEN {b} {max_gen} {kv} {ids_s}\n")
                cli.proc.stdin.flush()
                tok_acc: List[int] = []
                while True:
                    line = cli.proc.stdout.readline()
                    if not line:
                        raise RuntimeError("strata died during harvest BGEN admit")
                    s = line.strip()
                    if s.startswith("T "):
                        tok_acc.append(int(s.split()[1]))
                    elif s.startswith(f"BADM {b} "):
                        cont = int(s.split()[2])
                        rec = {"item": item, "prompt_ids": pids, "gen_ids": tok_acc}
                        if cont == 1:
                            active[b] = rec
                        else:
                            full_ids = pids + tok_acc
                            if len(full_ids) >= 270:
                                rollouts.append({"id": item["id"], "dom_id": item["dom_id"], "on_policy": 1, "tokens": full_ids})
                                total_tok += len(full_ids)
                        break
                    elif s.startswith("ERR "):
                        raise RuntimeError(f"strata harvest error: {s}")
            while active:
                line = cli.proc.stdout.readline()
                if not line:
                    raise RuntimeError("strata died during harvest BGEN decode")
                s = line.strip()
                if s.startswith("BT "):
                    parts = s.split()
                    b, tid = int(parts[1]), int(parts[2])
                    if b in active:
                        active[b]["gen_ids"].append(tid)
                elif s.startswith("BDONE "):
                    b = int(s.split()[1])
                    if b in active:
                        rec = active.pop(b)
                        full_ids = rec["prompt_ids"] + rec["gen_ids"]
                        if len(full_ids) >= 270:
                            rollouts.append({"id": rec["item"]["id"], "dom_id": rec["item"]["dom_id"], "on_policy": 1, "tokens": full_ids})
                            total_tok += len(full_ids)
            if (chunk_start // B) % 10 == 0 or (chunk_start + B) >= len(rows):
                dt = max(time.time() - t0, 1e-3)
                log(f"[STAGE 2a] Rollout progress: {min(chunk_start+B, len(rows))}/{len(rows)} seqs | {len(rollouts)} kept | {total_tok:,} tok | {total_tok/dt:.1f} tok/s")
        cli.close()
        rollouts_path.write_text(json.dumps(rollouts), encoding="utf-8")
        log(f"[STAGE 2a] Saved {len(rollouts)} on-policy rollouts ({total_tok:,} tokens) -> {rollouts_path}")
    else:
        rollouts = json.loads(rollouts_path.read_text(encoding="utf-8"))

    # Step 2b: Build frequency-ranked 32,768-token d2t draft_vocab_32k.bin
    log("[STAGE 2b] Building 32,768-token frequency-ranked d2t draft_vocab_32k.bin (EN/ZH/Code/Math/JSON)...")
    meta = json.loads((HARVEST_DIR / "meta.json").read_text(encoding="utf-8"))
    V = int(meta["n_vocab"])
    counts: Counter = Counter()
    for r in rollouts:
        counts.update(r["tokens"])

    # Always include: (1) top observed tokens from 5-domain rollouts, (2) all ASCII / common Latin / code / math
    # tokens (low IDs), (3) top common CJK/Han tokens so ZH coverage stays >99%!
    chosen: List[int] = []
    seen = set()

    def add_id(tid: int) -> None:
        if 0 <= tid < V and tid not in seen and len(chosen) < 32768:
            seen.add(tid)
            chosen.append(tid)

    # First: every token seen in our balanced 5-domain corpus, sorted by frequency descending
    for tid, _ in counts.most_common():
        add_id(int(tid))

    # Second: add core low-ID BPE merges (ASCII, code punctuation, digits, common English subwords)
    for tid in range(min(V, 16000)):
        add_id(tid)
        if len(chosen) >= 32768:
            break

    # Third: if still < 32768, add common CJK / Han single-char & 2-char tokens from tokenizer vocab
    if len(chosen) < 32768:
        for tid in range(V):
            if tid in seen:
                continue
            try:
                s = tok.token_bytes(tid).decode("utf-8")
                if any(0x4E00 <= ord(c) <= 0x9FFF for c in s):
                    add_id(tid)
                    if len(chosen) >= 32768:
                        break
            except Exception:
                pass
    # Fill any remainder sequentially
    for tid in range(V):
        if len(chosen) >= 32768:
            break
        add_id(tid)

    d2t_arr = np.asarray(sorted(chosen), dtype=np.int32)
    assert len(d2t_arr) == 32768
    dvocab_path.write_bytes(d2t_arr.tobytes())
    chosen_set = set(chosen)
    cov_tot = sum(cnt for tid, cnt in counts.items() if tid in chosen_set) / max(1, sum(counts.values()))
    log(f"[STAGE 2b] Wrote {dvocab_path} (32,768 ids, 5-domain rollout token coverage={cov_tot*100:.2f}%)")

    # Step 2c: Teacher-force harvest exact BF16 R_final via STRATA_PREFILL_DUMP_R_ALL!
    log("[STAGE 2c] Teacher-forcing rollouts through Strata Prefill (STRATA_PREFILL_DUMP_R_ALL)...")
    if r_all_path.exists():
        r_all_path.unlink()
    cli = StrataServeClient(
        ple_gguf,
        ["--spec", "2", "--suffix-draft", "0"],
        env_extra={"STRATA_PREFILL_DUMP_R_ALL": str(r_all_path)},
        max_ctx=2048,
    )
    D_bytes = 4 * int(meta["hidden_size"]) * 2  # 4 * 2048 * 2 = 16384 B/row
    seqs_meta: List[dict] = []
    row_cursor = 0
    t0 = time.time()
    for idx, r in enumerate(rollouts):
        toks = r["tokens"][:1024]
        if len(toks) < 260:
            continue
        _ = cli.gen(toks, max_new=0, kv_opts=["prefill=1"])
        cur_bytes = r_all_path.stat().st_size if r_all_path.exists() else 0
        assert cur_bytes % D_bytes == 0, f"Misaligned r_all.bf16 bytes={cur_bytes}"
        new_rows = (cur_bytes // D_bytes) - row_cursor
        if new_rows != len(toks) - 1:
            log(f"[WARN] seq {idx}: expected {len(toks)-1} R rows, got {new_rows} (skipping if mismatched)")
            row_cursor += new_rows
            continue
        seqs_meta.append({
            "id": r["id"],
            "dom_id": r["dom_id"],
            "on_policy": r["on_policy"],
            "row_start": row_cursor,
            "n_rows": new_rows,
            "tokens": toks,
        })
        row_cursor += new_rows
        if (idx + 1) % 50 == 0 or (idx + 1) == len(rollouts):
            dt = max(time.time() - t0, 1e-3)
            log(f"[STAGE 2c] Harvested {idx+1}/{len(rollouts)} seqs | {row_cursor:,} BF16 rows ({cur_bytes/1e9:.2f} GB) | {row_cursor/dt:.0f} tok/s")
    cli.close()
    seqs_path.write_text(json.dumps(seqs_meta), encoding="utf-8")
    log(f"[STAGE 2c] COMPLETE: {len(seqs_meta)} aligned sequences, {row_cursor:,} exact BF16 R_final rows.")
    return dvocab_path


def eval_quality_suite(
    ple_gguf: Path,
    tok,
    arm_name: str,
    extra_args: List[str],
    env_extra: Optional[dict] = None,
) -> dict:
    """Zero-contamination quality suite:
      1. WikiText-2 Perplexity (STRATA_LOGPOS exact teacher-forced NLL over 64 chunks x 512 tokens)
      2. ARC-Challenge (200q exact 4-way MCQ logprob via Strata logprobs=4 allowed=...)
      3. GSM8K (100q 512-tok greedy generation + exact numerical answer grader, also reporting dec_tps!)
    """
    from datasets import load_dataset
    res: dict = {"arm": arm_name}

    # --- 1. WikiText-2 Perplexity via STRATA_LOGPOS ---
    log(f"[QUALITY] {arm_name}: WikiText-2 PPL (STRATA_LOGPOS)...")
    wt2_cache = WORK / "wikitext2_tokens.json"
    if wt2_cache.exists():
        wt_chunks = json.loads(wt2_cache.read_text(encoding="utf-8"))
    else:
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(x["text"] for x in ds if x["text"].strip())
        all_ids = tok.encode(text, parse_special=False)
        wt_chunks = [all_ids[i : i + 512] for i in range(0, min(len(all_ids) - 512, 64 * 512), 512)]
        wt2_cache.write_text(json.dumps(wt_chunks), encoding="utf-8")

    lp_file = OUT_DIR / f"wt2_logpos_{re.sub(r'[^a-zA-Z0-9_]', '_', arm_name)}.txt"
    if lp_file.exists():
        lp_file.unlink()
    env_wt = dict(env_extra or {})
    env_wt["STRATA_LOGPOS"] = str(lp_file)
    # --short-read 600 routes every 512-token chunk through verify windows + STRATA_LOGPOS (and exercises EchoRoute)!
    cli = StrataServeClient(ple_gguf, ["--short-read", "600", *extra_args], env_extra=env_wt, max_ctx=1024)
    for ch in wt_chunks[:32]:  # 32 x 512 = 16,384 tokens!
        _ = cli.gen(ch, max_new=1)
    cli.close()
    nll_sum = 0.0
    nll_cnt = 0
    if lp_file.exists():
        for line in lp_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) >= 3:
                try:
                    lp = float(parts[2])
                    if math.isfinite(lp):
                        nll_sum += -lp
                        nll_cnt += 1
                except ValueError:
                    pass
    ppl = math.exp(nll_sum / max(1, nll_cnt)) if nll_cnt > 0 else float("nan")
    res["wikitext2_ppl"] = round(ppl, 4)
    res["wikitext2_tokens"] = nll_cnt
    log(f"[QUALITY] {arm_name}: WikiText-2 PPL = {ppl:.4f} ({nll_cnt} tokens)")

    # --- 2. ARC-Challenge (200q) exact 4-way MCQ ---
    log(f"[QUALITY] {arm_name}: ARC-Challenge (200q)...")
    arc_ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test").select(range(200))
    choice_letters = ["A", "B", "C", "D"]
    letter_ids = [tok.encode(ch, parse_special=False)[-1] for ch in choice_letters]
    allowed_str = ",".join(str(x) for x in letter_ids)
    cli = StrataServeClient(ple_gguf, ["--prompt-cache", "0", *extra_args], env_extra=env_extra, max_ctx=2048)
    arc_ok = 0
    arc_tot = 0
    for row in arc_ds:
        labels = row["choices"]["label"]
        texts = row["choices"]["text"]
        # Normalize numeric labels 1..4 to A..D
        norm_map = {"1": "A", "2": "B", "3": "C", "4": "D"}
        ans = norm_map.get(str(row["answerKey"]).strip(), str(row["answerKey"]).strip())
        if ans not in choice_letters:
            continue
        lines = [f"Question: {row['question']}", "Choices:"]
        for lb, tx in zip(labels, texts):
            lines.append(f"{norm_map.get(str(lb), str(lb))}. {tx}")
        lines.append("Answer with a single letter (A, B, C, or D).")
        prompt_text = "\n".join(lines)
        pids = format_chat_qwen4(tok, prompt_text)
        out = cli.gen(pids, max_new=1, kv_opts=[f"logprobs=4", f"allowed={allowed_str}"])
        pred_letter = None
        if out["lps"]:
            # Strata format: "LP <chosen_lp> <other_allowed_id>:<lp> ..." (chosen token is omitted from id:lp list!)
            lp_parts = out["lps"][0].split()
            best_lp = -1e18
            if out["tokens"] and len(lp_parts) >= 2:
                try:
                    t0 = int(out["tokens"][0])
                    lp0 = float(lp_parts[1])
                    if t0 in letter_ids and math.isfinite(lp0) and lp0 > best_lp:
                        best_lp = lp0
                        pred_letter = choice_letters[letter_ids.index(t0)]
                except ValueError:
                    pass
            for item in lp_parts[2:]:
                if ":" in item:
                    tid_s, lp_s = item.split(":", 1)
                    tid, lp_v = int(tid_s), float(lp_s)
                    if tid in letter_ids and math.isfinite(lp_v) and lp_v > best_lp:
                        best_lp = lp_v
                        pred_letter = choice_letters[letter_ids.index(tid)]
        if pred_letter is None and out["tokens"]:
            t0 = out["tokens"][0]
            if t0 in letter_ids:
                pred_letter = choice_letters[letter_ids.index(t0)]
        arc_ok += int(pred_letter == ans)
        arc_tot += 1
    cli.close()
    res["arc_challenge_acc"] = f"{arc_ok}/{arc_tot}"
    res["arc_challenge_pct"] = round(100.0 * arc_ok / max(1, arc_tot), 2)
    log(f"[QUALITY] {arm_name}: ARC-Challenge = {arc_ok}/{arc_tot} ({res['arc_challenge_pct']}%)")

    # --- 3. GSM8K (100q) real generation + exact math grader ---
    log(f"[QUALITY] {arm_name}: GSM8K (100q, 512 tok greedy)...")
    gsm_ds = load_dataset("openai/gsm8k", "main", split="test").select(range(100))

    def extract_num(text: str) -> Optional[str]:
        m = re.findall(r"####\s*([-+]?\d[\d,]*\.?\d*)", text)
        if m:
            return m[-1].replace(",", "").rstrip(".")
        m2 = re.findall(r"\\boxed\{([^{}]+)\}", text)
        if m2:
            nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", m2[-1])
            if nums:
                return nums[-1].replace(",", "").rstrip(".")
        nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)
        return nums[-1].replace(",", "").rstrip(".") if nums else None

    cli = StrataServeClient(ple_gguf, ["--prompt-cache", "0", *extra_args], env_extra=env_extra, max_ctx=2048)
    gsm_ok = 0
    gsm_gen_tok = 0
    gsm_dec_ms = 0.0
    gsm_wall_ms = 0.0
    for row in gsm_ds:
        gold = extract_num(row["answer"])
        prompt = f"Solve the following math problem step by step and end your answer with '#### <number>'.\n\n{row['question']}"
        pids = format_chat_qwen4(tok, prompt)
        out = cli.gen(pids, max_new=512)
        gsm_gen_tok += out["n_gen"]
        gsm_dec_ms += out["decode_ms"]
        gsm_wall_ms += out["wall_ms"]
        decoded = tok.decode(out["tokens"])
        pred = extract_num(decoded)
        try:
            if gold is not None and pred is not None and abs(float(gold) - float(pred)) < 1e-4:
                gsm_ok += 1
        except ValueError:
            pass
    stderr_txt = cli.close()
    res["gsm8k_acc"] = f"{gsm_ok}/100"
    res["gsm8k_dec_tps"] = round(gsm_gen_tok / max(gsm_dec_ms / 1000.0, 1e-6), 2)
    res["gsm8k_wall_tps"] = round(gsm_gen_tok / max(gsm_wall_ms / 1000.0, 1e-6), 2)
    res["gsm8k_echoroute_stats"] = parse_echoroute_stats(stderr_txt)
    log(f"[QUALITY] {arm_name}: GSM8K = {gsm_ok}/100 | dec={res['gsm8k_dec_tps']} tok/s | wall={res['gsm8k_wall_tps']} tok/s")
    return res


def eval_humaneval_and_math(
    ple_gguf: Path,
    tok,
    arm_name: str,
    extra_args: List[str],
    env_extra: Optional[dict] = None,
    run_humaneval: bool = True,
    run_math100: bool = True,
) -> dict:
    """Evaluates Full HumanEval-164 + MATH-500 (first 100) using Paper 1's exact graders + saves per-item JSONLs."""
    sys.path.insert(0, "/content/luckyspec_l4/eval")
    import graders as P1G  # type: ignore
    from datasets import load_dataset

    res: dict = {"arm": arm_name}
    slug = re.sub(r"[^a-zA-Z0-9_]", "_", arm_name)
    ckpt_dir = OUT_DIR / "luckyspec_ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if run_humaneval:
        log(f"[HE-164] {arm_name}: Full HumanEval-164 (max_new=512)...")
        he_items = P1G.load_humaneval_full(WORK / "p1_cache") if hasattr(P1G, "load_humaneval_full") else list(load_dataset("openai/openai_humaneval", split="test"))
        cli = StrataServeClient(ple_gguf, extra_args, env_extra=env_extra, max_ctx=2048)
        he_ok = 0
        he_tok = 0
        he_dec_ms = 0.0
        he_wall_ms = 0.0
        he_ckpt = ckpt_dir / f"humaneval164_{slug}.jsonl"
        with he_ckpt.open("w", encoding="utf-8") as fout:
            for idx, item in enumerate(he_items):
                prompt = f"Complete the following Python function. Output ONLY the completed code in a ```python``` block.\n\n```python\n{item['prompt']}\n```"
                pids = format_chat_qwen4(tok, prompt)
                out = cli.gen(pids, max_new=512)
                text = tok.decode(out["tokens"])
                g_res = P1G.grade_humaneval(item["prompt"], text, item["test"], item["entry_point"])
                passed = bool(g_res[0]) if isinstance(g_res, tuple) else bool(g_res)
                he_ok += int(passed)
                he_tok += out["n_gen"]
                he_dec_ms += out["decode_ms"]
                he_wall_ms += out["wall_ms"]
                fout.write(json.dumps({
                    "task_id": item.get("task_id", idx), "passed": passed,
                    "n_gen": out["n_gen"], "decode_ms": round(out["decode_ms"], 2),
                    "draft_acc": out["draft_acc"], "draft_off": out["draft_off"],
                }) + "\n")
                if (idx + 1) % 40 == 0 or (idx + 1) == len(he_items):
                    log(f"  [HE-164] {arm_name}: {idx+1}/{len(he_items)} pass={he_ok}/{idx+1} dec={he_tok/max(he_dec_ms/1000,1e-6):.1f} tok/s")
        stderr_txt = cli.close()
        res["humaneval_pass"] = f"{he_ok}/{len(he_items)}"
        res["humaneval_pct"] = round(100.0 * he_ok / max(1, len(he_items)), 2)
        res["humaneval_dec_tps"] = round(he_tok / max(he_dec_ms / 1000.0, 1e-6), 2)
        res["humaneval_wall_tps"] = round(he_tok / max(he_wall_ms / 1000.0, 1e-6), 2)
        res["humaneval_ls_stats"] = parse_luckyspec_stats(stderr_txt)
        log(f"[HE-164] {arm_name}: DONE pass@1={res['humaneval_pass']} ({res['humaneval_pct']}%) | dec={res['humaneval_dec_tps']} tok/s")

    if run_math100:
        log(f"[MATH-100] {arm_name}: MATH-500 first 100 (max_new=1024)...")
        math_ds = load_dataset("HuggingFaceH4/MATH-500", split="test").select(range(100))
        cli = StrataServeClient(ple_gguf, extra_args, env_extra=env_extra, max_ctx=3072)
        m_ok = 0
        m_tok = 0
        m_dec_ms = 0.0
        m_wall_ms = 0.0
        m_ckpt = ckpt_dir / f"math100_{slug}.jsonl"
        grade_math_fn = getattr(P1G, "grade_math500", None) or getattr(P1G, "grade_math", None)
        with m_ckpt.open("w", encoding="utf-8") as fout:
            for idx, item in enumerate(math_ds):
                prompt = f"Solve the following mathematics problem step by step and place your final answer inside \\boxed{{}}.\n\n{item['problem']}"
                pids = format_chat_qwen4(tok, prompt)
                out = cli.gen(pids, max_new=1024)
                text = tok.decode(out["tokens"])
                if grade_math_fn is not None:
                    g_res = grade_math_fn(text, item["answer"])
                    passed = bool(g_res[0]) if isinstance(g_res, tuple) else bool(g_res)
                else:
                    bx = re.findall(r"\\boxed\{([^{}]+)\}", text)
                    pred = bx[-1].strip() if bx else ""
                    passed = (pred.replace(" ", "") == str(item["answer"]).strip().replace(" ", ""))
                m_ok += int(passed)
                m_tok += out["n_gen"]
                m_dec_ms += out["decode_ms"]
                m_wall_ms += out["wall_ms"]
                fout.write(json.dumps({
                    "idx": idx, "passed": passed, "gold": item["answer"],
                    "n_gen": out["n_gen"], "decode_ms": round(out["decode_ms"], 2),
                }) + "\n")
                if (idx + 1) % 25 == 0 or (idx + 1) == 100:
                    log(f"  [MATH-100] {arm_name}: {idx+1}/100 acc={m_ok}/{idx+1} dec={m_tok/max(m_dec_ms/1000,1e-6):.1f} tok/s")
        stderr_txt = cli.close()
        res["math100_acc"] = f"{m_ok}/100"
        res["math100_dec_tps"] = round(m_tok / max(m_dec_ms / 1000.0, 1e-6), 2)
        res["math100_wall_tps"] = round(m_tok / max(m_wall_ms / 1000.0, 1e-6), 2)
        res["math100_ls_stats"] = parse_luckyspec_stats(stderr_txt)
        log(f"[MATH-100] {arm_name}: DONE acc={res['math100_acc']} | dec={res['math100_dec_tps']} tok/s")
    return res


def main() -> None:
    results_path = OUT_DIR / "STRATA_QWEN4_L4_PLANB_RESULTS.json"
    results: dict = json.loads(results_path.read_text(encoding="utf-8")) if results_path.exists() else {}

    def save_results() -> None:
        results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Stage 0
    ple_gguf, _ = run_stage0_setup()
    tok = load_strata_tokenizer()
    meta_loaded = json.loads((HARVEST_DIR / "meta.json").read_text(encoding="utf-8"))
    redzone_path = build_redzone_mask(tok, int(meta_loaded["n_vocab"]), REDZONE_BIN)

    # Stage 1: AR + Native MTP (248K Q8_0) Baselines (Strata max --spec is 8, i.e. N=1..7 drafts)
    ref_ar_path = OUT_DIR / "ref_ar_tokens.json"
    s1 = results.setdefault("stage1_baselines", {})
    if "strata_ar" not in s1 or not ref_ar_path.exists():
        log("=== STAGE 1: Strata AR & Native MTP (248K Q8_0) Baselines on Bilingual-14 ===")
        ar_sum, ar_toks = eval_bilingual14(ple_gguf, tok, "strata_ar", ["--spec", "2"])
        ref_ar_path.write_text(json.dumps(ar_toks), encoding="utf-8")
        s1["strata_ar"] = ar_sum
        save_results()
    ar_toks = json.loads(ref_ar_path.read_text(encoding="utf-8"))
    for spec in (3, 5, 7, 8):
        key = f"native_mtp_248k_N{spec-1}"
        if key not in s1:
            arm_sum, _ = eval_bilingual14(
                ple_gguf, tok, key,
                ["--mtp", str(MTP_NATIVE), "--spec", str(spec), "--spec-min-p", "0"],
                ref_tokens=ar_toks,
            )
            s1[key] = arm_sum
            save_results()

    # Stage 2: 5-Domain Rollout + 32K d2t + BF16 R_final Harvest
    dvocab_32k = run_stage2_harvest_and_32k_vocab(ple_gguf, tok, n_onpolicy=350, max_gen=448)

    # Stage 3: Zero-Train Compression Ablation (Native MTP + 32K d2t + --mtp-q4 all)
    s3 = results.setdefault("stage3_zerotrain_32k", {})
    for spec in (3, 5, 7, 8):
        key = f"native_mtp_32k_q4_N{spec-1}"
        if key not in s3:
            log("=== STAGE 3: Zero-Train Ablation (Native MTP + 32K d2t + Q4_0) ===")
            arm_sum, _ = eval_bilingual14(
                ple_gguf, tok, key,
                ["--mtp", str(MTP_NATIVE), "--mtp-q4", "all", "--mtp-draft-vocab", str(dvocab_32k), "--spec", str(spec), "--spec-min-p", "0"],
                ref_tokens=ar_toks,
            )
            s3[key] = arm_sum
            save_results()

    # Stage 4: Train Stage 1 LLR-MTP-32K on L4
    if not (TRAIN_OUT / "train_history.json").exists():
        log("=== STAGE 4: Training Stage 1 LLR-MTP-32K on L4 (45 min, 8-step EAGLE-3 TTT + LDCA + Q4 QAT) ===")
        sh([
            sys.executable, str(SCRIPTS / "train_mtp_qwen4_l4.py"),
            "--harvest-dir", str(HARVEST_DIR),
            "--mtp-init-dir", str(MTP_NATIVE),
            "--draft-vocab", str(dvocab_32k),
            "--out-dir", str(TRAIN_OUT),
            "--k-steps", "8",
            "--seq-len", "256",
            "--batch-size", "2",
            "--grad-accum", "4",
            "--lora-rank", "64",
            "--train-topk", "6",
            "--dual-topk",
            "--qat-q4-frac", "0.55",
            "--expert-fmt", "q4_0",
            "--max-train-minutes", "45",
            "--eval-every-minutes", "10",
            "--export-wise-alphas", "0.50,0.70,0.85",
        ])

    # Stage 4b: Sweep WiSE-FT alpha x LDCA Kd x Spec N on Bilingual-14 to pick Stage 1 Champion
    if "stage4_llr_mtp_sweep" not in results:
        log("=== STAGE 4b: Stage 1 LLR-MTP-32K WiSE-FT x LDCA Kd x Spec N Sweep ===")
        s4 = {}
        wise_root = TRAIN_OUT.parent / "wise_ft_qwen4"
        candidates = [
            ("llr_a100", TRAIN_OUT),
            ("llr_a85", wise_root / "wise_a85"),
            ("llr_a70", wise_root / "wise_a70"),
        ]
        best_dec = -1.0
        best_cfg: dict = {}
        # First compare alphas at N=6 (spec=7), Kd=6
        for cname, cdir in candidates:
            if not (cdir / "experts.bin").exists():
                continue
            arm_sum, _ = eval_bilingual14(
                ple_gguf, tok, f"{cname}_k6_N6",
                ["--mtp", str(cdir), "--mtp-q4", "all", "--mtp-draft-vocab", str(dvocab_32k), "--spec", "7", "--spec-min-p", "0"],
                env_extra={"STRATA_MTP_TOPK": "6"},
                ref_tokens=ar_toks,
            )
            s4[f"{cname}_k6_N6"] = arm_sum
            if arm_sum["dec_tps"] > best_dec:
                best_dec = arm_sum["dec_tps"]
                best_cfg = {"name": cname, "dir": str(cdir)}

        champ_dir = Path(best_cfg["dir"])
        champ_name = best_cfg["name"]
        # Sweep N=2,4,6,7 (spec=3,5,7,8) and Kd=4,6,8 on winning alpha
        best_n_dec = -1.0
        best_n = 7
        best_kd = 6
        for kd in (4, 6, 8):
            for spec in (3, 5, 7, 8):
                key = f"{champ_name}_k{kd}_N{spec-1}"
                if key in s4:
                    arm_sum = s4[key]
                else:
                    arm_sum, _ = eval_bilingual14(
                        ple_gguf, tok, key,
                        ["--mtp", str(champ_dir), "--mtp-q4", "all", "--mtp-draft-vocab", str(dvocab_32k), "--spec", str(spec), "--spec-min-p", "0"],
                        env_extra={"STRATA_MTP_TOPK": str(kd)},
                        ref_tokens=ar_toks,
                    )
                    s4[key] = arm_sum
                    results["stage4_llr_mtp_sweep"] = s4
                    save_results()
                if arm_sum["dec_tps"] > best_n_dec:
                    best_n_dec = arm_sum["dec_tps"]
                    best_n = spec
                    best_kd = kd
        # Also test Strata's confidence-adaptive --spec-min-p 0.35 on the winning head at spec=8
        arm_adap, _ = eval_bilingual14(
            ple_gguf, tok, f"{champ_name}_k{best_kd}_N7_minp035",
            ["--mtp", str(champ_dir), "--mtp-q4", "all", "--mtp-draft-vocab", str(dvocab_32k), "--spec", "8", "--spec-min-p", "0.35"],
            env_extra={"STRATA_MTP_TOPK": str(best_kd)},
            ref_tokens=ar_toks,
        )
        s4[f"{champ_name}_k{best_kd}_N7_minp035"] = arm_adap

        results["stage4_llr_mtp_sweep"] = s4
        results["stage1_champion"] = {
            "name": champ_name, "dir": str(champ_dir),
            "best_spec": best_n, "best_kd": best_kd, "best_dec_tps": best_n_dec,
        }
        save_results()

    champ = results["stage1_champion"]
    champ_dir = Path(champ["dir"])
    champ_kd = int(champ["best_kd"])
    champ_spec = int(champ["best_spec"])
    # Test EchoRoute at best_spec, spec=7 (N=6), and spec=8 (N=7, max Strata verify window!)
    eval_specs = sorted(set([champ_spec, 7, 8]))

    # Stage 5a: Calibrate 40-layer EchoRoute sigma_l (<1s)
    sigma_path = OUT_DIR / "sigma_40.txt"
    if not sigma_path.exists():
        log("=== STAGE 5a: Calibrating 40-layer EchoRoute sigma_l ===")
        cli = StrataServeClient(
            ple_gguf, ["--spec", "2"],
            env_extra={"STRATA_ECHOROUTE": "calib", "STRATA_ECHOROUTE_SIGMA": str(sigma_path)},
            max_ctx=2048,
        )
        _ = cli.gen(format_chat_qwen4(tok, BILINGUAL_14[0]), max_new=64)
        cal_log = cli.close()
        log(f"[STAGE 5a] Calibration log:\n" + "\n".join(l for l in cal_log.splitlines() if "echoroute" in l.lower()))

    # Stage 5b: Stage 1 + Stage 2 EchoRoute Stacking on Bilingual-14 (per-arm resumable)
    s5 = results.setdefault("stage5_echoroute_stacking", {})
    for spec in eval_specs:
        base_args = ["--mtp", str(champ_dir), "--mtp-q4", "all", "--mtp-draft-vocab", str(dvocab_32k), "--spec", str(spec), "--spec-min-p", "0"]
        for mode in ("gamma0", "balanced", "fast", "fast_prune"):
            key = f"llr32k_N{spec-1}_er_{mode}"
            if key in s5:
                continue
            log(f"=== STAGE 5b: EchoRoute Stacking ({key}) ===")
            env_er = {
                "STRATA_MTP_TOPK": str(champ_kd),
                "STRATA_ECHOROUTE": mode,
                "STRATA_ECHOROUTE_SIGMA": str(sigma_path),
                "STRATA_ECHOROUTE_STATS": "1",
            }
            arm_sum, _ = eval_bilingual14(
                ple_gguf, tok, key,
                base_args, env_extra=env_er, ref_tokens=ar_toks,
            )
            s5[key] = arm_sum
            save_results()

    # Stage 5c: Multi-request batched serving (B=4, B=8, per-arm resumable)
    s5b = results.setdefault("stage5_batched_serving", {})
    for bs in (4, 8):
        if f"ar_B{bs}" not in s5b:
            log(f"=== STAGE 5c: Multi-Request Batched Serving (ar_B{bs}) ===")
            s5b[f"ar_B{bs}"] = eval_batched_serving(ple_gguf, tok, f"ar_B{bs}", bs, ["--spec", "2"])
            save_results()
        if f"llr32k_batchmtp_B{bs}" not in s5b:
            log(f"=== STAGE 5c: Multi-Request Batched Serving (llr32k_batchmtp_B{bs}) ===")
            s5b[f"llr32k_batchmtp_B{bs}"] = eval_batched_serving(
                ple_gguf, tok, f"llr32k_batchmtp_B{bs}", bs,
                ["--mtp", str(champ_dir), "--mtp-q4", "all", "--mtp-draft-vocab", str(dvocab_32k), "--spec", "4", "--batch-mtp"],
                env_extra={"STRATA_MTP_TOPK": str(champ_kd)},
            )
            save_results()

    # Stage 5d: Zero-Contamination Quality Benchmarks (WikiText-2 PPL, ARC-Challenge 200q, GSM8K 100q, per-arm resumable)
    q_res = results.setdefault("stage5_quality", {})
    champ_args_5d = ["--mtp", str(champ_dir), "--mtp-q4", "all", "--mtp-draft-vocab", str(dvocab_32k), "--spec", str(champ_spec), "--spec-min-p", "0"]
    q_arms = [
        ("stage1_llr_mtp_32k_lossless", champ_args_5d, {"STRATA_MTP_TOPK": str(champ_kd), "STRATA_ECHOROUTE": "off"}),
        ("stage1_plus_er_balanced", champ_args_5d, {"STRATA_MTP_TOPK": str(champ_kd), "STRATA_ECHOROUTE": "balanced", "STRATA_ECHOROUTE_SIGMA": str(sigma_path), "STRATA_ECHOROUTE_STATS": "1"}),
        ("stage1_plus_er_fast", champ_args_5d, {"STRATA_MTP_TOPK": str(champ_kd), "STRATA_ECHOROUTE": "fast", "STRATA_ECHOROUTE_SIGMA": str(sigma_path), "STRATA_ECHOROUTE_STATS": "1"}),
    ]
    for qname, qargs, qenv in q_arms:
        if qname in q_res:
            continue
        log(f"=== STAGE 5d: Quality Benchmarks ({qname}) ===")
        q_res[qname] = eval_quality_suite(ple_gguf, tok, qname, qargs, env_extra=qenv)
        save_results()

    # Stage 5e: LuckySpec Stacking + Standalone Suite on Strata (per-arm resumable!)
    ls_res: dict = results.setdefault("stage5e_luckyspec_stacking", {"b14_profiled": {}, "b14_clean": {}, "standalone_native_n2": {}, "quality_he_gsm_math": {}})
    for _k in ("b14_profiled", "b14_clean", "standalone_native_n2", "quality_he_gsm_math"):
        ls_res.setdefault(_k, {})
    if True:
        champ_args = ["--mtp", str(champ_dir), "--mtp-q4", "all", "--mtp-draft-vocab", str(dvocab_32k), "--spec", str(champ_spec), "--spec-min-p", "0"]
        iso_b = 14 if champ_spec <= 5 else 16
        rz_env = {"STRATA_LUCKSPEC_REDZONE": str(redzone_path)}
        base_kd = {"STRATA_MTP_TOPK": str(champ_kd), **rz_env}

        # 1. Profiled Bilingual-14 on Stage 1 LLR-MTP-32K (exact |U_raw| -> |U_kept|, starved_pct, max_L)
        prof_arms = [
            ("llr32k_unpruned_prof", {**base_kd, "LUCKSPEC_PROFILE": "1"}),
            (f"llr32k_moespec_B{iso_b}_prof", {**base_kd, "LUCKSPEC_PRUNE": "6", "LUCKSPEC_BUDGET_B": str(iso_b), "LUCKSPEC_PROTECT": "0", "LUCKSPEC_PROFILE": "1"}),
            ("llr32k_ls_prune_prof", {**base_kd, "LUCKSPEC_MODE": "luckyspec_prune", "LUCKSPEC_PROFILE": "1"}),
            ("llr32k_ls_full_d30_prof", {**base_kd, "LUCKSPEC_MODE": "luckyspec_full", "LUCKSPEC_PROFILE": "1"}),
            ("llr32k_ls_full_d55_prof", {**base_kd, "LUCKSPEC_MODE": "luckyspec_full_d55", "LUCKSPEC_PROFILE": "1"}),
            ("llr32k_er_bal_plus_ls_prune_prof", {**base_kd, "STRATA_ECHOROUTE": "balanced", "STRATA_ECHOROUTE_SIGMA": str(sigma_path), "STRATA_ECHOROUTE_STATS": "1", "LUCKSPEC_MODE": "luckyspec_prune", "LUCKSPEC_PROFILE": "1"}),
            ("llr32k_er_bal_plus_ls_full_d30_prof", {**base_kd, "STRATA_ECHOROUTE": "balanced", "STRATA_ECHOROUTE_SIGMA": str(sigma_path), "STRATA_ECHOROUTE_STATS": "1", "LUCKSPEC_MODE": "luckyspec_full", "LUCKSPEC_PROFILE": "1"}),
        ]
        for aname, aenv in prof_arms:
            if aname in ls_res["b14_profiled"]:
                continue
            log(f"=== STAGE 5e-prof: {aname} ===")
            ls_res["b14_profiled"][aname], _ = eval_bilingual14(ple_gguf, tok, aname, champ_args, env_extra=aenv, ref_tokens=ar_toks)
            save_results()

        # 2. Clean (unprofiled) Bilingual-14 for exact wall/decode speedup on LLR-MTP-32K + Standalone Native MTP N=2
        clean_arms = [
            (f"llr32k_moespec_B{iso_b}", champ_args, {**base_kd, "LUCKSPEC_PRUNE": "6", "LUCKSPEC_BUDGET_B": str(iso_b), "LUCKSPEC_PROTECT": "0"}),
            ("llr32k_ls_prune", champ_args, {**base_kd, "LUCKSPEC_MODE": "luckyspec_prune"}),
            ("llr32k_ls_full_d30", champ_args, {**base_kd, "LUCKSPEC_MODE": "luckyspec_full"}),
            ("llr32k_ls_full_d55", champ_args, {**base_kd, "LUCKSPEC_MODE": "luckyspec_full_d55"}),
            ("llr32k_er_bal_plus_ls_prune", champ_args, {**base_kd, "STRATA_ECHOROUTE": "balanced", "STRATA_ECHOROUTE_SIGMA": str(sigma_path), "LUCKSPEC_MODE": "luckyspec_prune"}),
            ("llr32k_er_bal_plus_ls_full_d30", champ_args, {**base_kd, "STRATA_ECHOROUTE": "balanced", "STRATA_ECHOROUTE_SIGMA": str(sigma_path), "LUCKSPEC_MODE": "luckyspec_full"}),
        ]
        for aname, aargs, aenv in clean_arms:
            if aname in ls_res["b14_clean"]:
                continue
            log(f"=== STAGE 5e-clean: {aname} ===")
            ls_res["b14_clean"][aname], _ = eval_bilingual14(ple_gguf, tok, aname, aargs, env_extra=aenv, ref_tokens=ar_toks)
            save_results()

        # Standalone on Native MTP (N=2, spec=3) on Strata
        nat_n2_args = ["--mtp", str(MTP_NATIVE), "--spec", "3", "--spec-min-p", "0"]
        for aname, aenv in [
            ("native_n2_moespec_B10", {**rz_env, "LUCKSPEC_PRUNE": "6", "LUCKSPEC_BUDGET_B": "10", "LUCKSPEC_PROTECT": "0"}),
            ("native_n2_ls_prune", {**rz_env, "LUCKSPEC_MODE": "luckyspec_prune"}),
            ("native_n2_ls_full_d30", {**rz_env, "LUCKSPEC_MODE": "luckyspec_full"}),
            ("native_n2_ls_full_d55", {**rz_env, "LUCKSPEC_MODE": "luckyspec_full_d55"}),
        ]:
            if aname in ls_res["standalone_native_n2"]:
                continue
            log(f"=== STAGE 5e-standalone: {aname} ===")
            ls_res["standalone_native_n2"][aname], _ = eval_bilingual14(ple_gguf, tok, aname, nat_n2_args, env_extra=aenv, ref_tokens=ar_toks)
            save_results()

        # 3. Full Quality + Speed on HumanEval-164 + GSM8K-100 + MATH-100 for key stacked arms!
        ls_qual_arms = [
            ("llr32k_unpruned", champ_args, {**base_kd}),
            ("llr32k_er_balanced", champ_args, {**base_kd, "STRATA_ECHOROUTE": "balanced", "STRATA_ECHOROUTE_SIGMA": str(sigma_path)}),
            ("llr32k_ls_prune", champ_args, {**base_kd, "LUCKSPEC_MODE": "luckyspec_prune"}),
            ("llr32k_ls_full_d30", champ_args, {**base_kd, "LUCKSPEC_MODE": "luckyspec_full"}),
            ("llr32k_ls_full_d55", champ_args, {**base_kd, "LUCKSPEC_MODE": "luckyspec_full_d55"}),
            (f"llr32k_moespec_B{iso_b}", champ_args, {**base_kd, "LUCKSPEC_PRUNE": "6", "LUCKSPEC_BUDGET_B": str(iso_b), "LUCKSPEC_PROTECT": "0"}),
            ("llr32k_er_bal_plus_ls_full_d30", champ_args, {**base_kd, "STRATA_ECHOROUTE": "balanced", "STRATA_ECHOROUTE_SIGMA": str(sigma_path), "LUCKSPEC_MODE": "luckyspec_full"}),
        ]
        for qname, qargs, qenv in ls_qual_arms:
            if qname in ls_res["quality_he_gsm_math"]:
                continue
            log(f"=== STAGE 5e-quality: {qname} ===")
            he_m = eval_humaneval_and_math(ple_gguf, tok, qname, qargs, env_extra=qenv, run_humaneval=True, run_math100=True)
            # Reuse GSM8K-100 for arms not already run in Stage 5d
            if qname not in ("llr32k_unpruned", "llr32k_er_balanced"):
                from datasets import load_dataset
                gsm_ds = load_dataset("openai/gsm8k", "main", split="test").select(range(100))
                def _ext(text: str) -> Optional[str]:
                    m = re.findall(r"####\s*([-+]?\d[\d,]*\.?\d*)", text)
                    if m: return m[-1].replace(",", "").rstrip(".")
                    m2 = re.findall(r"\\boxed\{([^{}]+)\}", text)
                    if m2:
                        ns = re.findall(r"[-+]?\d[\d,]*\.?\d*", m2[-1])
                        if ns: return ns[-1].replace(",", "").rstrip(".")
                    ns = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)
                    return ns[-1].replace(",", "").rstrip(".") if ns else None
                cli = StrataServeClient(ple_gguf, qargs, env_extra=qenv, max_ctx=2048)
                g_ok, g_tok, g_dms, g_wms = 0, 0, 0.0, 0.0
                for row in gsm_ds:
                    gold = _ext(row["answer"])
                    out = cli.gen(format_chat_qwen4(tok, f"Solve the following math problem step by step and end your answer with '#### <number>'.\n\n{row['question']}"), max_new=512)
                    g_tok += out["n_gen"]; g_dms += out["decode_ms"]; g_wms += out["wall_ms"]
                    pred = _ext(tok.decode(out["tokens"]))
                    try:
                        if gold is not None and pred is not None and abs(float(gold) - float(pred)) < 1e-4:
                            g_ok += 1
                    except ValueError:
                        pass
                cli.close()
                he_m["gsm8k_acc"] = f"{g_ok}/100"
                he_m["gsm8k_dec_tps"] = round(g_tok / max(g_dms / 1000.0, 1e-6), 2)
                he_m["gsm8k_wall_tps"] = round(g_tok / max(g_wms / 1000.0, 1e-6), 2)
                log(f"[GSM8K-100] {qname}: {g_ok}/100 | dec={he_m['gsm8k_dec_tps']} tok/s")
            ls_res["quality_he_gsm_math"][qname] = he_m
            save_results()

    # Stage 5f: Strict Out-of-Distribution EN/ZH Stress Test (OOD-ENZH-12)
    if (SCRIPTS / "eval_ood_enzh12.py").exists() and "ood_enzh12" not in results:
        log("=== STAGE 5f: Out-of-Distribution EN/ZH Stress Test (OOD-ENZH-12) ===")
        sh([sys.executable, str(SCRIPTS / "eval_ood_enzh12.py")])
        results = json.loads(results_path.read_text(encoding="utf-8"))

    # Stage 6: Pack deliverables & SHA256SUMS.txt
    log("=== STAGE 6: Packing Verified Deliverables ===")
    git_diff = sh(["git", "diff"], cwd=REPO, check=False)
    (OUT_DIR / "strata_q4_planb.patch").write_text(git_diff, encoding="utf-8")
    shutil.copy2(REPO / "engine/src/kernels/cuda/echoroute_strata.cuh", OUT_DIR / "echoroute_strata.cuh")
    if (TRAIN_OUT / "train_history.json").exists():
        shutil.copy2(TRAIN_OUT / "train_history.json", OUT_DIR / "train_history.json")
    shutil.copy2(dvocab_32k, OUT_DIR / "draft_vocab_32k.bin")

    bundle = OUT_DIR / "strata_q4_planb_results.tar.gz"
    files_to_pack = [
        "STRATA_QWEN4_L4_PLANB_RESULTS.json",
        "OOD_ENZH12_RESULTS.json",
        "planb_master.log",
        "train_history.json",
        "sigma_40.txt",
        "strata_q4_planb.patch",
        "echoroute_strata.cuh",
        "luckyspec_ckpts",
    ]
    present = [f for f in files_to_pack if (OUT_DIR / f).exists()]
    sh(["tar", "-czf", str(bundle), "-C", str(OUT_DIR), *present])
    sums = [f"{sha256_file(OUT_DIR / f)}  {f}" for f in present + [bundle.name] if (OUT_DIR / f).is_file()]
    (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    (OUT_DIR / "PLANB_DONE.marker").write_text("DONE\n", encoding="utf-8")
    log(f"=== ALL DONE! Bundle: {bundle} ({bundle.stat().st_size/1024:.1f} KiB) ===")


if __name__ == "__main__":
    main()
