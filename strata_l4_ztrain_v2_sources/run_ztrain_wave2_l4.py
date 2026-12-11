#!/usr/bin/env python3
"""
run_ztrain_wave2_l4.py - Clean, resumable Zero-Training Wave 2 Benchmark Suite for Paper 2
(Qwen4-35B-A3B UD-Q4_K_M on NVIDIA L4 SM89, Niko1221/Strata q4_lite).

Zero gradient steps across the entire run!
Stages:
  Stage 0: Build patched Strata (q4_lite SM89), download Qwen4-35B-A3B, build 0-train balanced
           32K d2t vocab, calibrate 30s empirical Zipf expert-profile.bin + sigma_40.txt.
  Stage 1: Full 24 GB L4 Zero-Train Ablation Ladder (Bilingual-14 + OOD-ENZH-12):
           AR -> Native 248K -> +Zipf -> +ZT 32K+Q4 -> +Dynamic-d2t -> +MoE-Survival vs min-p
           vs STRATA_SPEC_COST -> +Suffix/Lookup-Chain -> +Single-CTA EchoRoute v2 (full +
           ablations) -> Apples-to-apples Paper 1 LuckySpec CoPrune & Orthogonal Stack.
  Stage 2: Consumer-GPU Partial-VRAM Offload Showdown (--expert-cache 10 GiB on L4):
           Dummy -> Zipf -> Upstream STRATA_ROUTE_PRIOR=1.5 (#4402) -> EchoRoute v2-Res /
           v2-Res-Fast -> Paper 1 CoPrune (Bilingual-14 + WikiText-2 PPL + ARC-C-200 + GSM8K-100).
  Stage 3: Full 24 GB Quality Matrix (WikiText-2 PPL, ARC-C-200, GSM8K-100, HumanEval-164)
           + Batched Serving (B=4, B=8 with STRATA_BATCH_MTP_FUSED & Causal Batch EchoRoute-Res).
  Stage 4: Pack verified tarball + SHA256SUMS + DONE marker.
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
from pathlib import Path
from typing import Dict, List, Optional, Tuple

WORK = Path("/content/strata_ztrain")
SCRIPTS = Path("/content/ztrain_scripts")
REPO = WORK / "Strata"
BUILD = REPO / "build_q4_sm89"
BIN = BUILD / "strata"
MODELS = WORK / "models"
PACK_DIR = WORK / "pack-trunk40"
TRUNK_GGUF = WORK / "qwen4-35b-a3b-trunk40.gguf"
MTP_NATIVE_RT = WORK / "mtp_native_rt"
PROFILE_DUMMY = WORK / "expert-profile-dummy.bin"
PROFILE_ZIPF = WORK / "expert-profile-zipf.bin"
VOCAB_32K_ZT = WORK / "draft_vocab_32k_zt.bin"
OUT_DIR = WORK / "outputs"
SIGMA_TXT = OUT_DIR / "sigma_40.txt"
RESULTS_JSON = OUT_DIR / "STRATA_QWEN4_L4_ZTRAIN_WAVE2.json"
LOG_FILE = OUT_DIR / "ztrain_wave2_master.log"
DONE_MARKER = OUT_DIR / "ZTRAIN_WAVE2_DONE.marker"


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] [ZTRAIN-W2] {msg}"
    print(line, flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def run_cmd(cmd: List[str], cwd: Optional[Path] = None, env_extra: Optional[dict] = None) -> None:
    log("$ " + " ".join(str(c) for c in cmd))
    env = os.environ.copy()
    if env_extra:
        env.update({k: str(v) for k, v in env_extra.items()})
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, check=True)


def load_results() -> dict:
    if RESULTS_JSON.exists():
        try:
            return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def save_results(res: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = RESULTS_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(RESULTS_JSON)


# ==================== Prompt Suites (Exact Match to Paper 2 & OOD-ENZH-12) ====================
BILINGUAL_14: List[Tuple[str, str]] = [
    ("en", "Write a concise Python function to merge K sorted linked lists using heapq, and analyze its time and space complexity."),
    ("en", "Explain step by step why FlashAttention reduces HBM memory traffic compared to standard scaled dot-product attention."),
    ("en", "A train travels 180 km at 60 km/h and returns along the same route at 90 km/h. What is the average speed for the round trip? Show all steps."),
    ("en", "Design a clean REST API schema in JSON for a task queue supporting priority scheduling, retries, and idempotency keys."),
    ("en", "Compare lock-free ring buffers and mutex-protected queues in C++20 for high-frequency telemetry ingestion."),
    ("en", "Prove that the square root of 2 is irrational using proof by contradiction."),
    ("en", "Write a SQL query using window functions to find the top 3 highest-earning employees in each department."),
    ("en", "Summarize the key differences between TCP BBR and CUBIC congestion control algorithms under high packet loss."),
    ("en", "Implement an LRU cache in Python with O(1) get and put operations using OrderedDict."),
    ("en", "Explain how Mixture-of-Experts routing causes load imbalance and describe two standard auxiliary loss remedies."),
    ("en", "Write a bash one-liner and a short Python script to recursively compute SHA-256 checksums for all .bin files in a directory."),
    ("zh", "请用清晰简洁的中文解释大模型推理中 KV Cache 量化（INT8/FP8）的原理、显存收益与常见精度补偿方法。"),
    ("zh", "请用 Python 实现带路径压缩和按秩合并的并查集（Union-Find），并给出时间复杂度说明。"),
    ("zh", "请对比分析 Transformer 中 GQA（Grouped-Query Attention）与 MLA（Multi-Head Latent Attention）在长上下文推理中的显存占用差异。"),
]

OOD_ENZH_12: List[Tuple[str, str, str]] = [
    ("zh_classical", "zh", "请以唐宋策论文风，围绕“漕运兴废与州县财政之关系”撰写一段三百字左右的议论，并附简要白话释义。"),
    ("zh_medical", "zh", "一名62岁男性因阵发性心悸、活动后气促就诊，心电图提示心房颤动伴快速心室率，请说明抗凝风险评估（CHA2DS2-VASc）与急诊室率控制要点。"),
    ("zh_legal", "zh", "根据中国《民法典》合同编，请分析商业租赁合同中因不可抗力导致商铺停业时，承租人主张减免租金与解除合同的构成要件及举证责任。"),
    ("zh_fiction", "zh", "写一段发生在江南梅雨季老茶馆里的短篇小说对话，两位久别重逢的故人表面聊着陈年普洱和雨声，暗地里互相试探一桩十年前的旧事。"),
    ("zh_culinary", "zh", "请介绍川菜“红油水煮牛肉”与粤菜“白灼基围虾”在火候控制、刀工处理、香料配比与鲜味来源上的本质差异。"),
    ("zh_finance", "zh", "请结合企业合并报表实务，解释商誉减值测试中资产组认定、可收回金额测算以及审计师需要重点关注的舞弊风险点。"),
    ("en_fiction", "en", "Write a short Victorian-era dialogue set aboard a fogbound steamship crossing the English Channel, where an eccentric botanist conceals a rare orchid from a suspicious customs inspector."),
    ("en_medical", "en", "Outline the bedside neurological examination findings and acute management steps differentiating Guillain-Barre syndrome from transverse myelitis in an emergency department."),
    ("en_legal", "en", "Explain how material adverse effect (MAE) clauses, earn-out covenants, and sandbagging provisions allocate post-signing risk in private M&A purchase agreements."),
    ("en_arts", "en", "Compare Claude Debussy's harmonic use of whole-tone and pentatonic scales with Arnold Schoenberg's early atonality, citing concrete structural contrasts."),
    ("en_casual", "en", "Give practical, down-to-earth advice for someone moving into a tiny 30-square-meter apartment for the first time who loves cooking and hates clutter."),
    ("en_macro", "en", "Analyze how quantitative tightening interacts with sovereign term premia and bank reserve scarcity when short-term policy rates remain elevated."),
]

CALIB_PROMPTS: List[str] = [
    "Discuss the history of maritime navigation from astrolabes to marine chronometers and modern satellite positioning.",
    "Write a C++20 thread pool implementation supporting futures, graceful shutdown, and work stealing queues.",
    "请详细介绍中国古代水利工程都江堰的鱼嘴、飞沙堰与宝瓶口三大主体工程如何协同实现防洪与灌溉。",
    "Explain the biochemical pathways of glycolysis, the citric acid cycle, and oxidative phosphorylation in eukaryotic mitochondria.",
    "Solve the differential equation y'' - 4y' + 4y = e^(2x) using the method of undetermined coefficients and verify the solution.",
    "请结合实际案例，讨论城市轨道交通高峰期客流疏导、信号闭塞区间优化与换乘站空间布局设计。",
    "Provide a structured JSON specification for an event-driven warehouse inventory system with dead-letter queues and audit logs.",
    "Summarize the architectural differences between RISC-V vector extensions and ARM SVE2 for sparse matrix operations.",
]


def format_qwen_chat(tok, prompt: str) -> List[int]:
    txt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tok.encode(txt, parse_special=True)


def download_assets() -> Tuple[List[Path], Path, Path]:
    from huggingface_hub import hf_hub_download

    MODELS.mkdir(parents=True, exist_ok=True)
    log("[ASSETS] Downloading unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_M shards + MTP Q8_0...")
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
    mtp_q8 = Path(hf_hub_download(
        repo_id="unsloth/Qwen4-35B-A3B-GGUF",
        filename="MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf",
        local_dir=str(MODELS),
    ))
    log(f"[ASSETS] s1={s1.name} ({s1.stat().st_size/1e9:.2f}GB) s2={s2.name} ({s2.stat().st_size/1e9:.2f}GB) mtp={mtp_q8.name} ({mtp_q8.stat().st_size/1e9:.2f}GB)")
    return [s1], s2, mtp_q8


def warm_file_ram(p: Path) -> None:
    t0 = time.time()
    sz = p.stat().st_size
    with p.open("rb") as f:
        while f.read(32 * 1024 * 1024):
            pass
    log(f"[WARM-RAM] Pre-warmed {p.name} ({sz/1e9:.2f} GB) in {time.time()-t0:.1f}s")


def build_zero_train_32k_vocab(tok, n_vocab: int = 248320) -> Path:
    """
    100% Zero-Training, Zero-Corpus-Leakage 32K draft vocabulary ordered by BPE merge rank:
      - First 20,000 lowest-ID BPE tokens (core ASCII, English, code, math, common CJK)
      - Next 10,720 lowest-ID Han/CJK tokens not already included (balanced Chinese coverage!)
      - Remaining 2,048 lowest-ID tokens filling slots [30720..32767] (also used as Dynamic-d2t pool!)
    Total: 32,768 exact int32 token IDs, zero training, <2 seconds!
    """
    if VOCAB_32K_ZT.exists() and VOCAB_32K_ZT.stat().st_size == 32768 * 4:
        return VOCAB_32K_ZT

    def has_cjk(b: bytes) -> bool:
        try:
            s = b.decode("utf-8")
        except Exception:
            return False
        for ch in s:
            o = ord(ch)
            if (0x4E00 <= o <= 0x9FFF) or (0x3400 <= o <= 0x4DBF) or (0x3000 <= o <= 0x303F) or (0xFF00 <= o <= 0xFFEF):
                return True
        return False

    chosen: List[int] = []
    seen = set()
    # 1) Top 20,000 BPE merge ranks (skips special control tokens >= 248000)
    limit = min(n_vocab, 248000)
    for tid in range(min(20000, limit)):
        chosen.append(tid)
        seen.add(tid)
    # 2) Top 10,720 lowest-ID CJK tokens above 20,000 (balanced EN+ZH coverage)
    cjk_added = 0
    for tid in range(20000, limit):
        if cjk_added >= 10720:
            break
        try:
            tb = tok.token_bytes(tid)
        except Exception:
            continue
        if has_cjk(tb):
            chosen.append(tid)
            seen.add(tid)
            cjk_added += 1
    # 3) Fill remaining up to 32,768 by BPE merge rank (next non-CJK frequent tokens)
    for tid in range(20000, limit):
        if len(chosen) >= 32768:
            break
        if tid not in seen:
            chosen.append(tid)
            seen.add(tid)
    assert len(chosen) == 32768
    VOCAB_32K_ZT.write_bytes(struct.pack("<32768i", *chosen))
    log(f"[VOCAB-ZT] Built 0-train balanced 32K vocab {VOCAB_32K_ZT} (20,000 base + {cjk_added} CJK + {32768-20000-cjk_added} fill)")
    return VOCAB_32K_ZT


class StrataServeClient:
    def __init__(
        self,
        ple_gguf: Path,
        profile_bin: Path,
        extra_args: List[str],
        env_extra: Optional[dict] = None,
        max_ctx: int = 8192,
        expert_cache: str = "auto",
        suffix_draft: int = 0,
    ):
        cmd = [
            str(BIN),
            "--pack", str(PACK_DIR),
            "--native", str(TRUNK_GGUF),
            "--native-dense-gguf", str(TRUNK_GGUF),
            "--ple-gguf", str(ple_gguf),
            "--expert-profile", str(profile_bin),
            "--expert-cache", str(expert_cache),
            "--prefill", "2048",
            "--max-context", str(max_ctx),
            "--kv", "int8",
            "--prompt-cache", "0",
            "--conversation-cache-mib", "0",
            "--suffix-draft", str(suffix_draft),
            "--vram-reserve-mib", "512",
            "--serve",
            *extra_args,
        ]
        env = os.environ.copy()
        env["STRATA_NO_ARENA_THP"] = "1"
        if env_extra:
            env.update({k: str(v) for k, v in env_extra.items()})
        log(f"[STRATA-START] prof={profile_bin.name} cache={expert_cache} sfx={suffix_draft} {' '.join(extra_args)} | env={env_extra or {}}")
        self.stderr_path = OUT_DIR / f"strata_stderr_{int(time.time()*1000)}.log"
        self.stderr_f = self.stderr_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr_f,
            text=True, bufsize=1, env=env,
        )
        t0 = time.time()
        while True:
            assert self.proc.stdout is not None
            line = self.proc.stdout.readline()
            if not line:
                err_tail = self.stderr_path.read_text(encoding="utf-8", errors="ignore")[-2500:]
                raise RuntimeError(f"strata died before READY:\n{err_tail}")
            if line.startswith("READY"):
                log(f"[STRATA-READY] {line.strip()} ({time.time()-t0:.1f}s)")
                break

    def gen(self, prompt_ids: List[int], max_new: int = 256, kv_opts: Optional[List[str]] = None) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        opts = ["ckpt=0"] + (kv_opts or [])
        ids_s = ",".join(str(x) for x in prompt_ids)
        self.proc.stdin.write(f"GEN {max_new} {' '.join(opts)} {ids_s}\n")
        self.proc.stdin.flush()
        t0 = time.perf_counter()
        tokens: List[int] = []
        lps: List[str] = []
        done_line = ""
        while True:
            line = self.proc.stdout.readline()
            if not line:
                err_tail = self.stderr_path.read_text(encoding="utf-8", errors="ignore")[-2500:]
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
        return {
            "tokens": tokens,
            "lps": lps,
            "n_gen": int(parts[1]),
            "n_prompt": int(parts[2]),
            "prompt_ms": float(parts[3]),
            "decode_ms": float(parts[4]),
            "wall_ms": wall_ms,
            "finish": parts[5],
            "draft_acc": int(parts[6]) if len(parts) > 6 else 0,
            "draft_off": int(parts[7]) if len(parts) > 7 else 0,
        }

    def close(self) -> str:
        if self.proc.poll() is None:
            try:
                assert self.proc.stdin is not None
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=20)
            except Exception:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=5)
                except Exception:
                    self.proc.kill()
        self.stderr_f.close()
        return self.stderr_path.read_text(encoding="utf-8", errors="ignore")


def parse_diagnostics(stderr_txt: str) -> dict:
    out: dict = {}
    er = {}
    for m in re.finditer(r"T=(\d+):\s+windows=(\d+)\s+avg_U=([\d.]+)\s+kept_pairs=([\d.]+)%(?:\s+res_hit=([\d.]+)%)?", stderr_txt):
        er[f"T{m.group(1)}"] = {
            "windows": int(m.group(2)),
            "avg_U": float(m.group(3)),
            "kept_pairs_pct": float(m.group(4)),
            "res_hit_pct": float(m.group(5)) if m.group(5) else 100.0,
        }
    if er:
        out["echoroute"] = er
    m = re.search(r"\[Dynamic-d2t\]\s+reqs=(\d+)\s+prompt_inserts=(\d+)\s+online_inserts=(\d+)\s+slots=(\d+)", stderr_txt)
    if m:
        out["dyn_d2t"] = {
            "reqs": int(m.group(1)),
            "prompt_inserts": int(m.group(2)),
            "online_inserts": int(m.group(3)),
            "slots": int(m.group(4)),
        }
    m = re.search(r"\[LuckySpec-MoE\]\s+calls=(\d+)\s+raw_uniq=([\d.]+)\s+kept_uniq=([\d.]+)\s+\(([\d.]+)%\)\s+raw_ent=([\d.]+)\s+kept_ent=([\d.]+)\s+starved_pct=([\d.]+)", stderr_txt)
    if m:
        out["luckyspec"] = {
            "calls": int(m.group(1)),
            "raw_uniq": float(m.group(2)),
            "kept_uniq": float(m.group(3)),
            "kept_uniq_pct": float(m.group(4)),
            "kept_ent": float(m.group(6)),
            "starved_pct": float(m.group(7)),
        }
    # Resident expert slots summary & decode cache hit rate from Strata stderr
    m = re.search(r"expert cache\s+\d+\s+slots.*?(?:\n|$)", stderr_txt)
    if m:
        out["expert_cache_line"] = m.group(0).strip()
    hits = [float(x) for x in re.findall(r"decode expert cache hit rate:\s*([\d.]+)%", stderr_txt)]
    if hits:
        out["decode_cache_hit_pct"] = round(sum(hits) / len(hits), 2)
    return out


def eval_b14_and_ood(
    arm: str,
    ple_gguf: Path,
    profile_bin: Path,
    tok,
    vocab_set_32k: set,
    extra_args: List[str],
    env_extra: Optional[dict] = None,
    expert_cache: str = "auto",
    suffix_draft: int = 0,
    run_ood: bool = True,
) -> dict:
    cli = StrataServeClient(
        ple_gguf, profile_bin, extra_args, env_extra=env_extra,
        max_ctx=4096, expert_cache=expert_cache, suffix_draft=suffix_draft,
    )
    # Warmup 1 short call
    cli.gen(format_qwen_chat(tok, "Say hi."), max_new=16)

    def run_suite(items: List[Tuple[str, str, str]], max_new: int = 256) -> dict:
        tot_tok = 0
        tot_dec_ms = 0.0
        tot_wall_ms = 0.0
        tot_acc = 0
        tot_off = 0
        tot_oov = 0
        tot_ng4 = 0
        tot_rep4 = 0
        by_lang = {"en": [0, 0.0, 0.0, 0], "zh": [0, 0.0, 0.0, 0]}
        per = []
        for sid, lang, prompt in items:
            pids = format_qwen_chat(tok, prompt)
            r = cli.gen(pids, max_new=max_new)
            ng = r["n_gen"]
            oov = sum(1 for t in r["tokens"] if t not in vocab_set_32k)
            toks = r["tokens"]
            if len(toks) >= 4:
                ng4 = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
                rep4 = len(ng4) - len(set(ng4))
                tot_ng4 += len(ng4)
                tot_rep4 += rep4
                item_rep4 = round(100.0 * rep4 / len(ng4), 2)
            else:
                item_rep4 = 0.0
            tot_tok += ng
            tot_dec_ms += r["decode_ms"]
            tot_wall_ms += r["wall_ms"]
            tot_acc += r["draft_acc"]
            tot_off += r["draft_off"]
            tot_oov += oov
            by_lang[lang][0] += ng
            by_lang[lang][1] += r["decode_ms"]
            by_lang[lang][2] += r["wall_ms"]
            by_lang[lang][3] += oov
            n_win = max(1, ng - r["draft_acc"])
            per.append({
                "id": sid, "lang": lang, "n_gen": ng,
                "dec_tps": round(ng / max(1e-6, r["decode_ms"] / 1000.0), 2),
                "wall_tps": round(ng / max(1e-6, r["wall_ms"] / 1000.0), 2),
                "acc_rate": round(r["draft_acc"] / max(1, r["draft_off"]), 4) if r["draft_off"] else 0.0,
                "tpw": round(ng / n_win, 3),
                "oov_32k_pct": round(100.0 * oov / max(1, ng), 2),
                "rep4_pct": item_rep4,
            })
        n_win_tot = max(1, tot_tok - tot_acc)
        return {
            "total_tokens": tot_tok,
            "dec_tps": round(tot_tok / max(1e-6, tot_dec_ms / 1000.0), 2),
            "wall_tps": round(tot_tok / max(1e-6, tot_wall_ms / 1000.0), 2),
            "en_dec_tps": round(by_lang["en"][0] / max(1e-6, by_lang["en"][1] / 1000.0), 2),
            "zh_dec_tps": round(by_lang["zh"][0] / max(1e-6, by_lang["zh"][1] / 1000.0), 2),
            "acc_rate": round(tot_acc / max(1, tot_off), 4) if tot_off else 0.0,
            "tpw": round(tot_tok / n_win_tot, 3),
            "oov_32k_pct": round(100.0 * tot_oov / max(1, tot_tok), 2),
            "rep4_pct": round(100.0 * tot_rep4 / max(1, tot_ng4), 2),
            "per_item": per,
        }

    b14_items = [(f"b14_{i}", lang, p) for i, (lang, p) in enumerate(BILINGUAL_14)]
    b14 = run_suite(b14_items, max_new=256)
    ood = run_suite(OOD_ENZH_12, max_new=256) if run_ood else None
    stderr_txt = cli.close()
    diag = parse_diagnostics(stderr_txt)
    out = {"arm": arm, "b14": b14, "diag": diag}
    if ood is not None:
        out["ood"] = ood
    ood_s = f" | OOD={ood['dec_tps']:6.2f}/{ood['wall_tps']:6.2f} (EN={ood['en_dec_tps']:5.1f} ZH={ood['zh_dec_tps']:5.1f} tpw={ood['tpw']:.2f})" if ood else ""
    log(f"[{arm:32s}] B14={b14['dec_tps']:6.2f}/{b14['wall_tps']:6.2f} (EN={b14['en_dec_tps']:5.1f} ZH={b14['zh_dec_tps']:5.1f} acc={b14['acc_rate']*100:4.1f}% tpw={b14['tpw']:.2f}){ood_s}")
    return out


def eval_quality_arm(
    arm: str,
    ple_gguf: Path,
    profile_bin: Path,
    tok,
    extra_args: List[str],
    env_extra: Optional[dict] = None,
    expert_cache: str = "auto",
    suffix_draft: int = 0,
    run_he: bool = True,
    run_gsm: bool = True,
) -> dict:
    from datasets import load_dataset
    out: dict = {"arm": arm}

    # 1a. True Verify-Path WikiText-2 PPL (16,352 tokens, --spec 5 --short-read 600 + STRATA_LOGPOS=<tsv>)
    # Every chunk routes causally through verify.cpp (T=5 windows), exercising EchoRoute v2 / route_prior_15 / CoPrune!
    lp_tsv = OUT_DIR / f"logpos_{arm}.tsv"
    if lp_tsv.exists():
        lp_tsv.unlink()
    env_lp = dict(env_extra or {})
    env_lp["STRATA_LOGPOS"] = str(lp_tsv)
    cli_wt = StrataServeClient(
        ple_gguf, profile_bin, ["--spec", "5", "--short-read", "600"], env_extra=env_lp,
        max_ctx=2048, expert_cache=expert_cache, suffix_draft=0,
    )
    ds_wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wt_text = "\n\n".join(x["text"] for x in ds_wt if x["text"].strip())
    wt_ids = tok.encode(wt_text)
    chunk_len = 513
    n_chunks = 32  # 32 * 511 = 16,352 tokens
    for c in range(n_chunks):
        chunk = wt_ids[c * 512 : c * 512 + chunk_len]
        if len(chunk) < 32:
            break
        cli_wt.gen(chunk, max_new=1)
    cli_wt.close()
    nll_sum = 0.0
    nll_tok = 0
    if lp_tsv.exists():
        for line in lp_tsv.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                try:
                    val = float(parts[2])
                    if math.isfinite(val):
                        nll_sum -= val
                        nll_tok += 1
                except ValueError:
                    pass
        lp_tsv.unlink()
    wt_ppl = math.exp(nll_sum / max(1, nll_tok)) if nll_tok else float("nan")
    out["wikitext2_ppl"] = round(wt_ppl, 4)
    out["wikitext2_tokens"] = nll_tok

    # 1b. True Verify-Path ARC-Challenge 200q (--spec 5 --short-read 600 + logprobs=0 allowed=<choices>)
    ds_arc = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    cli_arc = StrataServeClient(
        ple_gguf, profile_bin, ["--spec", "5", "--short-read", "600"], env_extra=env_extra,
        max_ctx=2048, expert_cache=expert_cache, suffix_draft=0,
    )
    arc_ok = 0
    arc_n = 200
    labels = ["A", "B", "C", "D", "E", "1", "2", "3", "4"]
    label_ids = {L: tok.encode(L)[-1] for L in labels}
    for i in range(arc_n):
        row = ds_arc[i]
        ch_labels = row["choices"]["label"]
        ch_texts = row["choices"]["text"]
        q = row["question"] + "\n" + "\n".join(f"{l}. {t}" for l, t in zip(ch_labels, ch_texts)) + "\nAnswer with the single letter only."
        pids = format_qwen_chat(tok, q)
        allowed_ids = [label_ids[l] for l in ch_labels if l in label_ids]
        allowed_csv = ",".join(str(x) for x in allowed_ids)
        r = cli_arc.gen(pids, max_new=1, kv_opts=["logprobs=0", f"allowed={allowed_csv}"])
        scores = {}
        if r["lps"]:
            lp_parts = r["lps"][0].split()
            if len(lp_parts) >= 2 and lp_parts[1] != "nan" and r["tokens"]:
                try:
                    scores[int(r["tokens"][0])] = float(lp_parts[1])
                except ValueError:
                    pass
            for tok_lp in lp_parts[2:]:
                if ":" in tok_lp:
                    tid_s, v_s = tok_lp.split(":", 1)
                    scores[int(tid_s)] = float(v_s)
        best_l = None
        best_s = -1e9
        for l in ch_labels:
            lid = label_ids.get(l, -1)
            sc = scores.get(lid, -1e8)
            if sc > best_s:
                best_s = sc
                best_l = l
        if best_l == row["answerKey"]:
            arc_ok += 1
    cli_arc.close()
    out["arc_challenge_acc"] = f"{arc_ok}/{arc_n}"
    out["arc_challenge_pct"] = round(100.0 * arc_ok / arc_n, 2)
    log(f"[QUAL {arm}] WT-2 PPL={wt_ppl:.4f} ({nll_tok} tok) | ARC-C={arc_ok}/{arc_n} ({out['arc_challenge_pct']}%)")

    # 2 & 3. GSM8K-100 + Full HumanEval-164 (share one warm server instance when both enabled!)
    if run_gsm or run_he:
        cli_gh = StrataServeClient(
            ple_gguf, profile_bin, extra_args, env_extra=env_extra,
            max_ctx=2048, expert_cache=expert_cache, suffix_draft=suffix_draft,
        )
        cli_gh.gen(format_qwen_chat(tok, "2+2="), max_new=8)
        if run_gsm:
            ds_gsm = load_dataset("openai/gsm8k", "main", split="test")
            gsm_ok = 0
            tot_tok = 0
            tot_dec = 0.0
            tot_wall = 0.0
            for i in range(100):
                row = ds_gsm[i]
                gold = row["answer"].split("####")[-1].strip().replace(",", "")
                q = row["question"] + "\nSolve step by step and put your final numerical answer after '#### '."
                r = cli_gh.gen(format_qwen_chat(tok, q), max_new=384)
                txt = tok.decode(r["tokens"])
                tot_tok += r["n_gen"]
                tot_dec += r["decode_ms"]
                tot_wall += r["wall_ms"]
                m_hash = re.findall(r"####\s*([-+]?\$?[\d,]+\.?\d*)", txt)
                if m_hash:
                    pred = m_hash[-1].replace("$", "").replace(",", "").strip()
                else:
                    nums = re.findall(r"[-+]?[\d,]+\.?\d*", txt)
                    pred = nums[-1].replace(",", "").strip() if nums else ""
                try:
                    if abs(float(pred) - float(gold)) < 1e-4:
                        gsm_ok += 1
                except Exception:
                    if pred == gold:
                        gsm_ok += 1
            out["gsm8k_acc"] = f"{gsm_ok}/100"
            out["gsm8k_dec_tps"] = round(tot_tok / max(1e-6, tot_dec / 1000.0), 2)
            out["gsm8k_wall_tps"] = round(tot_tok / max(1e-6, tot_wall / 1000.0), 2)
            log(f"[QUAL {arm}] GSM8K-100={gsm_ok}/100 | dec={out['gsm8k_dec_tps']} | wall={out['gsm8k_wall_tps']}")

        if run_he:
            ds_he = load_dataset("openai/openai_humaneval", split="test")
            he_ok = 0
            tot_tok = 0
            tot_dec = 0.0
            tot_wall = 0.0
            for i, row in enumerate(ds_he):
                prompt = (
                    "Complete the following Python function. Output ONLY valid Python code inside a ```python block.\n\n"
                    + row["prompt"]
                )
                r = cli_gh.gen(format_qwen_chat(tok, prompt), max_new=512)
                txt = tok.decode(r["tokens"])
                tot_tok += r["n_gen"]
                tot_dec += r["decode_ms"]
                tot_wall += r["wall_ms"]
                m_blk = re.search(r"```(?:python)?\s*(.*?)```", txt, re.S)
                code = m_blk.group(1) if m_blk else txt
                preamble = row["prompt"].split(f"def {row['entry_point']}")[0]
                if f"def {row['entry_point']}" not in code:
                    full_code = row["prompt"] + "\n" + code
                else:
                    full_code = preamble + "\n" + code
                test_prog = full_code + "\n\n" + row["test"] + f"\ncheck({row['entry_point']})\n"
                try:
                    p_run = subprocess.run([sys.executable, "-c", test_prog], timeout=4, capture_output=True)
                    if p_run.returncode == 0:
                        he_ok += 1
                except Exception:
                    pass
                if (i + 1) % 40 == 0 or (i + 1) == len(ds_he):
                    log(f"  [HE-164 {arm}] {i+1}/{len(ds_he)} pass={he_ok}/{i+1} dec={tot_tok/max(1e-6,tot_dec/1000.0):.1f}")
            out["humaneval_pass"] = f"{he_ok}/{len(ds_he)}"
            out["humaneval_pct"] = round(100.0 * he_ok / len(ds_he), 2)
            out["humaneval_dec_tps"] = round(tot_tok / max(1e-6, tot_dec / 1000.0), 2)
            out["humaneval_wall_tps"] = round(tot_tok / max(1e-6, tot_wall / 1000.0), 2)
            log(f"[QUAL {arm}] HE-164={he_ok}/{len(ds_he)} ({out['humaneval_pct']}%) | dec={out['humaneval_dec_tps']} | wall={out['humaneval_wall_tps']}")

        st_gh = cli_gh.close()
        out["gen_diag"] = parse_diagnostics(st_gh)

    return out


def eval_batched_arm(
    arm: str,
    batch_b: int,
    ple_gguf: Path,
    profile_bin: Path,
    tok,
    extra_args: List[str],
    env_extra: Optional[dict] = None,
    max_new: int = 128,
) -> dict:
    cli = StrataServeClient(
        ple_gguf, profile_bin, ["--batch", str(batch_b), *extra_args],
        env_extra=env_extra, max_ctx=4096, expert_cache="auto", suffix_draft=0,
    )
    assert cli.proc.stdin is not None and cli.proc.stdout is not None
    cli.gen(format_qwen_chat(tok, "Hello!"), max_new=8)

    prompts = [format_qwen_chat(tok, BILINGUAL_14[i % len(BILINGUAL_14)][1]) for i in range(batch_b)]
    t0 = time.perf_counter()
    active_slots = set()
    for b, pids in enumerate(prompts):
        ids_s = ",".join(str(x) for x in pids)
        cli.proc.stdin.write(f"BGEN {b} {max_new} ckpt=0 {ids_s}\n")
        cli.proc.stdin.flush()
        while True:
            line = cli.proc.stdout.readline()
            if not line:
                err_tail = cli.stderr_path.read_text(encoding="utf-8", errors="ignore")[-2000:]
                raise RuntimeError(f"strata died during BGEN admit:\n{err_tail}")
            s = line.strip()
            if s.startswith(f"BADM {b} "):
                if int(s.split()[2]) == 1:
                    active_slots.add(b)
                break
            elif s.startswith("ERR "):
                raise RuntimeError(f"batched BGEN ERR: {s}")

    t_dec0 = time.perf_counter()
    slot_tokens = {b: 0 for b in range(batch_b)}
    while active_slots:
        line = cli.proc.stdout.readline()
        if not line:
            err_tail = cli.stderr_path.read_text(encoding="utf-8", errors="ignore")[-2000:]
            raise RuntimeError(f"strata died during batched decode B={batch_b}:\n{err_tail}")
        s = line.strip()
        if s.startswith("BT "):
            b = int(s.split()[1])
            slot_tokens[b] += 1
        elif s.startswith("BDONE "):
            parts = s.split()
            b = int(parts[1])
            slot_tokens[b] = int(parts[2])
            active_slots.discard(b)
        elif s.startswith("ERR "):
            raise RuntimeError(f"batched decode ERR: {s}")
    t_end = time.perf_counter()
    st = cli.close()
    tot_tok = sum(slot_tokens.values())
    res = {
        "arm": arm,
        "batch": batch_b,
        "total_tokens": tot_tok,
        "agg_dec_tps": round(tot_tok / max(1e-6, t_end - t_dec0), 2),
        "agg_wall_tps": round(tot_tok / max(1e-6, t_end - t0), 2),
        "diag": parse_diagnostics(st),
    }
    log(f"[BATCH {arm}] B={batch_b} | agg_dec={res['agg_dec_tps']} | agg_wall={res['agg_wall_tps']} ({tot_tok} tok)")
    return res


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = load_results()

    # ==================== STAGE 0: Build & 30s Zero-Train Calibration ====================
    log("=== STAGE 0: Build Patched Strata (q4_lite SM89) + 30s Zero-Train Calibration ===")
    run_cmd([sys.executable, "-m", "pip", "install", "-q", "ninja", "huggingface_hub", "datasets", "gguf"])
    if not REPO.exists():
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/Niko1221/Strata.git", str(REPO)])
    run_cmd([sys.executable, str(SCRIPTS / "patch_strata_ztrain.py"), str(REPO), str(SCRIPTS / "echoroute_v2_strata.cuh")])

    # Auto-detect GPU & CUDA compute capability (supports L4 SM89, A100 SM80, Blackwell SM120, etc.)
    gpu_raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip().splitlines()[0]
    g_parts = [x.strip() for x in gpu_raw.split(",")]
    cuda_arch = g_parts[2].replace(".", "") if len(g_parts) >= 3 else "89"
    res["gpu_info"] = {"name": g_parts[0], "memory": g_parts[1] if len(g_parts) > 1 else "", "compute_cap": g_parts[2] if len(g_parts) > 2 else "8.9", "cuda_arch": cuda_arch}
    save_results(res)
    log(f"[GPU] Detected {res['gpu_info']}")

    if not BIN.exists():
        run_cmd([
            "cmake", "-S", str(REPO / "engine"), "-B", str(BUILD), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release",
            "-DSTRATA_ENABLE_CUDA=ON",
            "-DSTRATA_NATIVE_EXPERTS=ON",
            "-DSTRATA_BUILD_TESTS=OFF",
            "-DSTRATA_BUILD_INKLING2=OFF",
            "-DSTRATA_GEOMETRY=q4_lite",
            f"-DCMAKE_CUDA_ARCHITECTURES={cuda_arch}",
        ])
        run_cmd(["cmake", "--build", str(BUILD), "--target", "strata", "-j", str(os.cpu_count() or 8)])

    trunk_shards, ple_gguf, mtp_q8 = download_assets()
    if not TRUNK_GGUF.exists():
        run_cmd([sys.executable, str(REPO / "terminal/tools/qwen4_split_gguf.py"), "--gguf", *[str(x) for x in trunk_shards], "--out", str(TRUNK_GGUF)])
    if not (PACK_DIR / "index.txt").exists():
        run_cmd([sys.executable, str(REPO / "terminal/tools/iq_pack.py"), "--gguf", str(TRUNK_GGUF), "--out", str(PACK_DIR), "--compat-bf16"])
    if not MTP_NATIVE_RT.exists() or not (MTP_NATIVE_RT / "dense.bin").exists():
        run_cmd([sys.executable, str(REPO / "terminal/tools/mtp_qwen4_rt.py"), "--gguf", str(mtp_q8), "--out", str(MTP_NATIVE_RT)])
    if not PROFILE_DUMMY.exists():
        run_cmd([sys.executable, str(REPO / "terminal/tools/make_profile.py"), "--no-base", "--n-layer", "40", "--n-expert", "256", "--out", str(PROFILE_DUMMY)])
    warm_file_ram(ple_gguf)

    sys.path.insert(0, str(REPO / "terminal/tools"))
    import strata_tokenizer as ST  # type: ignore
    tok = ST.Tokenizer.from_gguf(str(TRUNK_GGUF))

    vocab_path = build_zero_train_32k_vocab(tok)
    vocab_ids = struct.unpack("<32768i", vocab_path.read_bytes())
    vocab_set_32k = set(vocab_ids)

    # 30s Zero-Train Empirical Zipf Calibration + sigma_40 Calibration (disjoint CALIB_PROMPTS!)
    freq_txt = OUT_DIR / "calib_expert_freq.txt"
    if not PROFILE_ZIPF.exists() or not SIGMA_TXT.exists():
        log("[CALIB] Running 30s zero-train Zipf routing frequency + sigma_40 calibration...")
        cli_c = StrataServeClient(
            ple_gguf, PROFILE_DUMMY,
            ["--spec", "2"],
            env_extra={
                "STRATA_ECHOROUTE": "calib",
                "STRATA_ECHOROUTE_SIGMA": str(SIGMA_TXT),
                "STRATA_ECHOROUTE_FREQ_OUT": str(freq_txt),
            },
            max_ctx=2048, expert_cache="auto", suffix_draft=0,
        )
        for p_txt in CALIB_PROMPTS:
            cli_c.gen(format_qwen_chat(tok, p_txt), max_new=192)
        cli_c.close()
        if freq_txt.exists() and freq_txt.stat().st_size > 0:
            counts: List[Tuple[int, int, int]] = []
            for line in freq_txt.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 3:
                    counts.append((int(parts[2]), int(parts[0]), int(parts[1])))
            # Rank all 40x256=10,240 (layer, expert) pairs globally by empirical Zipf frequency desc
            counts.sort(key=lambda x: (-x[0], x[1], x[2]))
            nl, ne = 40, 256
            ranked = [(l, e) for _, l, e in counts]
            seen = set(ranked)
            for e in range(ne):
                for l in range(nl):
                    if (l, e) not in seen:
                        ranked.append((l, e))
            table = [[-1] * ne for _ in range(nl)]
            for slot, (l, e) in enumerate(ranked):
                table[l][e] = slot
            with PROFILE_ZIPF.open("wb") as f:
                f.write(b"STRP" + struct.pack("<5I", 1, nl, ne, len(ranked), len(ranked)))
                for l, e in ranked:
                    f.write(struct.pack("<HH", l, e))
                for l in range(nl):
                    f.write(struct.pack(f"<{ne}i", *table[l]))
            tot_hits = sum(c for c, _, _ in counts)
            top60 = sum(c for c, _, _ in counts[: int(len(counts) * 0.60)])
            top80 = sum(c for c, _, _ in counts[: int(len(counts) * 0.80)])
            log(f"[CALIB] Built empirical Zipf profile {PROFILE_ZIPF} ({tot_hits:,} hits | top-60%={100*top60/max(1,tot_hits):.1f}% cov, top-80%={100*top80/max(1,tot_hits):.1f}% cov)")
        else:
            raise RuntimeError("Failed to generate calib_expert_freq.txt!")

    # ==================== STAGE 1: Full 24 GB L4 Zero-Train Ablation Ladder ====================
    log("=== STAGE 1: Full 24 GB L4 Zero-Train Ablation Ladder (Bilingual-14 + OOD-ENZH-12) ===")
    s1 = res.setdefault("stage1_ztrain_ladder", {})
    mtp_base = ["--mtp", str(MTP_NATIVE_RT)]
    mtp_zt32 = ["--mtp", str(MTP_NATIVE_RT), "--mtp-q4", "all", "--mtp-draft-vocab", str(vocab_path)]

    stage1_arms = [
        ("Z0_ar_dummy", PROFILE_DUMMY, ["--spec", "2"], {}, 0),
        ("Z1_nat248k_N2_dummy", PROFILE_DUMMY, [*mtp_base, "--spec", "3", "--spec-min-p", "0"], {}, 0),
        ("Z2a_ar_zipf", PROFILE_ZIPF, ["--spec", "2"], {}, 0),
        ("Z2b_nat248k_N2_zipf", PROFILE_ZIPF, [*mtp_base, "--spec", "3", "--spec-min-p", "0"], {}, 0),
        ("Z3a_zt32k_q4_N2", PROFILE_ZIPF, [*mtp_zt32, "--spec", "3", "--spec-min-p", "0"], {}, 0),
        ("Z3b_zt32k_q4_N4", PROFILE_ZIPF, [*mtp_zt32, "--spec", "5", "--spec-min-p", "0"], {}, 0),
        ("Z4_plus_dyn_d2t_N2", PROFILE_ZIPF, [*mtp_zt32, "--spec", "3", "--spec-min-p", "0"], {"STRATA_DYN_D2T": "2048"}, 0),
        ("Z4b_plus_dyn_d2t_N4", PROFILE_ZIPF, [*mtp_zt32, "--spec", "5", "--spec-min-p", "0"], {"STRATA_DYN_D2T": "2048"}, 0),
        ("Z5a_minp035_N6", PROFILE_ZIPF, [*mtp_zt32, "--spec", "7", "--spec-min-p", "0.35"], {"STRATA_DYN_D2T": "2048"}, 0),
        ("Z5b_moe_survival_025_N6", PROFILE_ZIPF, [*mtp_zt32, "--spec", "7", "--spec-min-p", "0"], {"STRATA_DYN_D2T": "2048", "STRATA_MOE_SURVIVAL": "0.25"}, 0),
        ("Z5c_moe_survival_035_N6", PROFILE_ZIPF, [*mtp_zt32, "--spec", "7", "--spec-min-p", "0"], {"STRATA_DYN_D2T": "2048", "STRATA_MOE_SURVIVAL": "0.35"}, 0),
        ("Z5d_strata_spec_cost_N6", PROFILE_ZIPF, [*mtp_zt32, "--spec", "7", "--spec-min-p", "0"], {"STRATA_DYN_D2T": "2048", "STRATA_SPEC_COST": "1"}, 0),
        ("Z6_lossless_plus_suffix_chain", PROFILE_ZIPF, [*mtp_zt32, "--spec", "7", "--spec-min-p", "0", "--lookup-chain", "4"], {"STRATA_DYN_D2T": "2048", "STRATA_MOE_SURVIVAL": "0.25"}, 3),
        ("Z7a_er_v2_gamma0_fused_N4", PROFILE_ZIPF, [*mtp_zt32, "--spec", "5", "--spec-min-p", "0"], {"STRATA_DYN_D2T": "2048", "STRATA_ECHOROUTE": "gamma0", "STRATA_ECHOROUTE_SIGMA": str(SIGMA_TXT), "STRATA_ECHOROUTE_STATS": "1"}, 0),
        ("Z7b_er_v2_bal_N4", PROFILE_ZIPF, [*mtp_zt32, "--spec", "5", "--spec-min-p", "0"], {"STRATA_DYN_D2T": "2048", "STRATA_ECHOROUTE": "v2_bal", "STRATA_ECHOROUTE_SIGMA": str(SIGMA_TXT), "STRATA_ECHOROUTE_STATS": "1"}, 0),
        ("Z7c_er_v2_no_pfseed_N4", PROFILE_ZIPF, [*mtp_zt32, "--spec", "5", "--spec-min-p", "0"], {"STRATA_DYN_D2T": "2048", "STRATA_ECHOROUTE": "v2_bal", "STRATA_ECHOROUTE_PREFILL_SEED": "0", "STRATA_ECHOROUTE_SIGMA": str(SIGMA_TXT), "STRATA_ECHOROUTE_STATS": "1"}, 0),
        ("Z7d_er_v2_no_ada_N4", PROFILE_ZIPF, [*mtp_zt32, "--spec", "5", "--spec-min-p", "0"], {"STRATA_DYN_D2T": "2048", "STRATA_ECHOROUTE": "v2_bal", "STRATA_ECHOROUTE_MARGIN": "0", "STRATA_ECHOROUTE_SIGMA": str(SIGMA_TXT), "STRATA_ECHOROUTE_STATS": "1"}, 0),
        ("Z7e_golden_ztrain_plus_erv2", PROFILE_ZIPF, [*mtp_zt32, "--spec", "7", "--spec-min-p", "0", "--lookup-chain", "4"], {"STRATA_DYN_D2T": "2048", "STRATA_MOE_SURVIVAL": "0.25", "STRATA_ECHOROUTE": "v2_bal", "STRATA_ECHOROUTE_SIGMA": str(SIGMA_TXT), "STRATA_ECHOROUTE_STATS": "1"}, 3),
        ("Z7f_paper1_coprune_ref", PROFILE_ZIPF, [*mtp_zt32, "--spec", "7", "--spec-min-p", "0", "--lookup-chain", "4"], {"STRATA_DYN_D2T": "2048", "STRATA_MOE_SURVIVAL": "0.25", "LUCKSPEC_MODE": "luckyspec_prune", "LUCKSPEC_PROFILE": "1"}, 3),
        ("Z7g_er_v2_plus_paper1_coprune", PROFILE_ZIPF, [*mtp_zt32, "--spec", "7", "--spec-min-p", "0", "--lookup-chain", "4"], {"STRATA_DYN_D2T": "2048", "STRATA_MOE_SURVIVAL": "0.25", "STRATA_ECHOROUTE": "v2_bal", "STRATA_ECHOROUTE_SIGMA": str(SIGMA_TXT), "LUCKSPEC_MODE": "luckyspec_prune", "LUCKSPEC_PROFILE": "1"}, 3),
        ("Z8_z5c_plus_erv2_bal", PROFILE_ZIPF, [*mtp_zt32, "--spec", "7", "--spec-min-p", "0"], {"STRATA_DYN_D2T": "2048", "STRATA_MOE_SURVIVAL": "0.35", "STRATA_ECHOROUTE": "v2_bal", "STRATA_ECHOROUTE_SIGMA": str(SIGMA_TXT), "STRATA_ECHOROUTE_STATS": "1"}, 0),
    ]
    for arm, prof, args, env, sfx in stage1_arms:
        if arm in s1:
            log(f"[SKIP] Stage 1 {arm} already done")
            continue
        s1[arm] = eval_b14_and_ood(arm, ple_gguf, prof, tok, vocab_set_32k, args, env, expert_cache="auto", suffix_draft=sfx, run_ood=True)
        save_results(res)

    # ==================== STAGE 2: Consumer-GPU Partial-VRAM Offload Showdown (5120 slots = 50% / ~9.4 GiB cache) ====================
    log("=== STAGE 2: Partial-VRAM Offload Showdown (--expert-cache 5120 slots [50% / ~9.4 GiB], vs STRATA_ROUTE_PRIOR=1.5 #4402) ===")
    s2 = res.setdefault("stage2_partial_offload_10gb", {})
    off_args = [*mtp_zt32, "--spec", "5", "--spec-min-p", "0"]
    # Disable Strata's default rank-7 tail skip on partial offload so baselines are 100% uncontaminated!
    off_base_env = {"STRATA_ROUTE_TAIL_SKIP": "0"}
    off_arms = [
        ("OFF0_dummy_base", PROFILE_DUMMY, {**off_base_env}, False),
        ("OFF1_zipf_lossless", PROFILE_ZIPF, {**off_base_env, "STRATA_DYN_D2T": "2048"}, True),
        ("OFF2_strata_route_prior_15", PROFILE_ZIPF, {**off_base_env, "STRATA_DYN_D2T": "2048", "STRATA_ECHOROUTE": "route_prior_15", "STRATA_ECHOROUTE_SIGMA": str(SIGMA_TXT), "STRATA_ECHOROUTE_STATS": "1"}, True),
        ("OFF3_echoroute_v2_res", PROFILE_ZIPF, {**off_base_env, "STRATA_DYN_D2T": "2048", "STRATA_ECHOROUTE": "v2_res", "STRATA_ECHOROUTE_SIGMA": str(SIGMA_TXT), "STRATA_ECHOROUTE_STATS": "1"}, True),
        ("OFF4_echoroute_v2_res_fast", PROFILE_ZIPF, {**off_base_env, "STRATA_DYN_D2T": "2048", "STRATA_ECHOROUTE": "v2_res_fast", "STRATA_ECHOROUTE_SIGMA": str(SIGMA_TXT), "STRATA_ECHOROUTE_STATS": "1"}, True),
        ("OFF5_paper1_coprune", PROFILE_ZIPF, {**off_base_env, "STRATA_DYN_D2T": "2048", "LUCKSPEC_MODE": "luckyspec_prune", "LUCKSPEC_PROFILE": "1"}, False),
    ]
    for arm, prof, env, do_qual in off_arms:
        if arm in s2:
            log(f"[SKIP] Stage 2 {arm} already done")
            continue
        spd = eval_b14_and_ood(arm, ple_gguf, prof, tok, vocab_set_32k, off_args, env, expert_cache="5120", suffix_draft=0, run_ood=False)
        entry = {"speed": spd}
        if do_qual:
            entry["quality"] = eval_quality_arm(arm, ple_gguf, prof, tok, off_args, env, expert_cache="5120", suffix_draft=0, run_he=False, run_gsm=True)
        s2[arm] = entry
        save_results(res)

    # ==================== STAGE 3: Full 24 GB Quality Matrix + Batched B=4/8 ====================
    log("=== STAGE 3: Full 24 GB Quality Matrix (WT2, ARC-C, GSM8K, HE-164) & Batched B=4/8 ===")
    s3q = res.setdefault("stage3_quality_24gb", {})
    gold_args = [*mtp_zt32, "--spec", "7", "--spec-min-p", "0"]
    q_arms = [
        ("Q0_ztrain_lossless", {"STRATA_DYN_D2T": "2048", "STRATA_MOE_SURVIVAL": "0.35"}),
        ("Q1_echoroute_v2_bal", {"STRATA_DYN_D2T": "2048", "STRATA_MOE_SURVIVAL": "0.35", "STRATA_ECHOROUTE": "v2_bal", "STRATA_ECHOROUTE_SIGMA": str(SIGMA_TXT), "STRATA_ECHOROUTE_STATS": "1"}),
        ("Q2_paper1_coprune", {"STRATA_DYN_D2T": "2048", "STRATA_MOE_SURVIVAL": "0.35", "LUCKSPEC_MODE": "luckyspec_prune"}),
    ]
    for arm, env in q_arms:
        if arm in s3q:
            log(f"[SKIP] Stage 3 quality {arm} already done")
            continue
        s3q[arm] = eval_quality_arm(arm, ple_gguf, PROFILE_ZIPF, tok, gold_args, env, expert_cache="auto", suffix_draft=0, run_he=True, run_gsm=True)
        save_results(res)

    s3b = res.setdefault("stage3_batched_serving", {})
    b_arms = [
        ("B4_ar", 4, ["--spec", "2"], {}),
        ("B4_zt_mtp", 4, [*mtp_zt32, "--spec", "5", "--batch-mtp"], {}),
        ("B4_zt_mtp_fused", 4, [*mtp_zt32, "--spec", "5", "--batch-mtp"], {"STRATA_BATCH_MTP_FUSED": "1"}),
        ("B4_zt_mtp_er_v2", 4, [*mtp_zt32, "--spec", "5", "--batch-mtp"], {"STRATA_BATCH_MTP_FUSED": "1", "STRATA_ECHOROUTE": "v2_res", "STRATA_ECHOROUTE_BATCH": "1", "STRATA_ECHOROUTE_SIGMA": str(SIGMA_TXT), "STRATA_ECHOROUTE_STATS": "1"}),
        ("B8_ar", 8, ["--spec", "2"], {}),
        ("B8_zt_mtp_fused", 8, [*mtp_zt32, "--spec", "5", "--batch-mtp"], {"STRATA_BATCH_MTP_FUSED": "1"}),
        ("B8_zt_mtp_er_v2", 8, [*mtp_zt32, "--spec", "5", "--batch-mtp"], {"STRATA_BATCH_MTP_FUSED": "1", "STRATA_ECHOROUTE": "v2_res", "STRATA_ECHOROUTE_BATCH": "1", "STRATA_ECHOROUTE_SIGMA": str(SIGMA_TXT), "STRATA_ECHOROUTE_STATS": "1"}),
    ]
    for arm, bb, args, env in b_arms:
        if arm in s3b:
            log(f"[SKIP] Stage 3 batch {arm} already done")
            continue
        try:
            s3b[arm] = eval_batched_arm(arm, bb, ple_gguf, PROFILE_ZIPF, tok, args, env)
        except Exception as e:
            log(f"[WARN] Batch arm {arm} failed: {e}")
            s3b[arm] = {"arm": arm, "error": str(e)}
        save_results(res)

    # ==================== STAGE 4: Pack Verified Deliverables ====================
    log("=== STAGE 4: Packing Verified Zero-Train Wave 2 Deliverables ===")
    patch_out = OUT_DIR / "strata_ztrain_wave2.patch"
    diff_txt = subprocess.check_output(["git", "diff"], cwd=str(REPO), text=True)
    patch_out.write_text(diff_txt, encoding="utf-8")
    shutil.copy2(SCRIPTS / "echoroute_v2_strata.cuh", OUT_DIR / "echoroute_v2_strata.cuh")
    shutil.copy2(VOCAB_32K_ZT, OUT_DIR / "draft_vocab_32k_zt.bin")

    tar_path = OUT_DIR / "strata_ztrain_wave2_results.tar.gz"
    pack_files = [
        "STRATA_QWEN4_L4_ZTRAIN_WAVE2.json",
        "ztrain_wave2_master.log",
        "sigma_40.txt",
        "calib_expert_freq.txt",
        "strata_ztrain_wave2.patch",
        "echoroute_v2_strata.cuh",
        "draft_vocab_32k_zt.bin",
    ]
    run_cmd(["tar", "-czf", str(tar_path), "-C", str(OUT_DIR), *pack_files])

    sha_lines = []
    for fn in [*pack_files, tar_path.name]:
        fp = OUT_DIR / fn
        h = hashlib.sha256(fp.read_bytes()).hexdigest()
        sha_lines.append(f"{h}  {fn}")
    (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    DONE_MARKER.write_text("OK\n", encoding="utf-8")
    log(f"=== ALL DONE! Bundle: {tar_path} ({tar_path.stat().st_size/1024:.1f} KiB) ===")


if __name__ == "__main__":
    main()
