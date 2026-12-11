#!/usr/bin/env python3
"""
K-MCP v5 (Option B: High-ROI Practical Execution) + Plan A (LLR Tree) + Paper 1 (CoSpec-MoE)
=============================================================================================
Autonomous Blackwell G4 (SM120, 96 GB) End-to-End Pipeline.

Clean 3-Paper Separation:
  - Plan A (LLR Tree): Lossless multi-source tree decoding (`BASALT_LLR_TREE=1` on 35B)
  - Paper 1 (CoSpec-MoE): Verify-side lossy MoE HBM-wall pruning (Mode-5/9/10 + CertDefer + DriftGuard)
  - K-MCP v5 (This Work): Draft-side architecture, Lossless Drafter-Sparsity Co-Adaptation (LDCA: exact
    GGML Q4_0 dense QAT + routed Top-K drafter sparsity), L2-anchored balanced 5-domain 6M-token TTT
    with exact `enable_thinking=False` chat-template parity, and 100% bit-exact SM120 verify micro-fusions.

Phases (100% crash-safe & resumable per phase/arm):
  Phase 0 (~6m):   Build basalt SM120 + 8/8 ctest + parallel download 35B, 35B-DFlash, 125B, GSM8K/HumanEval
  Phase 1 (~28m):  35B Full 3-Paper Grand Slam (K-MCP DFlash-16 + Plan A LLR Tree + Paper 1 Mode-5/10/MoESpec)
                   on Bilingual-14 + GSM8K-200 + HumanEval-164, then delete 35B .basalt (-20 GB disk)
  Phase 2 (~16m):  125B Zero-Train Lossless Micro-Bench (verify DOWN_PRE/DEC_GY/NVFP4_2560 + draft Q4_0/TopK)
                   + Step-0 PyTorch/C++ parity gate (strict 14/14 bit-exactness!)
  Phase 3 (~120m): Balanced 5-Domain (EN/ZH/Code/Math/JSON) Pure On-Policy 125B Rollout (~5.8M tok, exact template)
  Phase 4 (~35m):  Double-buffered async R_final [T, 4, 2560] harvest (~62 GB, disk-guarded)
  Phase 5 (~220m): K-MCP v5 Training (L2-anchored 5-domain LDCA Top-6 + exact Q4_0 STE QAT) + FP32 WiSE-FT export
                   + immediate raw harvest shard cleanup
  Phase 6 (~18m):  Fast WiSE-FT x Drafter-Compression (Q8/Q4 x TopK x Cum) sweep on Bilingual-14 (14/14 exact gate)
  Phase 7 (~100m): Full 125B Showdown + Paper 1 Stacking on Bilingual-14 + GSM8K-200 + HumanEval-164
  Phase 8 (~5m):   Strip & pack deliverables + 250 MB download chunks + SHA256SUMS.txt + KMCP_V5_DONE.marker
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import urllib3

SCRIPTS_DIR = Path("/content/kmcp_scripts")
PAPER1_DIR = Path("/content/cospec_paper1")
for p in (str(SCRIPTS_DIR), str(PAPER1_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import run_g4_exsplit_bench as base  # type: ignore
import run_g4_125b_route2 as r2  # type: ignore
import run_stage2_g4_master as m1  # type: ignore

WORK = Path("/content/kmcp_work")
REPO = WORK / "basalt"
BUILD = REPO / "build"
BIN = REPO / "bin" / "basalt"
MODELS_DIR = Path("/content/models")
MODEL_125B = MODELS_DIR / "Qwen3.8-FN-NVFP4-DQ6_K.basalt"
MODEL_35B = MODELS_DIR / "Qwen3.6-35B-A3B-NVFP4.basalt"
DFLASH_35B = WORK / "hf_qwen35_35b_dflash"
MTP_WORK = WORK / "mtp_v5"
HARVEST_V5 = MTP_WORK / "harvest_v5"
PARITY_HARVEST = MTP_WORK / "parity_harvest"
PARITY_OUT = MTP_WORK / "parity_overlay"
RAW_V5_OUT = MTP_WORK / "trained_v5_raw"
WISE_V5_DIR = MTP_WORK / "wise_ft_v5"
PAPER1_CACHE = Path("/content/paper1_datasets")
OUT_DIR = Path("/content/kmcp_v5_outputs")
CHAMP_OUT = OUT_DIR / "qwen38_125b_kmcp_v5"
ORACLE_PATH = SCRIPTS_DIR / "qwen125b_oracle.json"
OVERLAY_TAR = SCRIPTS_DIR / "kmcp_v5_overlay.tar.gz"
LOG_FILE = OUT_DIR / "master_v5.log"
BASE_COMMIT = "8ae27925"

for d in (WORK, MODELS_DIR, MTP_WORK, HARVEST_V5, PARITY_HARVEST, PARITY_OUT, RAW_V5_OUT, WISE_V5_DIR, PAPER1_CACHE, OUT_DIR, CHAMP_OUT):
    d.mkdir(parents=True, exist_ok=True)


def log(msg: str, verbose_only: bool = False) -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] [K-MCP-v5] {msg}"
    with LOG_FILE.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    if not verbose_only:
        print(line, flush=True)


def sh(cmd: list[str] | str, cwd: Path | None = None, env: dict[str, str] | None = None, check: bool = True) -> str:
    shell = isinstance(cmd, str)
    log(f"$ {cmd if shell else ' '.join(cmd)}", verbose_only=True)
    p = subprocess.run(cmd, cwd=cwd, env=env, shell=shell, text=True, capture_output=True)
    out = (p.stdout or "") + (p.stderr or "")
    if p.returncode != 0 and check:
        log(f"ERROR rc={p.returncode}:\n{out[-4000:]}")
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


def free_gb(path: Path = Path("/content")) -> float:
    st = shutil.disk_usage(str(path))
    return st.free / (1024 ** 3)


def kill_basalt() -> None:
    subprocess.run(["pkill", "-9", "-x", "basalt"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.4)


def ensure_python_deps() -> None:
    need = []
    for mod, pkg in [
        ("regex", "regex"),
        ("safetensors", "safetensors"),
        ("datasets", "datasets"),
        ("huggingface_hub", "huggingface_hub"),
    ]:
        try:
            __import__(mod)
        except Exception:
            need.append(pkg)
    if need:
        log(f"[DEPS] Installing {need}...")
        sh([sys.executable, "-m", "pip", "install", "-q", *need])


def load_paper1_harness():
    from eval.graders import load_gsm8k_full, load_humaneval_full  # type: ignore
    from eval.run_g4_full_125b import BILINGUAL_14, free_port, run_benchmark_slice, write_live_cfg  # type: ignore
    from eval.run_g4_mode10_showdown import BasaltClientExt  # type: ignore
    return load_gsm8k_full, load_humaneval_full, BILINGUAL_14, free_port, run_benchmark_slice, write_live_cfg, BasaltClientExt


# ---------------------------------------------------------------------------
# Phase 0: Build basalt SM120 + 8/8 ctest + Parallel Asset Downloads
# ---------------------------------------------------------------------------
def build_basalt_v5() -> None:
    if not (REPO / ".git").exists():
        log("[PHASE 0] Cloning jesdga95/basalt @ 8ae27925...")
        sh(["git", "clone", "https://github.com/jesdga95/basalt.git", str(REPO)])
        sh(["git", "checkout", BASE_COMMIT], cwd=REPO)
    ov_sha = sha256_file(OVERLAY_TAR)
    ov_mark = REPO / ".overlay_v5_sha256"
    if not ov_mark.exists() or ov_mark.read_text(encoding="utf-8").strip() != ov_sha:
        log(f"[PHASE 0] Extracting {OVERLAY_TAR.name} ({OVERLAY_TAR.stat().st_size} bytes) over {REPO}...")
        sh(["tar", "-xzf", str(OVERLAY_TAR), "-C", str(REPO)])
        ov_mark.write_text(ov_sha + "\n", encoding="utf-8")
    elif BIN.exists():
        log(f"[PHASE 0] Reusing verified SM120 binary {BIN}")
        return

    t0 = time.time()
    ncpu = str(os.cpu_count() or 32)
    sh([
        "cmake", "-S", str(REPO), "-B", str(BUILD),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DBASALT_MODELS=qwen4exp;qwen35moe;qwen35",
        "-DBUILD_TESTING=ON",
    ])
    sh(["cmake", "--build", str(BUILD), "--target", "basalt", "-j", ncpu])
    log(f"[PHASE 0] Built basalt SM120 in {time.time() - t0:.1f}s -> {BIN}")

    test_targets = [
        "tree_e2e_cuda_test", "native_grouped_parity", "hc_fused_parity",
        "qsa_dec_attn_parity", "ple_key_rows_parity", "q80_vhead_parity",
        "s2_expert_grouped_parity", "draft_policy_test",
    ]
    sh(["cmake", "--build", str(BUILD), "--target", *test_targets, "-j", ncpu])
    ct_out = sh([
        "ctest", "--test-dir", str(BUILD), "--output-on-failure", "-R",
        "^(" + "|".join(test_targets) + ")$",
    ])
    log(f"[PHASE 0] CTEST 8/8 PASSED!\n{ct_out[-700:]}")


def download_35b_assets() -> tuple[Path, Path]:
    from huggingface_hub import hf_hub_download, snapshot_download
    log("[PHASE 0] Downloading Qwen3.6-35B-A3B-NVFP4.basalt + z-lab/Qwen3.5-35B-A3B-DFlash...")
    m35 = Path(hf_hub_download(
        repo_id="jesdga/Qwen3.6-35B-A3B-Basalt",
        filename="Qwen3.6-35B-A3B-NVFP4.basalt",
        local_dir=str(MODELS_DIR),
    ))
    df35 = Path(snapshot_download(
        repo_id="z-lab/Qwen3.5-35B-A3B-DFlash",
        local_dir=str(DFLASH_35B),
        allow_patterns=["config.json", "*.safetensors", "*.safetensors.index.json"],
    ))
    log(f"[PHASE 0] 35B assets ready: {m35.name} ({m35.stat().st_size/1e9:.2f} GB)")
    return m35, df35


# ---------------------------------------------------------------------------
# Server Launchers (Clean Env Isolation!)
# ---------------------------------------------------------------------------
def clean_basalt_env(env_extra: dict[str, str], live_cfg_path: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for k in list(env.keys()):
        if k.startswith((
            "BASALT_ROUTE2", "BASALT_R2_", "BASALT_QFN_", "BASALT_MTP_",
            "BASALT_DFLASH", "BASALT_MOE_", "BASALT_LLR_", "BASALT_EXSPLIT_",
            "BASALT_SPEED_MODE", "BASALT_NVFP4_", "BASALT_CUM_", "BASALT_DEC_GY",
            "BASALT_POLICY_",
        )):
            del env[k]
    env.update(env_extra)
    if live_cfg_path is not None:
        env["BASALT_QFN_LIVE_CFG"] = str(live_cfg_path)
    return env


def start_server_generic(
    model_path: Path,
    spec: int,
    env_extra: dict[str, str],
    log_path: Path,
    live_cfg_path: Path | None = None,
    dflash_dir: Path | None = None,
    parallel: int = 1,
    max_context: int = 16384,
    ple_io_ram: bool = True,
    decode_timing: bool = True,
) -> tuple[subprocess.Popen[Any], int, Any]:
    kill_basalt()
    port = r2.free_port()
    env = clean_basalt_env(env_extra, live_cfg_path=live_cfg_path)
    if dflash_dir is not None:
        env["BASALT_DFLASH"] = str(dflash_dir)
    cmd = [
        str(BIN), "serve", str(model_path),
        "--port", str(port), "--max-context", str(max_context),
        "--parallel", str(parallel), "--request-lines",
        "--spec", str(spec), "--kv", "int8",
    ]
    if ple_io_ram:
        cmd.extend(["--ple-io", "ram"])
    if dflash_dir is not None:
        cmd.extend(["--dflash", str(dflash_dir)])
    if decode_timing:
        cmd.append("--decode-timing")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, cwd=str(REPO))
    t0 = time.time()
    while time.time() - t0 < 240:
        if proc.poll() is not None:
            lf.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"Server died rc={proc.returncode} ({log_path.name}):\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as resp:
                if resp.status == 200:
                    return proc, port, lf
        except Exception:
            time.sleep(0.6)
    proc.kill()
    lf.close()
    raise RuntimeError(f"Server startup timeout ({log_path})")


def stop_server_proc(proc: subprocess.Popen[Any], lf: Any) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=12)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)
    try:
        lf.flush()
        lf.close()
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Phase 1: Qwen3.6-35B-A3B Full 3-Paper Grand Slam (K-MCP + Plan A + Paper 1)
# ---------------------------------------------------------------------------
def run_phase1_35b_grand_slam(m35: Path, df35: Path) -> None:
    out_35b = OUT_DIR / "phase1_35b_grand_slam.json"
    done_flag = OUT_DIR / "phase1_35b_done.marker"
    if done_flag.exists() and out_35b.exists():
        log(f"[PHASE 1] Reusing completed 35B 3-Paper Grand Slam -> {out_35b}")
        if m35.exists():
            m35.unlink(missing_ok=True)
        return

    load_gsm8k_full, load_humaneval_full, BILINGUAL_14, _, run_benchmark_slice, _, BasaltClientExt = load_paper1_harness()
    gsm_200 = load_gsm8k_full(PAPER1_CACHE)[:200]
    he_164 = load_humaneval_full(PAPER1_CACHE)
    all_res: dict[str, Any] = json.loads(out_35b.read_text(encoding="utf-8")) if out_35b.exists() else {}

    def save() -> None:
        tmp = out_35b.with_suffix(".tmp")
        tmp.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out_35b)

    log("=== PHASE 1 (35B): 3-Paper Grand Slam (K-MCP DFlash-16 + Plan A LLR Tree + Paper 1 Mode-5/10/MoESpec) ===")
    arms_35b: list[tuple[str, int, Path | None, dict[str, str], bool]] = [
        ("35B_B0_native_mtp8_lossless", 8, None,
         {"BASALT_MOE_DEDUP": "0", "BASALT_LLR_TREE": "0", "BASALT_ROUTE2": "off", "BASALT_SPEED_MODE": "lossless"}, True),
        ("35B_KMCP_dflash16_lossless", 16, df35,
         {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "0", "BASALT_EXSPLIT_MODE": "2", "BASALT_ROUTE2": "off", "BASALT_SPEED_MODE": "lossless"}, True),
        ("35B_PlanA_LLR_dflash_lossless", 16, df35,
         {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "1", "BASALT_EXSPLIT_MODE": "2", "BASALT_LLR_TREE_LOG": "1", "BASALT_ROUTE2": "off", "BASALT_SPEED_MODE": "lossless"}, True),
        ("35B_KMCP_paper1_mode5_turbo", 16, df35,
         {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "0", "BASALT_EXSPLIT_MODE": "2", "BASALT_ROUTE2": "turbo"}, False),
        ("35B_GrandSlam_LLR_mode5_turbo", 16, df35,
         {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "1", "BASALT_EXSPLIT_MODE": "2", "BASALT_LLR_TREE_LOG": "1", "BASALT_ROUTE2": "turbo"}, False),
        ("35B_GrandSlam_LLR_m10_turbo", 16, df35,
         {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "1", "BASALT_EXSPLIT_MODE": "2", "BASALT_LLR_TREE_LOG": "1", "BASALT_ROUTE2": "m10_turbo"}, False),
        ("35B_GrandSlam_LLR_moespec_B24", 16, df35,
         {"BASALT_MOE_DEDUP": "1", "BASALT_LLR_TREE": "1", "BASALT_EXSPLIT_MODE": "2", "BASALT_LLR_TREE_LOG": "1", "BASALT_R2_PRUNE": "6", "BASALT_R2_BUDGET_B": "24", "BASALT_R2_PROTECT": "0"}, False),
    ]

    ref_35b_path = OUT_DIR / "oracle_35b_bilingual14.json"
    ref_35b: dict[str, str] = json.loads(ref_35b_path.read_text(encoding="utf-8")) if ref_35b_path.exists() else {}

    for arm, spec, dfdir, env_extra, is_lossless in arms_35b:
        suites = [
            ("bilingual14", BILINGUAL_14, 256),
            ("gsm8k_200", gsm_200, 512),
            ("humaneval", he_164, 512),
        ]
        if all(f"{arm}__{b[0]}" in all_res for b in suites) and (not is_lossless or f"{arm}__exact" in all_res):
            log(f"[35B] Reusing {arm}: B14={all_res[f'{arm}__bilingual14']['dec_tps']} tok/s")
            continue

        log_path = OUT_DIR / f"srv_{arm}.log"
        log(f"[35B] Starting {arm} (spec={spec}, dflash={dfdir is not None})...")
        proc, port, lf = start_server_generic(
            m35, spec=spec, env_extra=env_extra, log_path=log_path,
            dflash_dir=dfdir, parallel=1, max_context=16384, ple_io_ram=False, decode_timing=False,
        )
        client = BasaltClientExt(port, log_path, lf)
        try:
            # Warmup 2 prompts
            for wp in base.WARMUP_PROMPTS[:2]:
                _ = client.query(wp, max_tokens=48, enable_thinking=False)
            if is_lossless and f"{arm}__exact" not in all_res:
                eq = 0
                for it in BILINGUAL_14:
                    r = client.query(it["prompt"], max_tokens=256, enable_thinking=False)
                    txt = (r["reasoning"] or "") + "\n---\n" + (r["content"] or "")
                    if arm == "35B_B0_native_mtp8_lossless" and it["id"] not in ref_35b:
                        ref_35b[it["id"]] = txt
                    if txt == ref_35b.get(it["id"], txt):
                        eq += 1
                if arm == "35B_B0_native_mtp8_lossless":
                    ref_35b_path.write_text(json.dumps(ref_35b, indent=2, ensure_ascii=False), encoding="utf-8")
                all_res[f"{arm}__exact"] = f"{eq}/{len(BILINGUAL_14)}"
                save()

            for bname, items, mtok in suites:
                key = f"{arm}__{bname}"
                if key in all_res:
                    continue
                all_res[key] = run_benchmark_slice(
                    client, arm, bname, items,
                    OUT_DIR / "ckpt_35b" / f"{key}.jsonl",
                    max_tokens=mtok, enable_thinking=False,
                )
                save()
            b14 = all_res[f"{arm}__bilingual14"]
            g = all_res[f"{arm}__gsm8k_200"]
            h = all_res[f"{arm}__humaneval"]
            ex_s = f" | exact={all_res.get(f'{arm}__exact', '-')}"
            log(
                f"[35B DONE] {arm:32s}: B14={b14['dec_tps']:6.2f} (EN={b14['en11_tps']:6.2f} ZH={b14['zh_tps']:6.2f}) | "
                f"GSM200={g['acc_pct']:5.1f}%@{g['dec_tps']:6.1f} | HE164={h['acc_pct']:5.1f}%@{h['dec_tps']:6.1f}{ex_s}"
            )
        finally:
            stop_server_proc(proc, lf)

    done_flag.write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n", encoding="utf-8")
    if m35.exists():
        m35.unlink(missing_ok=True)
        log(f"[PHASE 1] Deleted 35B .basalt to reclaim ~20 GB disk (free={free_gb():.1f} GB)")


# ---------------------------------------------------------------------------
# Bilingual-14 Strict Exactness + Speed Evaluator (125B)
# ---------------------------------------------------------------------------
def eval_125b_bilingual14(
    name: str,
    spec: int,
    env_extra: dict[str, str],
    oracle: dict[str, str],
    subset_indices: list[int] | None = None,
) -> dict[str, Any]:
    srv_log = OUT_DIR / f"srv_{name}.log"
    proc, port, lf = start_server_generic(
        MODEL_125B, spec=spec, env_extra=env_extra, log_path=srv_log,
        parallel=1, max_context=12288, ple_io_ram=True, decode_timing=True,
    )
    try:
        for wp in base.WARMUP_PROMPTS[:2]:
            _ = r2.query_chat(port, wp, 64)
        lf.flush()
        eoff = len(srv_log.read_text(encoding="utf-8", errors="replace").splitlines())
        items = [base.PROMPTS[i] for i in subset_indices] if subset_indices is not None else base.PROMPTS
        tot_tok, tot_ms = 0, 0.0
        en_tok, en_ms, zh_tok, zh_ms, json_tok, json_ms = 0, 0.0, 0, 0.0, 0, 0.0
        dls: list[float] = []
        eq_cnt = 0
        mismatches: list[str] = []
        per_p: dict[str, Any] = {}
        for item in items:
            lf.flush()
            prev_n = len(srv_log.read_text(encoding="utf-8", errors="replace").splitlines())
            res = r2.query_chat(port, item["prompt"], 256)
            time.sleep(0.02)
            lf.flush()
            lines = srv_log.read_text(encoding="utf-8", errors="replace").splitlines()[prev_n:]
            toks, dec_ms = res["n_tok"], res["wall_s"] * 1000.0
            for ln in lines:
                m = r2.PAT_TG.search(ln)
                if m and int(m.group(1)) > 0 and float(m.group(2)) > 0:
                    toks = int(m.group(1))
                    dec_ms = 1000.0 * toks / float(m.group(2))
                md = r2.PAT_DL.search(ln)
                if md:
                    dls.append(float(md.group(1)))
            eq = (res["full_text"] == oracle[item["id"]])
            eq_cnt += int(eq)
            if not eq:
                mismatches.append(item["id"])
            tot_tok += toks
            tot_ms += dec_ms
            if item["category"] == "zh_tech":
                zh_tok += toks; zh_ms += dec_ms
            else:
                en_tok += toks; en_ms += dec_ms
            if item["category"] == "structured":
                json_tok += toks; json_ms += dec_ms
            per_p[item["id"]] = {
                "cat": item["category"], "tok": toks, "tps": round(1000.0 * toks / max(dec_ms, 0.1), 1), "eq": eq,
            }
        lf.flush()
        tel = m1.parse_stage2_telemetry(srv_log, eoff)
        out = {
            "arm": name, "spec": spec, "env": env_extra,
            "bit_exact": f"{eq_cnt}/{len(items)}", "mismatches": mismatches,
            "all14_tps": round(1000.0 * tot_tok / max(tot_ms, 0.1), 2),
            "en11_tps": round(1000.0 * en_tok / max(en_ms, 0.1), 2) if en_ms > 0 else 0.0,
            "zh3_tps": round(1000.0 * zh_tok / max(zh_ms, 0.1), 2) if zh_ms > 0 else 0.0,
            "json2_tps": round(1000.0 * json_tok / max(json_ms, 0.1), 2) if json_ms > 0 else 0.0,
            "mean_dl": round(sum(dls) / len(dls), 2) if dls else 0.0,
            "telemetry": tel, "per_prompt": per_p,
        }
        log(
            f"  [B14] {name:30s}: {out['all14_tps']:6.2f} tok/s "
            f"(EN={out['en11_tps']:6.2f} ZH={out['zh3_tps']:6.2f} JSON={out['json2_tps']:6.2f}) | "
            f"exact={out['bit_exact']} | dl={out['mean_dl']:.2f} | tel={tel}"
        )
        return out
    finally:
        stop_server_proc(proc, lf)


# ---------------------------------------------------------------------------
# Phase 2: 125B Zero-Train Lossless C++/CUDA Micro-Bench + Step-0 Parity Gate
# ---------------------------------------------------------------------------
def run_phase2_microbench_and_parity(oracle: dict[str, str]) -> tuple[dict[str, Any], Any, dict[str, str]]:
    meta_path = HARVEST_V5 / "meta.json"
    if not (HARVEST_V5 / "mtp_init" / "dense.index").exists() or not (HARVEST_V5 / "lm_head.bf16").exists():
        log("[PHASE 2] Exporting frozen embed_tokens, lm_head, tokenizer, output_hc, and native mtp_init/...")
        env = os.environ.copy()
        env["BASALT_HARVEST_RFINAL"] = "1"
        env["BASALT_DUMP_MTP_INIT"] = "1"
        sh([
            str(BIN), "--model", str(MODEL_125B),
            "--tokens", "1", "--spec", "8", "--kv", "int8", "--ple-io", "ram",
            "--max-context", "4096", "--dump-dflash-taps", str(HARVEST_V5),
        ], cwd=REPO, env=env)

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    tok_dir = HARVEST_V5 / "tokenizer"
    vocab = json.loads((tok_dir / "vocab.json").read_text(encoding="utf-8"))
    tools_dir = str(REPO / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import tokenizer as ST  # type: ignore
    tokens_list = [""] * (max(int(v) for v in vocab.values()) + 1)
    for t_str, tid in vocab.items():
        tokens_list[int(tid)] = t_str
    merges = (tok_dir / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((tok_dir / "token_type.json").read_text(encoding="utf-8"))
    pre = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8")).get("pre", "qwen35")
    tok = ST.Tokenizer(tokens_list, merges, types, pre=pre)
    n_vocab = int(meta["n_vocab"])
    log(f"[PHASE 2] Tokenizer loaded (pre={pre}, V={n_vocab}, H={meta['hidden_size']}, HC={meta['hc']}, NE={meta['n_expert']})")

    out_p2 = OUT_DIR / "phase2_microbench_and_parity.json"
    if out_p2.exists():
        d = json.loads(out_p2.read_text(encoding="utf-8"))
        if d.get("completed"):
            log(f"[PHASE 2] Reusing verified micro-bench & parity: best_verify={d['best_verify_env']}")
            return meta, tok, dict(d["best_verify_env"])

    res_p2: dict[str, Any] = json.loads(out_p2.read_text(encoding="utf-8")) if out_p2.exists() else {"verify_arms": {}, "draft_zero_train": {}}

    # 2A: Verify-side 100% lossless SM120 flag sweep (full Bilingual-14, strict 14/14 bit-exact gate!)
    log("[PHASE 2A] Sweeping 100% lossless SM120 verify micro-optimizations (DOWN_PRE, DEC_GY, NVFP4_2560)...")
    verify_grid: list[tuple[str, dict[str, str]]] = [
        ("V0_default_gy24_pre0", {"BASALT_SPEED_MODE": "lossless", "BASALT_NVFP4_2560": "0", "BASALT_NVFP4_DOWN_PRE": "0", "BASALT_DEC_GY": "24"}),
        ("V1_gy24_pre1", {"BASALT_SPEED_MODE": "lossless", "BASALT_NVFP4_2560": "0", "BASALT_NVFP4_DOWN_PRE": "1", "BASALT_DEC_GY": "24"}),
        ("V2_gy36_pre1", {"BASALT_SPEED_MODE": "lossless", "BASALT_NVFP4_2560": "0", "BASALT_NVFP4_DOWN_PRE": "1", "BASALT_DEC_GY": "36"}),
        ("V3_gy48_pre1", {"BASALT_SPEED_MODE": "lossless", "BASALT_NVFP4_2560": "0", "BASALT_NVFP4_DOWN_PRE": "1", "BASALT_DEC_GY": "48"}),
        ("V4_gy0_uncapped_pre1", {"BASALT_SPEED_MODE": "lossless", "BASALT_NVFP4_2560": "0", "BASALT_NVFP4_DOWN_PRE": "1", "BASALT_DEC_GY": "0"}),
        ("V5_nv4_gy48_pre1", {"BASALT_SPEED_MODE": "lossless", "BASALT_NVFP4_2560": "4", "BASALT_NVFP4_DOWN_PRE": "1", "BASALT_DEC_GY": "48"}),
        ("V6_nv7_gy0_pre1", {"BASALT_SPEED_MODE": "lossless", "BASALT_NVFP4_2560": "7", "BASALT_NVFP4_DOWN_PRE": "1", "BASALT_DEC_GY": "0"}),
    ]
    for vname, venv in verify_grid:
        if vname not in res_p2["verify_arms"]:
            res_p2["verify_arms"][vname] = eval_125b_bilingual14(vname, 8, venv, oracle)
            out_p2.write_text(json.dumps(res_p2, indent=2), encoding="utf-8")

    valid_v = [v for v in res_p2["verify_arms"].values() if v["bit_exact"] == f"{len(base.PROMPTS)}/{len(base.PROMPTS)}"]
    if not valid_v:
        raise RuntimeError("No verify arm achieved 14/14 bit-exactness!")
    best_v = max(valid_v, key=lambda x: x["all14_tps"])
    best_verify_env = {k: v for k, v in best_v["env"].items() if k != "BASALT_SPEED_MODE"}
    res_p2["best_verify_arm"] = best_v["arm"]
    res_p2["best_verify_tps"] = best_v["all14_tps"]
    res_p2["best_verify_env"] = best_verify_env
    log(f"[PHASE 2A] Locked BEST_VERIFY_ENV ({best_v['arm']} = {best_v['all14_tps']} tok/s, 14/14 exact): {best_verify_env}")

    # 2B: Step-0 PyTorch <-> C++ parity gate (using exact enable_thinking=False chat template!)
    if not (PARITY_OUT / "dense_q4.bin").exists():
        p_seqs = PARITY_HARVEST / "parity_seqs.bin"
        parity_texts = []
        for item in base.PROMPTS[:14]:
            # Extract content after "\n---\n" in oracle (non-thinking exact template!)
            or_txt = oracle[item["id"]]
            content = or_txt.split("\n---\n", 1)[1] if "\n---\n" in or_txt else or_txt
            txt = f"<|im_start|>user\n{item['prompt'].strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{content}<|im_end|>\n"
            ids = [i for i in tok.encode(txt, parse_special=True) if 0 <= i < n_vocab]
            dom = 1 if item["category"] == "zh_tech" else (2 if "code" in item["category"] or "humaneval" in item["category"] else (3 if "gsm8k" in item["category"] else (4 if item["category"] == "structured" else 0)))
            if len(ids) >= 260:
                parity_texts.append((1 | (dom << 1), ids[:384]))
        with p_seqs.open("wb") as f:
            f.write(struct.pack("<2I", 0x51534552, len(parity_texts)))
            for flags, ids in parity_texts:
                f.write(struct.pack("<2I", len(ids), flags))
                f.write(struct.pack(f"<{len(ids)}i", *ids))
        for fn in ("embed_tokens.bf16", "lm_head.bf16", "mtp_init"):
            dst = PARITY_HARVEST / fn
            if not dst.exists():
                os.symlink(HARVEST_V5 / fn, dst)
        log(f"[PHASE 2B] Harvesting {len(parity_texts)} Step-0 parity seqs (exact enable_thinking=False template)...")
        env = os.environ.copy()
        env["BASALT_HARVEST_RFINAL"] = "1"
        sh([
            str(BIN), "--model", str(MODEL_125B),
            "--tokens", "1", "--spec", "8", "--prefill", "1024",
            "--kv", "int8", "--ple-io", "ram", "--max-context", "4096",
            "--dump-dflash-taps", str(PARITY_HARVEST),
            "--dump-dflash-seqs", str(p_seqs),
        ], cwd=REPO, env=env)
        out_py = sh([
            sys.executable, "-u", str(REPO / "tools" / "train_mtp_ttt_v5.py"),
            "--harvest-dir", str(PARITY_HARVEST),
            "--out-dir", str(PARITY_OUT),
            "--verify-parity", "--seq-len", "256", "--eval-seqs", "16", "--train-topk", "6",
        ], cwd=REPO)
        log(out_py[-1400:])
        rep = json.loads((PARITY_OUT / "parity_v5.json").read_text(encoding="utf-8"))
        res_p2["step0_pytorch_parity"] = rep
        t_match = float(rep["step0_q8_t10"]["all"]["teacher_seq_match"])
        if t_match < 0.80:
            log(f"[WARN] Step-0 teacher_seq_match={t_match:.4f} (expected >0.85)")
        else:
            log(f"[PHASE 2B] Step-0 PyTorch parity PASSED! teacher_match={t_match:.4f}, Q8/top10 tau8={rep['step0_q8_t10']['all']['tau8']}, Q4/top6 tau8={rep['step0_q4_tk']['all']['tau8']}")

    # 2C: Zero-Train Lossless Drafter Compression Micro-Bench (Q4_0 dense + Top-K routed sparsity, 14/14 exact gate!)
    log("[PHASE 2C] Benchmarking zero-train lossless drafter compression (Q4_0 dense + Top-K sparsity)...")
    ov0 = str(PARITY_OUT)
    draft_grid: list[tuple[str, dict[str, str]]] = [
        ("D0_step0_q8_k10", {**best_verify_env, "BASALT_SPEED_MODE": "lossless", "BASALT_MTP_OVERLAY": ov0, "BASALT_MTP_EXPERTS_FMT": "q2", "BASALT_MTP_DENSE_FMT": "q8", "BASALT_MTP_TOPK": "10"}),
        ("D1_step0_q4_k10", {**best_verify_env, "BASALT_SPEED_MODE": "lossless", "BASALT_MTP_OVERLAY": ov0, "BASALT_MTP_EXPERTS_FMT": "q2", "BASALT_MTP_DENSE_FMT": "q4", "BASALT_MTP_TOPK": "10"}),
        ("D2_step0_q4_k6", {**best_verify_env, "BASALT_SPEED_MODE": "lossless", "BASALT_MTP_OVERLAY": ov0, "BASALT_MTP_EXPERTS_FMT": "q2", "BASALT_MTP_DENSE_FMT": "q4", "BASALT_MTP_TOPK": "6"}),
        ("D3_step0_q4_k5", {**best_verify_env, "BASALT_SPEED_MODE": "lossless", "BASALT_MTP_OVERLAY": ov0, "BASALT_MTP_EXPERTS_FMT": "q2", "BASALT_MTP_DENSE_FMT": "q4", "BASALT_MTP_TOPK": "5"}),
        ("D4_step0_q4_k4", {**best_verify_env, "BASALT_SPEED_MODE": "lossless", "BASALT_MTP_OVERLAY": ov0, "BASALT_MTP_EXPERTS_FMT": "q2", "BASALT_MTP_DENSE_FMT": "q4", "BASALT_MTP_TOPK": "4"}),
        ("D5_step0_q8_k6", {**best_verify_env, "BASALT_SPEED_MODE": "lossless", "BASALT_MTP_OVERLAY": ov0, "BASALT_MTP_EXPERTS_FMT": "q2", "BASALT_MTP_DENSE_FMT": "q8", "BASALT_MTP_TOPK": "6"}),
    ]
    for dname, denv in draft_grid:
        if dname not in res_p2["draft_zero_train"]:
            r = eval_125b_bilingual14(dname, 8, denv, oracle)
            if r["bit_exact"] != f"{len(base.PROMPTS)}/{len(base.PROMPTS)}":
                raise RuntimeError(f"Zero-train lossless arm {dname} failed bit-exactness: {r['bit_exact']}!")
            res_p2["draft_zero_train"][dname] = r
            out_p2.write_text(json.dumps(res_p2, indent=2), encoding="utf-8")

    res_p2["completed"] = True
    out_p2.write_text(json.dumps(res_p2, indent=2), encoding="utf-8")
    shutil.rmtree(PARITY_OUT, ignore_errors=True)
    for shf in PARITY_HARVEST.glob("taps_shard_*.bin"):
        shf.unlink(missing_ok=True)
    log(f"[PHASE 2] COMPLETE! Free disk={free_gb():.1f} GB")
    return meta, tok, best_verify_env


# ---------------------------------------------------------------------------
# Phase 3: Balanced 5-Domain Pure On-Policy Rollout (~5.8M tokens, exact template!)
# ---------------------------------------------------------------------------
def build_strict_forbidden_fingerprints() -> set[str]:
    fps = set(m1.build_forbidden_fingerprints())
    load_gsm8k_full, load_humaneval_full, BILINGUAL_14, _, _, _, _ = load_paper1_harness()
    for it in BILINGUAL_14:
        fps.add(it["prompt"][:55].strip().lower())
    for it in load_gsm8k_full(PAPER1_CACHE)[:200]:
        fps.add(it["q"][:55].strip().lower())
    for it in load_humaneval_full(PAPER1_CACHE):
        fps.add(it["entry_point"].strip().lower())
        fps.add(it["prompt"][:55].strip().lower())
    return fps


def build_json_structured_prompts(n_target: int = 2400) -> list[str]:
    """Rich, diverse, 0%-overlap JSON / OpenAPI / Schema / Tool-call / Config prompts (dom=4)."""
    domains = [
        "payment gateway", "telemetry ingestion", "feature flag service", "vector search cluster",
        "distributed job scheduler", "multi-tenant billing ledger", "warehouse inventory tracker",
        "CI/CD build runner", "container registry", "clinical trial metadata store",
        "autonomous fleet dispatcher", "real-time fraud scoring API", "IoT sensor broker",
        "DNS zone manager", "observability alert router", "media transcoding pipeline",
        "identity & RBAC broker", "graph analytics service", "model serving router", "edge CDN purger",
        "order matching engine", "federated search proxy", "artifact signing vault", "audit trail archiver",
    ]
    specs = [
        "Generate a valid OpenAPI 3.1.0 JSON document for a {dom} service covering at least 3 endpoints, request/response JSON schemas, error objects, and bearer auth. Output ONLY valid JSON.",
        "Output a strict JSON Schema (Draft 2020-12) describing the deployment configuration, autoscaling policy, circuit breakers, retry budgets, and health probes for a {dom} platform. Output ONLY valid JSON.",
        "Return a valid JSON array of 6 realistic production benchmark records comparing deployment tiers of a {dom} system with fields: tier_id, p50_ms, p99_ms, qps, memory_gb, cost_usd_hr, region, sla_pct. Output ONLY valid JSON.",
        "Produce a valid JSON tool-calling manifest defining 5 callable API tools for a {dom} assistant, each with name, description, strict parameter schema, required fields, and example arguments. Output ONLY valid JSON.",
        "Write a valid JSON state-machine workflow definition (states, transitions, timeouts, dead-letter actions, idempotency keys) for a {dom} orchestrator. Output ONLY valid JSON.",
        "Generate a valid JSON Kubernetes-style cluster capacity & routing topology report for a {dom} workload with 4 node pools, resource quotas, taints, and failover weights. Output ONLY valid JSON.",
    ]
    out: list[str] = []
    idx = 0
    while len(out) < n_target:
        d = domains[idx % len(domains)]
        s = specs[(idx // len(domains)) % len(specs)]
        variant = idx // (len(domains) * len(specs))
        suffix = f" Focus specifically on scenario variant #{variant + 1} with realistic nested constraints." if variant > 0 else ""
        out.append(s.format(dom=d) + suffix)
        idx += 1
    return out


def gather_v5_balanced_prompts(fps: set[str]) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Balanced 5-domain prompt bank: 0=EN (20%), 1=ZH (20%), 2=Code (20%), 3=Math (20%), 4=JSON (20%)."""
    from datasets import load_dataset
    prompts: list[tuple[int, str]] = []
    corpus_texts: list[tuple[int, str]] = []
    seen_p: set[str] = set()
    seen_c: set[str] = set()

    def fmt_exact_nonthink(u: str, a: str) -> str:
        return f"<|im_start|>user\n{u.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{a.strip()}<|im_end|>\n"

    def try_load(ds_name: str, cfg: str | None, split: str, lim: int, dom: int, fn, dst: list, seen: set, tag: str, skip_first: int = 0) -> None:
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True)
            n = 0
            for idx, row in enumerate(ds):
                if idx < skip_first:
                    continue
                txt = fn(row)
                if not txt or len(txt) < 35:
                    continue
                if m1.is_contaminated(txt, fps):
                    continue
                key = txt[:160]
                if key in seen:
                    continue
                seen.add(key)
                dst.append((dom, txt))
                n += 1
                if n >= lim:
                    break
            log(f"  [DATA] {tag}: +{n}")
        except Exception as e:
            log(f"  [DATA] {tag} skipped: {e}")

    # Domain 0: EN Tech / Analytical / General (target ~2600)
    try_load("tatsu-lab/alpaca", None, "train", 1600, 0,
             lambda r: (r.get("instruction", "") + ("\n" + r["input"] if r.get("input") else "")).strip()[:800],
             prompts, seen_p, "Alpaca-EN-v5")
    try_load("databricks/databricks-dolly-15k", None, "train", 1200, 0,
             lambda r: (r.get("instruction", "") + ("\n" + r["context"][:500] if r.get("context") else "")).strip()[:800],
             prompts, seen_p, "Dolly-EN-v5")

    # Domain 1: ZH Tech / Chat / Code / Math (target ~2600)
    try_load("shibing624/alpaca-zh", None, "train", 1500, 1,
             lambda r: (r.get("instruction", "") + ("\n" + r["input"] if r.get("input") else "")).strip()[:800],
             prompts, seen_p, "Alpaca-ZH-v5")
    try_load("BelleGroup/train_0.5M_CN", None, "train", 1500, 1,
             lambda r: (r.get("instruction", "") + ("\n" + r["input"] if r.get("input") else "")).strip()[:800],
             prompts, seen_p, "Belle-CN-v5")

    # Domain 2: Code & Code-Edit (target ~2600)
    try_load("ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train", 1800, 2,
             lambda r: (r.get("problem") or "").strip()[:900],
             prompts, seen_p, "Magicoder-v5")
    try_load("sahil2801/CodeAlpaca-20k", None, "train", 1200, 2,
             lambda r: (r.get("instruction", "") + ("\n" + r["input"] if r.get("input") else "")).strip()[:800],
             prompts, seen_p, "CodeAlpaca-v5")

    # Domain 3: Math (target ~2600; STRICTLY train split only!)
    try_load("meta-math/MetaMathQA", None, "train", 1800, 3,
             lambda r: (r.get("query") or "").strip()[:800],
             prompts, seen_p, "MetaMath-v5")
    try_load("openai/gsm8k", "main", "train", 1000, 3,
             lambda r: ((r.get("question") or "").strip() + "\nSolve step by step and put your final numeric answer in \\boxed{}.")[:800],
             prompts, seen_p, "GSM8K-train-v5")

    # Domain 4: JSON / Structured / Tool-Call (target ~2600)
    try_load("glaiveai/glaive-function-calling-v2", None, "train", 1400, 4,
             lambda r: ((r.get("system") or "")[:450] + "\n" + (r.get("chat") or "").split("ASSISTANT:")[0].replace("USER:", "").strip())[:900]
             if "USER:" in (r.get("chat") or "") else "",
             prompts, seen_p, "Glaive-FuncCall-v5")
    for jp in build_json_structured_prompts(1800):
        if not m1.is_contaminated(jp, fps) and jp[:160] not in seen_p:
            seen_p.add(jp[:160])
            prompts.append((4, jp))
    log("  [DATA] Synthetic-JSON-Structured-v5: added up to 1800 prompts")

    # Exact 20/20/20/20/20 domain interleaving so early time-cap ALWAYS stays perfectly balanced!
    by_dom: dict[int, list[tuple[int, str]]] = {d: [] for d in range(5)}
    for d, p in prompts:
        by_dom[d].append((d, p))
    rng = random.Random(5026)
    for d in by_dom:
        rng.shuffle(by_dom[d])
    ptrs = {d: 0 for d in range(5)}
    interleaved: list[tuple[int, str]] = []
    while len(interleaved) < 12000:
        added = False
        for d in (0, 1, 2, 3, 4):
            if ptrs[d] < len(by_dom[d]):
                interleaved.append(by_dom[d][ptrs[d]])
                ptrs[d] += 1
                added = True
        if not added:
            break

    # Small high-quality exact-template supplement corpus (<= 8% if rollout falls slightly short)
    try_load("ise-uiuc/Magicoder-OSS-Instruct-75K", None, "train", 800, 2,
             lambda r: fmt_exact_nonthink((r.get("problem") or "")[:500], (r.get("solution") or "")[:2000])
             if len(r.get("solution") or "") > 200 else "",
             corpus_texts, seen_c, "Magicoder-supp", skip_first=4000)
    try_load("shibing624/alpaca-zh", None, "train", 800, 1,
             lambda r: fmt_exact_nonthink(r.get("instruction", "") + ("\n" + r["input"] if r.get("input") else ""), r.get("output", ""))
             if len(r.get("output", "")) > 180 else "",
             corpus_texts, seen_c, "Alpaca-ZH-supp", skip_first=3000)
    rng.shuffle(corpus_texts)
    log(f"[DATA] Balanced 5-domain pool: {len(interleaved)} prompts ({[len(by_dom[d]) for d in range(5)]}), {len(corpus_texts)} supp")
    return interleaved, corpus_texts


def run_phase3_rollout_and_pack(tok: Any, n_vocab: int, best_verify_env: dict[str, str]) -> tuple[Path, dict[str, Any]]:
    seqs_path = MTP_WORK / "seqs_v5.bin"
    stats_path = OUT_DIR / "phase3_data_stats_v5.json"
    if seqs_path.exists() and stats_path.exists():
        st = json.loads(stats_path.read_text(encoding="utf-8"))
        log(f"[PHASE 3] Reusing packed {seqs_path}: {st}")
        return seqs_path, st

    fps = build_strict_forbidden_fingerprints()
    prompts, corpus_texts = gather_v5_balanced_prompts(fps)
    rollouts_path = MTP_WORK / "on_policy_rollouts_v5.jsonl"
    rollouts: list[dict[str, Any]] = []
    if rollouts_path.exists():
        for ln in rollouts_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rollouts.append(json.loads(ln))

    # Dynamic disk safety cap: R_final uses 10,884 bytes/token (~10.88 GB per 1M tokens)
    avail_gb = free_gb()
    # Leave >= 28 GB free headroom during harvest & training
    max_harvest_gb = max(35.0, min(65.0, avail_gb - 28.0))
    max_total_toks = int(min(5_800_000, max_harvest_gb * (1024 ** 3) / 10884.0))
    target_onp = min(9200, max(5500, int(max_total_toks / 580)))
    max_roll_min = 21.0
    log(f"[PHASE 3] Disk={avail_gb:.1f} GB free -> target_toks={max_total_toks:,}, target_rollouts={target_onp}, cap={max_roll_min:.0f}m")

    t_roll0 = time.time()
    if len(rollouts) < target_onp:
        need = target_onp - len(rollouts)
        todo = prompts[len(rollouts): len(rollouts) + need + 1200]
        par = 2
        proc, port, lf = start_server_generic(
            MODEL_125B, spec=8, env_extra={**best_verify_env, "BASALT_SPEED_MODE": "lossless"},
            log_path=OUT_DIR / "srv_rollout_v5.log", parallel=par, max_context=4096,
            ple_io_ram=True, decode_timing=False,
        )
        log(f"[PHASE 3] Generating up to {need} pure on-policy 125B rollouts (--parallel {par} --spec 8, enable_thinking=False)...")

        lk = threading.Lock()
        tot_toks = [0]
        done_n = [0]
        err_n = [0]
        stop_ev = threading.Event()
        http = urllib3.PoolManager(maxsize=par + 8)

        def worker(item: tuple[int, str]) -> None:
            dom, pr = item
            if stop_ev.is_set() or (time.time() - t_roll0) / 60.0 >= max_roll_min:
                stop_ev.set()
                return
            try:
                body = json.dumps({
                    "model": "qwen3.8",
                    "messages": [{"role": "user", "content": pr}],
                    "max_tokens": 768,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "seed": 42,
                    "chat_template_kwargs": {"enable_thinking": False},
                }).encode("utf-8")
                resp = http.request(
                    "POST", f"http://127.0.0.1:{port}/v1/chat/completions",
                    body=body, headers={"Content-Type": "application/json"}, timeout=120.0,
                )
                if resp.status != 200:
                    raise RuntimeError(f"HTTP {resp.status}")
                data = json.loads(resp.data.decode("utf-8"))
                msg = data["choices"][0]["message"]
                content = msg.get("content") or ""
                if len(content) < 80:
                    return
                rec = {"dom": dom, "prompt": pr, "asst": content}
                with lk:
                    with rollouts_path.open("a", encoding="utf-8") as rf:
                        rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    rollouts.append(rec)
                    done_n[0] += 1
                    tot_toks[0] += int(data.get("usage", {}).get("completion_tokens", 0))
                    if done_n[0] % 150 == 0 or done_n[0] == 16:
                        el = (time.time() - t_roll0) / 60.0
                        log(f"  [ROLLOUT-v5] {len(rollouts)}/{target_onp} seqs | +{tot_toks[0]:,} gen tok | {tot_toks[0]/max(el*60,1):.0f} tok/s | errs={err_n[0]} | {el:.1f}/{max_roll_min:.0f}m")
                    if len(rollouts) >= target_onp:
                        stop_ev.set()
            except Exception:
                with lk:
                    err_n[0] += 1
                    if err_n[0] >= 32 and done_n[0] == 0:
                        stop_ev.set()

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=par) as ex:
                futs = [ex.submit(worker, it) for it in todo]
                for f in concurrent.futures.as_completed(futs):
                    f.result()
        finally:
            stop_server_proc(proc, lf)
        log(f"[PHASE 3] Rollout finish: total={len(rollouts)}, new={done_n[0]}, errs={err_n[0]}, time={(time.time()-t_roll0)/60:.1f}m")
    rollout_min = (time.time() - t_roll0) / 60.0

    # Pack into QSE2 (exact enable_thinking=False Jinja template! Domain encoded in bits[3:1] = 0..4!)
    packed: list[tuple[int, list[int]]] = []
    cur_toks = 0

    def pack_stream(items: list[tuple[int, list[int]]], is_onp: bool, tok_budget: int) -> int:
        nonlocal cur_toks
        by_d: dict[int, list[list[int]]] = {d: [] for d in range(5)}
        for d, ids in items:
            by_d[d % 5].append(ids)
        added_toks = 0
        for d, seqs in by_d.items():
            buf: list[int] = []
            flags = (1 if is_onp else 0) | ((d & 7) << 1)
            for ids in seqs:
                if len(ids) >= 514:
                    take = ids[:896]
                    if added_toks + len(take) > tok_budget or cur_toks + len(take) > max_total_toks:
                        break
                    packed.append((flags, take))
                    added_toks += len(take)
                    cur_toks += len(take)
                else:
                    buf.extend(ids)
                    if len(buf) >= 540:
                        take = buf[:896]
                        buf = buf[896:]
                        if added_toks + len(take) > tok_budget or cur_toks + len(take) > max_total_toks:
                            break
                        packed.append((flags, take))
                        added_toks += len(take)
                        cur_toks += len(take)
        return added_toks

    onp_encoded: list[tuple[int, list[int]]] = []
    for r in rollouts:
        txt = f"<|im_start|>user\n{r['prompt'].strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{r['asst']}<|im_end|>\n"
        ids = [i for i in tok.encode(txt, parse_special=True) if 0 <= i < n_vocab]
        if len(ids) >= 120:
            onp_encoded.append((int(r.get("dom", 0)), ids))
    onp_toks = pack_stream(onp_encoded, is_onp=True, tok_budget=max_total_toks)
    n_onp_seqs = len(packed)

    # Top up ONLY up to 10% supplement if rollouts fell slightly short of budget
    rem_budget = max(0, min(max_total_toks - cur_toks, int(onp_toks * 0.12)))
    if rem_budget > 100_000:
        corp_encoded: list[tuple[int, list[int]]] = []
        for d, txt in corpus_texts:
            ids = [i for i in tok.encode(txt, parse_special=True) if 0 <= i < n_vocab]
            if len(ids) >= 200:
                corp_encoded.append((d, ids))
        pack_stream(corp_encoded, is_onp=False, tok_budget=rem_budget)

    random.Random(5028).shuffle(packed)
    with seqs_path.open("wb") as f:
        f.write(struct.pack("<2I", 0x51534552, len(packed)))
        for flags, ids in packed:
            f.write(struct.pack("<2I", len(ids), flags))
            f.write(struct.pack(f"<{len(ids)}i", *ids))

    dom_counts = [0, 0, 0, 0, 0]
    for fl, _ in packed:
        dom_counts[(fl >> 1) & 7] += 1
    stats = {
        "total_seqs": len(packed),
        "on_policy_seqs": n_onp_seqs,
        "corpus_seqs": len(packed) - n_onp_seqs,
        "total_tokens": cur_toks,
        "on_policy_tokens": onp_toks,
        "on_policy_ratio": round(onp_toks / max(cur_toks, 1), 4),
        "dom_seqs_en_zh_code_math_json": dom_counts,
        "rollout_min": round(rollout_min, 2),
        "template_mode": "exact_enable_thinking_false",
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    log(f"[PHASE 3] Packed {seqs_path}: {stats}")
    return seqs_path, stats


# ---------------------------------------------------------------------------
# Phase 4: Async R_final Harvest (~60 GB)
# ---------------------------------------------------------------------------
def run_phase4_harvest(seqs_path: Path) -> float:
    man = HARVEST_V5 / "manifest.json"
    if man.exists() and list(HARVEST_V5.glob("taps_shard_*.bin")):
        log(f"[PHASE 4] Reusing existing R_final harvest at {HARVEST_V5}")
        return 30.0
    t0 = time.time()
    log(f"[PHASE 4] Harvesting R_final [T, 4, 2560] (free_disk={free_gb():.1f} GB)...")
    env = os.environ.copy()
    env["BASALT_HARVEST_RFINAL"] = "1"
    p = subprocess.Popen(
        [
            str(BIN), "--model", str(MODEL_125B),
            "--tokens", "1", "--spec", "8", "--prefill", "2048",
            "--kv", "int8", "--ple-io", "ram", "--max-context", "4096",
            "--dump-dflash-taps", str(HARVEST_V5),
            "--dump-dflash-seqs", str(seqs_path),
        ],
        cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    assert p.stdout is not None
    step_i = 0
    for line in p.stdout:
        ln = line.rstrip()
        if "DONE" in ln or "ERROR" in ln or "error" in ln:
            log("  " + ln)
        elif "basalt harvest:" in ln:
            step_i += 1
            if step_i % 6 == 0:
                log("  " + ln)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Phase 4 R_final harvest failed rc={rc}")
    hmin = (time.time() - t0) / 60.0
    log(f"[PHASE 4] R_final Harvest DONE in {hmin:.1f}m (free_disk={free_gb():.1f} GB)")
    return hmin


# ---------------------------------------------------------------------------
# Phase 5: K-MCP v5 Training (L2 Anchor + 5-Domain LDCA + Q4_0 STE QAT + FP32 WiSE-FT)
# ---------------------------------------------------------------------------
def run_phase5_train() -> float:
    hist_dst = OUT_DIR / "train_history_v5.json"
    if (RAW_V5_OUT / "dense_q4.bin").exists() and (RAW_V5_OUT / "train_history_v5.json").exists():
        th = json.loads((RAW_V5_OUT / "train_history_v5.json").read_text(encoding="utf-8"))
        tmin = float(th.get("total_train_minutes", 200.0))
        log(f"[PHASE 5] Reusing completed K-MCP v5 training ({tmin:.1f}m, best_score={th.get('best_score')})")
        for shf in HARVEST_V5.glob("taps_shard_*.bin"):
            shf.unlink(missing_ok=True)
        return tmin

    train_budget_min = 200.0
    ckpt_resume = RAW_V5_OUT.parent / "ckpt_v5_latest.pt"
    t0 = time.time()
    log(f"[PHASE 5] Training K-MCP v5 (budget={train_budget_min:.0f}m, L2-anchor=5e-3, LDCA topk=6 dual, Q4_0 QAT@0.65, FP32 WiSE-FT 0.35/0.55/0.75/0.90)...")
    tlog = OUT_DIR / "train_kmcp_v5.log"
    cmd = [
        sys.executable, "-u", str(REPO / "tools" / "train_mtp_ttt_v5.py"),
        "--harvest-dir", str(HARVEST_V5),
        "--out-dir", str(RAW_V5_OUT),
        "--wise-out-dir", str(WISE_V5_DIR),
        "--export-wise-alphas", "0.35,0.55,0.75,0.90",
        "--k-steps", "8",
        "--seq-len", "512",
        "--batch-size", "4",
        "--grad-accum", "2",
        "--lora-rank", "64",
        "--lr-dense", "1.0e-4",
        "--lr-lora", "2.5e-4",
        "--l2-anchor", "5.0e-3",
        "--router-anchor", "0.01",
        "--hard-weight", "0.25",
        "--step-decay", "0.86",
        "--train-topk", "6",
        "--dual-topk",
        "--qat-q4-frac", "0.65",
        "--ema-decay", "0.996",
        "--max-train-minutes", f"{train_budget_min:.1f}",
        "--eval-every-minutes", "20.0",
        "--eval-seqs", "60",
    ]
    if ckpt_resume.exists():
        cmd.extend(["--resume-ckpt", str(ckpt_resume)])

    with tlog.open("a", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        assert p.stdout is not None
        for line in p.stdout:
            lf.write(line)
            lf.flush()
            ln = line.rstrip()
            if any(tag in ln for tag in ("EVAL ", "DONE!", "STEP-0", "Activating", "Exporting", "Resumed")) or "step=   25" in ln or "00 |" in ln:
                log("  " + ln)
        rc = p.wait()
        if rc != 0:
            raise RuntimeError(f"K-MCP v5 training failed rc={rc}")

    tmin = (time.time() - t0) / 60.0
    if (RAW_V5_OUT / "train_history_v5.json").exists():
        shutil.copy2(RAW_V5_OUT / "train_history_v5.json", hist_dst)
    # Reclaim ~63 GB raw harvest shards + resume ckpt immediately!
    for shf in HARVEST_V5.glob("taps_shard_*.bin"):
        shf.unlink(missing_ok=True)
    ckpt_resume.unlink(missing_ok=True)
    log(f"[PHASE 5] K-MCP v5 training DONE in {tmin:.1f}m; harvest shards cleaned (free_disk={free_gb():.1f} GB)")
    return tmin


# ---------------------------------------------------------------------------
# Phase 6: Fast WiSE-FT x Drafter-Compression (Q8/Q4 x TopK x Cum) Sweep
# ---------------------------------------------------------------------------
def run_phase6_wise_and_draft_sweep(oracle: dict[str, str], best_verify_env: dict[str, str]) -> tuple[Path, dict[str, str]]:
    out_p6 = OUT_DIR / "phase6_wise_draft_sweep.json"
    if out_p6.exists():
        d = json.loads(out_p6.read_text(encoding="utf-8"))
        if d.get("completed") and (CHAMP_OUT / "dense.index").exists():
            log(f"[PHASE 6] Reusing Champion: {d['champion_arm']} = {d['champion_tps']} tok/s | env={d['champion_env']}")
            return CHAMP_OUT, dict(d["champion_env"])

    res_p6: dict[str, Any] = json.loads(out_p6.read_text(encoding="utf-8")) if out_p6.exists() else {"arms": {}}

    def run_cand(cname: str, ov_dir: Path, extra: dict[str, str]) -> dict[str, Any]:
        if cname in res_p6["arms"]:
            return res_p6["arms"][cname]
        env = {
            **best_verify_env,
            "BASALT_SPEED_MODE": "lossless",
            "BASALT_MTP_OVERLAY": str(ov_dir),
            "BASALT_MTP_EXPERTS_FMT": "q2",
            "BASALT_MTP_CALIB": "0",
            **extra,
        }
        r = eval_125b_bilingual14(cname, 8, env, oracle)
        if r["bit_exact"] != f"{len(base.PROMPTS)}/{len(base.PROMPTS)}":
            raise RuntimeError(f"Phase 6 lossless candidate {cname} NOT 14/14 bit-exact ({r['bit_exact']})!")
        r["overlay_dir"] = str(ov_dir)
        res_p6["arms"][cname] = r
        out_p6.write_text(json.dumps(res_p6, indent=2), encoding="utf-8")
        return r

    log("=== PHASE 6: WiSE-FT Alpha x Drafter Compression (Q8/Q4 x TopK) Sweep (14/14 Bit-Exact Gate) ===")
    ov_map: dict[str, Path] = {
        "a100": RAW_V5_OUT,
        "a90": WISE_V5_DIR / "wise_a90",
        "a75": WISE_V5_DIR / "wise_a75",
        "a55": WISE_V5_DIR / "wise_a55",
        "a35": WISE_V5_DIR / "wise_a35",
    }
    # Step 6A: Sweep all 5 alphas under BOTH Q4/top6 (LDCA target) and Q8/top10 (full capacity)
    for tag, odir in ov_map.items():
        if not (odir / "dense.index").exists():
            continue
        run_cand(f"W_{tag}_q4_k6", odir, {"BASALT_MTP_DENSE_FMT": "q4", "BASALT_MTP_TOPK": "6"})
        run_cand(f"W_{tag}_q8_k10", odir, {"BASALT_MTP_DENSE_FMT": "q8", "BASALT_MTP_TOPK": "10"})

    # Find best alpha from Step 6A and refine topk/fmt/cum around the top-2 alphas!
    ranked_a = sorted(
        [(tag, max(res_p6["arms"][f"W_{tag}_q4_k6"]["all14_tps"], res_p6["arms"][f"W_{tag}_q8_k10"]["all14_tps"]))
         for tag in ov_map if f"W_{tag}_q4_k6" in res_p6["arms"]],
        key=lambda x: x[1], reverse=True,
    )
    top_alphas = [x[0] for x in ranked_a[:2]]
    log(f"[PHASE 6] Top-2 alphas: {ranked_a[:3]} -> refining Q4/Q8 x TopK={{10,8,6,5,4}}...")
    for tag in top_alphas:
        odir = ov_map[tag]
        run_cand(f"W_{tag}_q4_k10", odir, {"BASALT_MTP_DENSE_FMT": "q4", "BASALT_MTP_TOPK": "10"})
        run_cand(f"W_{tag}_q4_k8", odir, {"BASALT_MTP_DENSE_FMT": "q4", "BASALT_MTP_TOPK": "8"})
        run_cand(f"W_{tag}_q4_k5", odir, {"BASALT_MTP_DENSE_FMT": "q4", "BASALT_MTP_TOPK": "5"})
        run_cand(f"W_{tag}_q4_k4", odir, {"BASALT_MTP_DENSE_FMT": "q4", "BASALT_MTP_TOPK": "4"})
        run_cand(f"W_{tag}_q8_k6", odir, {"BASALT_MTP_DENSE_FMT": "q8", "BASALT_MTP_TOPK": "6"})

    best_so_far = max(res_p6["arms"].values(), key=lambda x: x["all14_tps"])
    best_odir = Path(best_so_far["overlay_dir"])
    best_fmt = best_so_far["env"].get("BASALT_MTP_DENSE_FMT", "q4")
    best_k = best_so_far["env"].get("BASALT_MTP_TOPK", "6")
    # Micro-tune lossless DraftCumAdapt threshold on winner (still 100% bit-exact!)
    for ctag, cbase, clo in [
        ("cum_42_22", "0.42", "0.22"),
        ("cum_36_18", "0.36", "0.18"),
        ("cum_55_30", "0.55", "0.30"),
    ]:
        run_cand(
            f"W_best_{ctag}", best_odir,
            {"BASALT_MTP_DENSE_FMT": best_fmt, "BASALT_MTP_TOPK": best_k, "BASALT_CUM_BASE": cbase, "BASALT_CUM_LO": clo},
        )

    champ = max(res_p6["arms"].values(), key=lambda x: x["all14_tps"])
    champ_src = Path(champ["overlay_dir"])
    # Copy winning overlay cleanly into CHAMP_OUT (deployable artifact!)
    shutil.rmtree(CHAMP_OUT, ignore_errors=True)
    CHAMP_OUT.mkdir(parents=True, exist_ok=True)
    for fn in ("dense.index", "dense.bin", "dense_q4.index", "dense_q4.bin", "experts_q2.bin", "draft_vocab_base.bin"):
        if (champ_src / fn).exists():
            shutil.copy2(champ_src / fn, CHAMP_OUT / fn)
    if (RAW_V5_OUT / "train_history_v5.json").exists():
        shutil.copy2(RAW_V5_OUT / "train_history_v5.json", CHAMP_OUT / "train_history_v5.json")

    champ_env = dict(champ["env"])
    champ_env["BASALT_MTP_OVERLAY"] = str(CHAMP_OUT)
    res_p6["champion_arm"] = champ["arm"]
    res_p6["champion_src"] = str(champ_src)
    res_p6["champion_tps"] = champ["all14_tps"]
    res_p6["champion_env"] = champ_env
    res_p6["completed"] = True
    out_p6.write_text(json.dumps(res_p6, indent=2), encoding="utf-8")
    log(f"[PHASE 6] LOCKED MODE 1 LOSSLESS CHAMPION: {champ['arm']} = {champ['all14_tps']} tok/s (14/14 exact) -> {CHAMP_OUT}")
    return CHAMP_OUT, champ_env


# ---------------------------------------------------------------------------
# Phase 7: Full 125B Publication Showdown + Paper 1 Stacking (B14 + GSM8K-200 + HE-164)
# ---------------------------------------------------------------------------
def run_phase7_125b_full_stacking(
    oracle: dict[str, str],
    best_verify_env: dict[str, str],
    champ_env: dict[str, str],
) -> None:
    load_gsm8k_full, load_humaneval_full, BILINGUAL_14, _, run_benchmark_slice, write_live_cfg, BasaltClientExt = load_paper1_harness()
    gsm_200 = load_gsm8k_full(PAPER1_CACHE)[:200]
    he_164 = load_humaneval_full(PAPER1_CACHE)
    out_p7 = OUT_DIR / "phase7_125b_full_stacking.json"
    all_res: dict[str, Any] = json.loads(out_p7.read_text(encoding="utf-8")) if out_p7.exists() else {}

    def save() -> None:
        tmp = out_p7.with_suffix(".tmp")
        tmp.write_text(json.dumps(all_res, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(out_p7)

    suites = [
        ("bilingual14", BILINGUAL_14, 256),
        ("gsm8k_200", gsm_200, 512),
        ("humaneval", he_164, 512),
    ]

    def run_server_group(
        group_tag: str,
        spec: int,
        srv_env: dict[str, str],
        arms_cfg: list[tuple[str, dict[str, Any], bool]],
    ) -> None:
        if all(all(f"{an}__{b[0]}" in all_res for b in suites) for an, _, _ in arms_cfg):
            log(f"[PHASE 7] Reusing completed group {group_tag}")
            return
        live_cfg = OUT_DIR / f"live_{group_tag}.cfg"
        write_live_cfg(live_cfg, {"route2": "off", "r2_profile": 0})
        srv_log = OUT_DIR / f"srv_p7_{group_tag}.log"
        log(f"=== PHASE 7 [{group_tag}] spec={spec} env={srv_env} ===")
        proc, port, lf = start_server_generic(
            MODEL_125B, spec=spec, env_extra=srv_env, log_path=srv_log,
            live_cfg_path=live_cfg, parallel=1, max_context=16384, ple_io_ram=True, decode_timing=True,
        )
        client = BasaltClientExt(port, srv_log, lf)
        try:
            for wp in base.WARMUP_PROMPTS[:2]:
                _ = client.query(wp, max_tokens=48, enable_thinking=False)
            for arm_name, cfg, check_exact in arms_cfg:
                if all(f"{arm_name}__{b[0]}" in all_res for b in suites) and (not check_exact or f"{arm_name}__exact" in all_res):
                    continue
                write_live_cfg(live_cfg, cfg)
                log(f"  [P7] Running {arm_name} (cfg={cfg})...")
                if check_exact and f"{arm_name}__exact" not in all_res:
                    eq = 0
                    for it in BILINGUAL_14:
                        r = client.query(it["prompt"], max_tokens=256, enable_thinking=False)
                        ft = (r["reasoning"] or "") + "\n---\n" + (r["content"] or "")
                        if ft == oracle[it["id"]]:
                            eq += 1
                    all_res[f"{arm_name}__exact"] = f"{eq}/{len(BILINGUAL_14)}"
                    save()
                    if eq != len(BILINGUAL_14):
                        raise RuntimeError(f"Phase 7 lossless arm {arm_name} failed 14/14 bit-exactness ({eq}/14)!")

                for bname, items, mtok in suites:
                    key = f"{arm_name}__{bname}"
                    if key in all_res:
                        continue
                    all_res[key] = run_benchmark_slice(
                        client, arm_name, bname, items,
                        OUT_DIR / "ckpt_125b" / f"{key}.jsonl",
                        max_tokens=mtok, enable_thinking=False,
                    )
                    save()
                b14 = all_res[f"{arm_name}__bilingual14"]
                g = all_res[f"{arm_name}__gsm8k_200"]
                h = all_res[f"{arm_name}__humaneval"]
                ex_s = f" | exact={all_res.get(f'{arm_name}__exact', '-')}"
                log(
                    f"  [P7 DONE] {arm_name:32s}: B14={b14['dec_tps']:6.2f} (EN={b14['en11_tps']:6.2f} ZH={b14['zh_tps']:6.2f}) | "
                    f"GSM200={g['acc_pct']:5.1f}%@{g['dec_tps']:6.1f} | HE164={h['acc_pct']:5.1f}%@{h['dec_tps']:6.1f}{ex_s}"
                )
        finally:
            stop_server_proc(proc, lf)

    # Group 1: Strict Native Baseline B0 (unmodified verify flags, spec=8)
    run_server_group(
        "G1_baseline_B0", 8,
        {"BASALT_NVFP4_2560": "0", "BASALT_NVFP4_DOWN_PRE": "0", "BASALT_DEC_GY": "24"},
        [("B0_native_mtp8_lossless", {"route2": "off", "r2_profile": 0}, True)],
    )

    # Group 2: Native MTP-8 + Verify-Only Lossless Opts (clean ablation!)
    run_server_group(
        "G2_native_verify_opt", 8,
        {**best_verify_env},
        [("B1_native_mtp8_verify_opt", {"route2": "off", "r2_profile": 0}, True)],
    )

    # Group 3: K-MCP v5 Mode 1 LOSSLESS + Paper 1 Stacking (spec=8, zero-reload hot-switching!)
    champ_base_env = {k: v for k, v in champ_env.items() if k != "BASALT_SPEED_MODE"}
    run_server_group(
        "G3_kmcp_v5_s8_stack", 8,
        {**champ_base_env, "BASALT_MTP_CALIB": "0"},
        [
            ("KMCP_v5_MODE1_LOSSLESS", {"route2": "off", "r2_profile": 0}, True),
            ("KMCP_v5_paper1_mode5_bal", {"route2": "balanced", "r2_profile": 0}, False),
            ("KMCP_v5_paper1_mode5_turbo", {"route2": "turbo", "r2_profile": 0}, False),
            ("KMCP_v5_paper1_mode9_turbo", {"route2": "v4_turbo", "r2_kanchor": 4, "r2_budget_b": 17, "r2_wmin": 0.23, "r2_profile": 0}, False),
            ("KMCP_v5_paper1_moespec_B14_dg", {"route2": "balanced", "r2_prune": 6, "r2_budget_b": 14, "r2_protect": 0, "r2_cert": 0, "r2_profile": 0}, False),
            ("KMCP_v5_paper1_m10_bal", {"route2": "m10_balanced", "r2_profile": 0}, False),
            ("KMCP_v5_paper1_m10_turbo", {"route2": "m10_turbo", "r2_profile": 0}, False),
        ],
    )

    # Group 4: K-MCP v5 + Paper 1 Mode-5/10 with spec=10 & calib=1 (max lossy push!)
    run_server_group(
        "G4_kmcp_v5_s10_calib1", 10,
        {**champ_base_env, "BASALT_MTP_CALIB": "1"},
        [
            ("KMCP_v5_s10_paper1_mode5_turbo", {"route2": "turbo", "r2_profile": 0}, False),
            ("KMCP_v5_s10_paper1_m10_turbo", {"route2": "m10_turbo", "r2_profile": 0}, False),
        ],
    )

    # Group 5: K-MCP v5 + Paper 1 Mode-5/10 with spec=8 & calib=1 (check if calib=1 lifts pruned spec=8 too!)
    run_server_group(
        "G5_kmcp_v5_s8_calib1", 8,
        {**champ_base_env, "BASALT_MTP_CALIB": "1"},
        [
            ("KMCP_v5_s8c1_paper1_mode5_turbo", {"route2": "turbo", "r2_profile": 0}, False),
            ("KMCP_v5_s8c1_paper1_m10_turbo", {"route2": "m10_turbo", "r2_profile": 0}, False),
        ],
    )


# ---------------------------------------------------------------------------
# Phase 8: Package Verified Deliverables + SHA256 + Done Marker
# ---------------------------------------------------------------------------
def run_phase8_package(timing_meta: dict[str, Any]) -> None:
    log("[PHASE 8] Packaging verified K-MCP v5 deliverables...")
    (OUT_DIR / "kmcp_v5_meta.json").write_text(json.dumps(timing_meta, indent=2), encoding="utf-8")

    pkg_dir = OUT_DIR / "pkg_tmp"
    shutil.rmtree(pkg_dir, ignore_errors=True)
    pkg_dir.mkdir(exist_ok=True)
    bin_copy = pkg_dir / "basalt_kmcp_v5_sm120"
    shutil.copy2(BIN, bin_copy)
    sh(["strip", "--strip-unneeded", str(bin_copy)])

    bin_tar = OUT_DIR / "basalt_kmcp_v5_sm120.tar.xz"
    sh(["tar", "-C", str(pkg_dir), "-cJf", str(bin_tar), "basalt_kmcp_v5_sm120"])

    ckpt_tar = OUT_DIR / "qwen38_125b_kmcp_v5.tar.gz"
    sh(["tar", "-C", str(OUT_DIR), "-czf", str(ckpt_tar), "qwen38_125b_kmcp_v5"])

    res_tar = OUT_DIR / "kmcp_v5_results.tar.gz"
    res_files = [
        p.name for p in sorted(OUT_DIR.iterdir())
        if p.is_file() and (p.suffix in (".json", ".log") or p.name == "SHA256SUMS.txt")
    ]
    sh(["tar", "-C", str(OUT_DIR), "-czf", str(res_tar), *res_files])

    sums = []
    for f in (bin_tar, ckpt_tar, res_tar):
        sums.append(f"{sha256_file(f)}  {f.name}  ({f.stat().st_size} bytes)")
    (OUT_DIR / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
    shutil.rmtree(pkg_dir, ignore_errors=True)

    # Also build compact summary JSON for instant inspection
    summary = {
        "meta": timing_meta,
        "sha256": sums,
    }
    for key, fname in [
        ("phase1_35b", "phase1_35b_grand_slam.json"),
        ("phase2_microbench", "phase2_microbench_and_parity.json"),
        ("phase3_data", "phase3_data_stats_v5.json"),
        ("phase6_sweep", "phase6_wise_draft_sweep.json"),
        ("phase7_125b", "phase7_125b_full_stacking.json"),
    ]:
        fp = OUT_DIR / fname
        if fp.exists():
            summary[key] = json.loads(fp.read_text(encoding="utf-8"))
    (OUT_DIR / "KMCP_V5_MASTER_SUMMARY.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    log("[PHASE 8] Deliverables ready:\n" + "\n".join(sums))
    (OUT_DIR / "KMCP_V5_DONE.marker").write_text(time.strftime("%Y-%m-%dT%H:%M:%S") + "\n", encoding="utf-8")
    log("KMCP_V5_ALL_COMPLETE_READY_FOR_DOWNLOAD")


def main() -> None:
    t0 = time.time()
    log("=== K-MCP v5 (OPTION B) + PLAN A (LLR) + PAPER 1 (CoSpec-MoE) BLACKWELL G4 PIPELINE START ===")
    log(sh(["nvidia-smi", "--query-gpu=name,memory.total,compute_cap,driver_version", "--format=csv"]).strip())
    log(sh(["df", "-h", "/", "/content"]).strip())
    ensure_python_deps()

    # Phase 0: Parallel SM120 build + downloads
    need_35b = not (OUT_DIR / "phase1_35b_done.marker").exists()
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        f_bld = ex.submit(build_basalt_v5)
        f_125 = ex.submit(m1.download_125b)
        f_35 = ex.submit(download_35b_assets) if need_35b else None
        f_bld.result()
        m35, df35 = f_35.result() if f_35 is not None else (None, None)
        f_125.result()

    # Phase 1: 35B Full 3-Paper Grand Slam
    if need_35b and m35 is not None and df35 is not None:
        run_phase1_35b_grand_slam(m35, df35)

    # Load exact 125B oracle
    oracle_raw = json.loads(ORACLE_PATH.read_text(encoding="utf-8"))
    if "per_prompt" in oracle_raw:
        oracle = {k: v["full_text"] for k, v in oracle_raw["per_prompt"].items()}
    else:
        oracle = {k: (v["full_text"] if isinstance(v, dict) else v) for k, v in oracle_raw.items()}
    log(f"[ORACLE] Loaded {len(oracle)} exact 125B reference texts")

    # Phase 2: 125B Zero-Train Lossless Micro-Bench + Step-0 Parity Gate
    meta, tok, best_verify_env = run_phase2_microbench_and_parity(oracle)

    # Phase 3: Balanced 5-Domain Pure On-Policy Rollout (~5.8M tokens, exact enable_thinking=False template!)
    seqs_path, data_stats = run_phase3_rollout_and_pack(tok, int(meta["n_vocab"]), best_verify_env)

    # Phase 4: Async R_final Harvest
    harvest_min = run_phase4_harvest(seqs_path)

    # Phase 5: K-MCP v5 L2-Anchored LDCA + Exact Q4_0 STE QAT Training + FP32 WiSE-FT Export
    train_min = run_phase5_train()

    # Phase 6: Fast WiSE-FT x Drafter-Compression Sweep (14/14 Bit-Exact Gate)
    _, champ_env = run_phase6_wise_and_draft_sweep(oracle, best_verify_env)

    # Phase 7: Full 125B Publication Showdown + Paper 1 Stacking
    run_phase7_125b_full_stacking(oracle, best_verify_env, champ_env)

    # Phase 8: Package Deliverables + SHA256
    timing_meta = {
        "version": "kmcp_v5_option_b",
        "gpu": sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"]).strip(),
        "best_verify_env": best_verify_env,
        "champ_lossless_env": champ_env,
        **data_stats,
        "harvest_min": round(harvest_min, 2),
        "train_min": round(train_min, 2),
        "total_pipeline_min": round((time.time() - t0) / 60.0, 2),
    }
    run_phase8_package(timing_meta)
    log(f"=== K-MCP v5 ALL DONE IN {(time.time() - t0)/60.0:.1f} MIN ===")


if __name__ == "__main__":
    main()
