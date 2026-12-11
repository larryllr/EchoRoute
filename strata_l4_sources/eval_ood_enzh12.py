#!/usr/bin/env python3
"""
eval_ood_enzh12.py
==================
Strict Out-of-Distribution (OOD) EN/ZH Stress Test for LLR-MTP-32K vs Official Native 248K MTP
on Qwen4-35B-A3B (Strata q4_lite, NVIDIA L4 SM89).

Evaluates 12 real-world EN/ZH scenarios strictly outside the 5-domain technical training corpus
(6 ZH: classical Chinese, clinical medicine, civil/corporate law, literary fiction/dialogue,
culinary/seasonal folklore, financial audit/tax; 6 EN: Victorian fiction/dialogue, clinical
neurology/pharmacology, corporate contract law, musicology/art criticism, casual everyday
advice, macroeconomics/antitrust).

Reports for each arm (AR, Native 248K N=2, Native 32K+Q4 zero-train N=2, LLR-MTP-32K Champion,
and LLR-MTP-32K + EchoRoute balanced):
  - Overall, EN-only, ZH-only, and per-scenario dec_tps, wall_tps, acc_rate, tpw
  - Exact 32K d2t vocabulary coverage & OOV token rate (%) on generated outputs per scenario!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, "/content/strata_scripts")
import run_strata_q4_planb as planb  # type: ignore

WORK = Path("/content/strata_work")
HARVEST_DIR = WORK / "harvest"
OUT_DIR = WORK / "outputs"
MTP_NATIVE = WORK / "mtp_native_rt"
DVOCAB_32K = HARVEST_DIR / "draft_vocab_32k.bin"

OOD_ENZH_12: List[Dict[str, str]] = [
    # --- 6 Out-of-Distribution Chinese Scenarios ---
    {
        "id": "zh_classical",
        "lang": "zh",
        "category": "古文策论/生僻史地",
        "prompt": "请仿《资治通鉴》与唐宋政论之体，用典雅凝练的文言文撰写一篇论汉唐西域都护府驿传、烽燧与屯田制度得失的策论，可提及玉门、敦煌、龟兹、疏勒、漕运与羁縻州府。",
    },
    {
        "id": "zh_medical",
        "lang": "zh",
        "category": "临床医学/药理",
        "prompt": "请从病理生理机制、心电图及超声心动图表现、鉴别诊断以及抗凝与负性肌力药物选择禁忌等角度，详述肥厚型梗阻性心肌病合并心房颤动的临床诊疗思路，并比较其与缩窄性心包炎的异同。",
    },
    {
        "id": "zh_legal",
        "lang": "zh",
        "category": "民商法/合同诉讼",
        "prompt": "请依据中国《民法典》与《公司法》相关原理，起草一份关于跨境股权代持协议效力、对赌回购条款触发及过高违约金请求司法酌减的民事代理词核心抗辩意见。",
    },
    {
        "id": "zh_fiction",
        "lang": "zh",
        "category": "文学小说/口语对话",
        "prompt": "请写一段富有画面感与人物潜台词的现代都市短篇小说场景：梅雨季深夜，江南老街一间即将拆迁的旧茶馆里，两位阔别十二年的老友意外重逢，通过动作细节和克制的对话带出往事。",
    },
    {
        "id": "zh_culinary",
        "lang": "zh",
        "category": "饮食烹饪/节气博物",
        "prompt": "请详细介绍江南春夏时令菜肴（如腌笃鲜、糟卤毛豆、熟醉河蟹、清炒菱角米）在选料、焯水去腥、火候收汁、酒糟发酵风味及传统节气食俗上的讲究。",
    },
    {
        "id": "zh_finance",
        "lang": "zh",
        "category": "财税审计/合并报表",
        "prompt": "请结合企业会计准则实务，分析上市公司并购重组后商誉减值测试的关键假设风险、递延所得税资产可转回性判断，以及跨国关联交易转移定价的税务合规核查要点。",
    },
    # --- 6 Out-of-Distribution English Scenarios ---
    {
        "id": "en_fiction",
        "lang": "en",
        "category": "Literary Fiction & Dialogue",
        "prompt": "Write an atmospheric literary short story scene set in a storm-battered Victorian coastal inn where a retired cartographer and a mysterious ship's chandler spar over an unmarked sea chart through sharp dialogue and rich sensory detail.",
    },
    {
        "id": "en_medical",
        "lang": "en",
        "category": "Clinical Neurology & Pharmacology",
        "prompt": "Provide a thorough clinical comparison of Guillain-Barre syndrome, myasthenia gravis crisis, and botulism, detailing neuromuscular junction pathophysiology, electrodiagnostic findings, anticholinesterase pharmacology, and ICU respiratory management.",
    },
    {
        "id": "en_legal",
        "lang": "en",
        "category": "Corporate & Contract Law",
        "prompt": "Draft a formal legal memorandum analyzing the enforceability of Material Adverse Effect (MAE) clauses, force majeure allocation, and board fiduciary duties under Delaware corporate law during a distressed cross-border merger.",
    },
    {
        "id": "en_arts",
        "lang": "en",
        "category": "Musicology & Art Criticism",
        "prompt": "Write a critical essay comparing contrapuntal architecture in J.S. Bach's late fugues, timbral impressionism in Debussy's orchestral preludes, and chiaroscuro composition in Caravaggio's religious paintings.",
    },
    {
        "id": "en_casual",
        "lang": "en",
        "category": "Casual Everyday Advice",
        "prompt": "Write a warm, down-to-earth, conversational letter to a close friend who is moving across the country on a tight budget, sharing practical tips on apartment hunting, avoiding rental scams, cheap weekly meal prep, and making genuine friends in a new town.",
    },
    {
        "id": "en_macro",
        "lang": "en",
        "category": "Macroeconomics & Antitrust",
        "prompt": "Write a detailed policy brief evaluating sovereign debt restructuring under collective action clauses, the transmission lags of central bank quantitative tightening on commercial real estate, and structural versus behavioral remedies in vertical antitrust enforcement.",
    },
]


def eval_ood_arm(
    ple_gguf: Path,
    tok,
    d2t_set: set,
    arm_name: str,
    extra_args: List[str],
    env_extra: Optional[dict] = None,
    max_new: int = 256,
) -> dict:
    planb.log(f"[OOD-12] Running arm: {arm_name} ...")
    cli = planb.StrataServeClient(ple_gguf, extra_args, env_extra=env_extra, max_ctx=4096)
    # Warmup 1 short call so CUDA graphs are captured before timing
    w_ids = planb.format_chat_qwen4(tok, "Count from 1 to 10.")
    _ = cli.gen(w_ids, max_new=16)

    per_item = []
    tot_gen = 0
    tot_dec_ms = 0.0
    tot_wall_ms = 0.0
    tot_acc = 0
    tot_off = 0
    tot_oov = 0

    for item in OOD_ENZH_12:
        pids = planb.format_chat_qwen4(tok, item["prompt"])
        res = cli.gen(pids, max_new=max_new)
        gen_toks = res["tokens"]
        n_gen = res["n_gen"]
        n_oov = sum(1 for t in gen_toks if t not in d2t_set)
        tot_gen += n_gen
        tot_dec_ms += res["decode_ms"]
        tot_wall_ms += res["wall_ms"]
        tot_acc += res["draft_acc"]
        tot_off += res["draft_off"]
        tot_oov += n_oov
        item_dec = n_gen / max(res["decode_ms"] / 1000.0, 1e-6)
        item_acc = (res["draft_acc"] / res["draft_off"]) if res["draft_off"] > 0 else 0.0
        item_tpw = n_gen / max(1, n_gen - res["draft_acc"]) if res["draft_off"] > 0 else 1.0
        per_item.append({
            "id": item["id"],
            "lang": item["lang"],
            "category": item["category"],
            "n_gen": n_gen,
            "dec_tps": round(item_dec, 2),
            "wall_tps": round(n_gen / max(res["wall_ms"] / 1000.0, 1e-6), 2),
            "decode_ms": round(res["decode_ms"], 2),
            "wall_ms": round(res["wall_ms"], 2),
            "draft_acc": res["draft_acc"],
            "draft_off": res["draft_off"],
            "acc_rate": round(item_acc, 4),
            "tpw": round(item_tpw, 3),
            "oov_32k_tokens": n_oov,
            "oov_32k_pct": round(100.0 * n_oov / max(1, n_gen), 2),
        })

    stderr_txt = cli.close()
    dec_tps = tot_gen / max(tot_dec_ms / 1000.0, 1e-6)
    wall_tps = tot_gen / max(tot_wall_ms / 1000.0, 1e-6)
    acc_rate = (tot_acc / tot_off) if tot_off > 0 else 0.0
    tpw = tot_gen / max(1, tot_gen - tot_acc) if tot_off > 0 else 1.0

    def subset_stats(lang: str) -> dict:
        sub = [x for x in per_item if x["lang"] == lang]
        sg = sum(x["n_gen"] for x in sub)
        sd = sum(x["decode_ms"] for x in sub)
        sw = sum(x["wall_ms"] for x in sub)
        sa = sum(x["draft_acc"] for x in sub)
        so = sum(x["draft_off"] for x in sub)
        sv = sum(x["oov_32k_tokens"] for x in sub)
        return {
            "tokens": sg,
            "dec_tps": round(sg / max(sd / 1000.0, 1e-6), 2),
            "wall_tps": round(sg / max(sw / 1000.0, 1e-6), 2),
            "acc_rate": round(sa / so, 4) if so > 0 else 0.0,
            "tpw": round(sg / max(1, sg - sa), 3) if so > 0 else 1.0,
            "oov_32k_pct": round(100.0 * sv / max(1, sg), 2),
        }

    out = {
        "arm": arm_name,
        "extra_args": extra_args,
        "env": env_extra or {},
        "total_tokens": tot_gen,
        "dec_tps": round(dec_tps, 2),
        "wall_tps": round(wall_tps, 2),
        "acc_rate": round(acc_rate, 4),
        "tpw": round(tpw, 3),
        "oov_32k_pct": round(100.0 * tot_oov / max(1, tot_gen), 2),
        "en": subset_stats("en"),
        "zh": subset_stats("zh"),
        "echoroute_stats": planb.parse_echoroute_stats(stderr_txt),
        "per_item": per_item,
    }
    planb.log(
        f"[OOD-12] {arm_name:32s} | dec={out['dec_tps']:6.2f} (EN={out['en']['dec_tps']:5.1f} ZH={out['zh']['dec_tps']:5.1f}) "
        f"| wall={out['wall_tps']:6.2f} | acc={out['acc_rate']*100:5.1f}% | tpw={out['tpw']:.2f} | OOV_32K={out['oov_32k_pct']:.2f}%"
    )
    return out


def main() -> None:
    master_path = OUT_DIR / "STRATA_QWEN4_L4_PLANB_RESULTS.json"
    master = json.loads(master_path.read_text(encoding="utf-8"))
    champ = master["stage1_champion"]
    champ_dir = Path(champ["dir"])
    champ_spec = int(champ["best_spec"])
    champ_kd = int(champ["best_kd"])
    sigma_path = OUT_DIR / "sigma_40.txt"

    ple_gguf, _ = planb.run_stage0_setup()
    tok = planb.load_strata_tokenizer()
    d2t_set = set(np.fromfile(str(DVOCAB_32K), dtype=np.int32).tolist())

    ood_path = OUT_DIR / "OOD_ENZH12_RESULTS.json"
    ood_res: dict = json.loads(ood_path.read_text(encoding="utf-8")) if ood_path.exists() else {"prompts": OOD_ENZH_12, "arms": {}}
    arms = ood_res.setdefault("arms", {})

    def save() -> None:
        ood_path.write_text(json.dumps(ood_res, indent=2, ensure_ascii=False), encoding="utf-8")

    # 1. Pure AR
    if "strata_ar" not in arms:
        arms["strata_ar"] = eval_ood_arm(ple_gguf, tok, d2t_set, "strata_ar", ["--spec", "2"])
        save()

    # 2. Official Native MTP 248K Q8_0 (strongest window N=2)
    if "native_mtp_248k_N2" not in arms:
        arms["native_mtp_248k_N2"] = eval_ood_arm(
            ple_gguf, tok, d2t_set, "native_mtp_248k_N2",
            ["--mtp", str(MTP_NATIVE), "--spec", "3", "--spec-min-p", "0"],
        )
        save()

    # 3. Zero-Train Native MTP + 32K d2t + Q4_0 (N=2, isolates 32K OOV impact without training)
    if "native_mtp_32k_q4_N2" not in arms:
        arms["native_mtp_32k_q4_N2"] = eval_ood_arm(
            ple_gguf, tok, d2t_set, "native_mtp_32k_q4_N2",
            ["--mtp", str(MTP_NATIVE), "--mtp-q4", "all", "--mtp-draft-vocab", str(DVOCAB_32K), "--spec", "3", "--spec-min-p", "0"],
        )
        save()

    # 4. Trained Stage 1 Champion LLR-MTP-32K (at champion spec & Kd)
    champ_args = ["--mtp", str(champ_dir), "--mtp-q4", "all", "--mtp-draft-vocab", str(DVOCAB_32K), "--spec", str(champ_spec), "--spec-min-p", "0"]
    champ_env = {"STRATA_MTP_TOPK": str(champ_kd)}
    if "llr_mtp_32k_champion" not in arms:
        arms["llr_mtp_32k_champion"] = eval_ood_arm(
            ple_gguf, tok, d2t_set, f"llr_mtp_32k_champion_{champ['name']}", champ_args, env_extra=champ_env,
        )
        save()

    # 5. Also test LLR-MTP-32K at N=2 (same window as Native 248K N=2) + Adaptive --spec-min-p 0.35
    if champ_spec != 3 and "llr_mtp_32k_N2" not in arms:
        arms["llr_mtp_32k_N2"] = eval_ood_arm(
            ple_gguf, tok, d2t_set, "llr_mtp_32k_N2",
            ["--mtp", str(champ_dir), "--mtp-q4", "all", "--mtp-draft-vocab", str(DVOCAB_32K), "--spec", "3", "--spec-min-p", "0"],
            env_extra=champ_env,
        )
        save()

    if "llr_mtp_32k_N7_minp035" not in arms:
        arms["llr_mtp_32k_N7_minp035"] = eval_ood_arm(
            ple_gguf, tok, d2t_set, "llr_mtp_32k_N7_minp035",
            ["--mtp", str(champ_dir), "--mtp-q4", "all", "--mtp-draft-vocab", str(DVOCAB_32K), "--spec", "8", "--spec-min-p", "0.35"],
            env_extra=champ_env,
        )
        save()

    # 6. Stage 1 + Stage 2 EchoRoute balanced (if sigma_40 exists)
    if sigma_path.exists() and "llr_mtp_32k_echoroute_balanced" not in arms:
        er_env = dict(champ_env)
        er_env.update({
            "STRATA_ECHOROUTE": "balanced",
            "STRATA_ECHOROUTE_SIGMA": str(sigma_path),
            "STRATA_ECHOROUTE_STATS": "1",
        })
        arms["llr_mtp_32k_echoroute_balanced"] = eval_ood_arm(
            ple_gguf, tok, d2t_set, "llr_mtp_32k_echoroute_balanced", champ_args, env_extra=er_env,
        )
        save()

    # Merge summary cleanly into master JSON too
    master["ood_enzh12"] = ood_res
    master_path.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    planb.log(f"[OOD-12] COMPLETE -> saved {ood_path} and merged into {master_path}")


if __name__ == "__main__":
    main()
