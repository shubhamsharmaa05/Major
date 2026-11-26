"""Evaluation metrics, statistical tests, ablation, error analysis, and artifact readers.

Preserves is_correct, faithfulness, sfr, stats_table, ablation_table, categorize,
and supporting research functions verbatim from graphrag_full.py.
"""
from __future__ import annotations

import csv
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as _pd

from app.core.extraction import CFG, SEED, STOP, SYSTEMS, get_work_dir, log, norm, norm_ans
from app.core.llm_client import QuotaExhausted, build_prompt, parse_output


# ----------------------------------------------------------------------------- run (cached)
def cache_path(tag):
    return get_work_dir() / "cache" / f"answers_{re.sub(r'[^A-Za-z0-9_.-]', '_', tag)}.jsonl"


def load_records(tag):
    p, recs = cache_path(tag), {}
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                recs[r["key"]] = r
    return recs


def rec_key(system, qid, hops, budget):
    return f"{system}|{qid}|h{hops}|b{budget}"


def run_systems(items, retr, llm, systems, hops, limit=None, tag=None):
    tag = tag or llm.name
    p = cache_path(tag); p.parent.mkdir(parents=True, exist_ok=True)
    recs = load_records(tag); todo = failed = 0
    f = open(p, "a", encoding="utf-8")
    try:
        for it in (items[:limit] if limit else items):
            for s in systems:
                h = hops if s != "baseline" else 0
                key = rec_key(s, it["_id"], h, CFG["budget_words"])
                if key in recs:
                    continue
                todo += 1
                t0 = time.time()
                res = retr.retrieve(s, it["question"], hops)
                prompt = build_prompt(it["question"], res["units"])
                try:
                    raw = llm.generate(prompt, meta=dict(item=it, units=res["units"]))
                except QuotaExhausted as e:
                    log.error("daily quota exhausted -> stop. Re-run later; cache keeps progress. %s", e)
                    return recs
                except Exception as e:
                    failed += 1; log.error("%s q=%s failed: %s (not cached; re-run resumes)", s, it["_id"], e); continue
                ans, ev = parse_output(raw)
                r = dict(key=key, system=s, hops=h, qid=it["_id"], answer=ans, evidence=ev, raw=raw,
                         units=[[u["title"], u["i"], u["depth"], u["src"]] for u in res["units"]],
                         context=" ".join(u["text"] for u in res["units"]), meta=res["meta"],
                         latency=round(time.time() - t0, 3))
                recs[key] = r; f.write(json.dumps(r) + "\n"); f.flush()
    finally:
        f.close()
    log.info("run done: %d attempted this session, %d failed, %d total cached", todo, failed, len(recs))
    return recs


# ----------------------------------------------------------------------------- metrics
def f1_tok(p, g):
    p, g = norm_ans(p).split(), norm_ans(g).split()
    c = sum((Counter(p) & Counter(g)).values())
    if not p or not g or c == 0:
        return 0.0
    pr, rc = c / len(p), c / len(g)
    return 2 * pr * rc / (pr + rc)


def is_correct(pred, gold):
    p, g = norm_ans(pred), norm_ans(gold)
    if not p or p.startswith("insufficient"):
        return False
    if g in ("yes", "no"):
        return p.split()[0] == g
    if p == g:
        return True
    return bool(re.search(rf"\b{re.escape(g)}\b", p)) and len(p.split()) <= len(g.split()) + 8


def faithfulness(rec):
    """Proxy: share of content tokens of the quoted EVIDENCE that occur in the retrieved context.
    Abstention counts as faithful (1.0). No evidence given for a real answer -> 0."""
    if norm_ans(rec["answer"]).startswith("insufficient"):
        return 1.0
    ev = [t for t in norm(rec["evidence"]).split() if t not in STOP]
    if not ev:
        return 0.0
    ctx = set(norm(rec["context"]).split())
    return sum(t in ctx for t in ev) / len(ev)


def sfr(rec, item):
    gold = {(t, i) for t, i in item["supporting_facts"]}
    got = {(u[0], u[1]) for u in rec["units"]}
    gp = {t for t, _ in gold}; gotp = {u[0] for u in rec["units"]}
    return len(gold & got) / len(gold), len(gp & gotp) / len(gp)


def compute_rows(items, recs):
    import pandas as pd
    rows = []
    for idx, it in enumerate(items):
        for s in SYSTEMS:
            r = recs.get(rec_key(s, it["_id"], 0 if s == "baseline" else CFG["hops"], CFG["budget_words"]))
            if not r:
                continue
            ss, sp_ = sfr(r, it)
            rows.append(dict(qid=it["_id"], type=it["type"], split="dev" if idx < CFG["dev_n"] else "test", system=s,
                             correct=int(is_correct(r["answer"], it["answer"])), f1=f1_tok(r["answer"], it["answer"]),
                             faith=faithfulness(r), sfr_sent=ss, sfr_par=sp_, ctx_words=len(r["context"].split()),
                             abstain=int(norm_ans(r["answer"]).startswith("insufficient")),
                             fallback=int(r["meta"]["fallback_used"]), linked=int(r["meta"]["linked"]),
                             n_graph_units=r["meta"]["n_graph_units"], latency=r["latency"]))
    return pd.DataFrame(rows)


def md(df, nd=3):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(f"{v:.{nd}f}" if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join(lines)


CAT = _pd.CategoricalDtype(SYSTEMS, ordered=True)


def main_table(df, by_type=False):
    g = ["system"] + (["type"] if by_type else [])
    t = df.groupby(g).agg(n=("qid", "count"), correctness=("correct", "mean"), f1=("f1", "mean"),
                          faithfulness=("faith", "mean"), SFR_sent=("sfr_sent", "mean"), SFR_par=("sfr_par", "mean"),
                          ctx_words=("ctx_words", "mean"), abstain=("abstain", "mean"),
                          fallback_rate=("fallback", "mean")).reset_index()
    t["system"] = t["system"].astype(CAT)
    return t.sort_values(g).reset_index(drop=True)


# ----------------------------------------------------------------------------- stats
def mcnemar_exact(x, y):
    from scipy.stats import binomtest
    b = int(((x == 1) & (y == 0)).sum()); c = int(((x == 0) & (y == 1)).sum())
    return b, c, (1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue))


def wilcoxon_p(x, y):
    from scipy.stats import wilcoxon
    d = np.asarray(x) - np.asarray(y)
    if not np.any(d):
        return 1.0
    try:
        return float(wilcoxon(x, y, zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def stats_table(df, subset="test"):
    import pandas as pd
    d = df[df["split"] == subset] if subset != "all" else df
    pairs = [("baseline", "graph_standalone"), ("baseline", "graph_fallback"), ("graph_standalone", "graph_fallback")]
    out = []
    for a, b in pairs:
        A = d[d.system == a].set_index("qid"); B = d[d.system == b].set_index("qid")
        ids = A.index.intersection(B.index)
        if len(ids) == 0:
            continue
        A, B = A.loc[ids], B.loc[ids]
        b01, c10, p = mcnemar_exact(A["correct"].values, B["correct"].values)
        out.append(dict(comparison=f"{a} vs {b}", metric="correctness", n=len(ids), mean_a=A["correct"].mean(),
                        mean_b=B["correct"].mean(), test="McNemar exact", note=f"a-only={b01}, b-only={c10}", p_raw=p))
        for m in ["faith", "sfr_sent"]:
            out.append(dict(comparison=f"{a} vs {b}", metric={"faith": "faithfulness", "sfr_sent": "SFR_sent"}[m],
                            n=len(ids), mean_a=A[m].mean(), mean_b=B[m].mean(), test="Wilcoxon signed-rank",
                            note="", p_raw=wilcoxon_p(A[m].values, B[m].values)))
    t = pd.DataFrame(out)
    if len(t):
        t["p_bonferroni"] = (t["p_raw"] * len(t)).clip(upper=1.0)
        t["significant_0.05"] = t["p_bonferroni"] < 0.05
    return t


# ----------------------------------------------------------------------------- ablation (retrieval-level, free)
def ablation_table(items, retr, subset="test"):
    import pandas as pd
    rows = []
    for h in (1, 2, 3):
        for s in ("graph_standalone", "graph_fallback"):
            v = []
            for idx, it in enumerate(items):
                if subset == "test" and idx < CFG["dev_n"]:
                    continue
                res = retr.retrieve(s, it["question"], h)
                gold = {(t, i) for t, i in it["supporting_facts"]}
                got = {(u["title"], u["i"]) for u in res["units"]}
                v.append((len(gold & got) / len(gold), int(gold <= got), int(res["meta"]["linked"]),
                          int(res["meta"]["fallback_used"]), res["meta"]["n_graph_units"], it["type"]))
            for typ in ("all", "bridge", "comparison"):
                w = [x for x in v if typ == "all" or x[5] == typ]
                if w:
                    rows.append(dict(hops=h, system=s, type=typ, n=len(w), SFR_sent=np.mean([x[0] for x in w]),
                                     all_gold=np.mean([x[1] for x in w]), linked=np.mean([x[2] for x in w]),
                                     fallback_rate=np.mean([x[3] for x in w]), avg_graph_units=np.mean([x[4] for x in w])))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- error analysis
def categorize(row, rec):
    if row["correct"]:
        return "correct"
    if row["abstain"]:
        return "abstained_no_sufficient_evidence" if row["sfr_sent"] < 1 else "abstained_despite_gold_evidence"
    if row["system"] != "baseline" and not row["linked"]:
        return "entity_linking_failed"
    if row["system"] != "baseline" and row["n_graph_units"] == 0:
        return "linked_but_no_graph_facts"
    if row["sfr_sent"] < 1:
        return "missing_supporting_fact(retrieval)"
    if row["f1"] >= 0.5:
        return "format/normalization_mismatch"
    return "reasoning_or_generation_error"


def error_analysis(items, recs):
    import pandas as pd
    df = compute_rows(items, recs)
    byid = {it["_id"]: it for it in items}
    cats = []
    for _, r in df.iterrows():
        rec = recs[rec_key(r.system, r.qid, 0 if r.system == "baseline" else CFG["hops"], CFG["budget_words"])]
        cats.append(categorize(r, rec))
    df["category"] = cats
    summ = df[df.category != "correct"].groupby(["system", "type", "category"]).size().reset_index(name="count")
    summ["system"] = summ["system"].astype(CAT)
    summ = summ.sort_values(["system", "type", "count"], ascending=[True, True, False])
    fails = df[(df.category != "correct") & (df.system != "baseline")].sample(frac=1, random_state=SEED).head(20)
    cases = []
    for _, r in fails.iterrows():
        rec = recs[rec_key(r.system, r.qid, CFG["hops"], CFG["budget_words"])]
        cases.append(dict(qid=r.qid, system=r.system, type=r["type"], category=r.category,
                          question=byid[r.qid]["question"], gold=byid[r.qid]["answer"], predicted=rec["answer"],
                          seeds="; ".join(rec["meta"]["seeds"]), sfr_sent=round(r.sfr_sent, 2), your_note=""))
    return summ, pd.DataFrame(cases), df


# ----------------------------------------------------------------------------- human validation
def human_sheet(items, recs, n=20):
    rng = random.Random(SEED)
    test = [it for k, it in enumerate(items) if k >= CFG["dev_n"]] or items
    br = [x for x in test if x["type"] == "bridge"]; co = [x for x in test if x["type"] == "comparison"]
    pick = rng.sample(br, min(len(br), n // 2)) + rng.sample(co, min(len(co), n - n // 2)); rng.shuffle(pick)
    d = get_work_dir() / "human"; d.mkdir(parents=True, exist_ok=True)
    key, rows = {}, []
    for it in pick:
        order = SYSTEMS[:]; rng.shuffle(order); key[it["_id"]] = order
        row = dict(qid=it["_id"], question=it["question"], gold_answer=it["answer"])
        for lab, s in zip("ABC", order):
            r = recs.get(rec_key(s, it["_id"], 0 if s == "baseline" else CFG["hops"], CFG["budget_words"]))
            row[f"answer_{lab}"] = r["answer"] if r else "(missing)"
        for lab in "ABC":
            row[f"correct_{lab}"] = ""
        rows.append(row)
    with open(d / "rater_sheet_template.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(d / "key_DO_NOT_SHARE.json", "w", encoding="utf-8") as f:
        json.dump(key, f)
    log.info("wrote %s.", d / "rater_sheet_template.csv")


def human_kappa(items, recs):
    from sklearn.metrics import cohen_kappa_score
    d = get_work_dir() / "human"
    r1 = list(csv.DictReader(open(d / "rater1.csv", encoding="utf-8")))
    r2 = list(csv.DictReader(open(d / "rater2.csv", encoding="utf-8")))
    key = json.load(open(d / "key_DO_NOT_SHARE.json", encoding="utf-8"))
    byid = {it["_id"]: it for it in items}
    a, b, auto = [], [], []
    for x, y in zip(r1, r2):
        for lab in "ABC":
            if x[f"correct_{lab}"] == "" or y[f"correct_{lab}"] == "":
                continue
            a.append(int(x[f"correct_{lab}"])); b.append(int(y[f"correct_{lab}"]))
            s = key[x["qid"]]["ABC".index(lab)]
            r = recs[rec_key(s, x["qid"], 0 if s == "baseline" else CFG["hops"], CFG["budget_words"])]
            auto.append(int(is_correct(r["answer"], byid[x["qid"]]["answer"])))
    k = cohen_kappa_score(a, b)
    cons = [int(p == q == 1) for p, q in zip(a, b)]
    k_auto = cohen_kappa_score(cons, auto)
    out = dict(n_judgements=len(a), raw_agreement=float(np.mean(np.array(a) == np.array(b))), kappa_rater1_rater2=float(k),
               kappa_consensus_vs_automatic_rule=float(k_auto))
    json.dump(out, open(d / "kappa.json", "w", encoding="utf-8"), indent=1)
    return out


def report(items, retr, tag):
    work = get_work_dir()
    recs = load_records(tag)
    out = work / "results"; out.mkdir(parents=True, exist_ok=True)
    df = compute_rows(items, recs)
    if df.empty:
        log.error("no cached answers for tag %s; run `run` first", tag); return
    df.to_csv(out / "per_question.csv", index=False)
    parts = [f"# Results (generator tag: {tag})\n", f"Context budget: {CFG['budget_words']} words for every system; "
             f"dev = first {CFG['dev_n']} questions (used for tuning), test = remaining.\n"]
    for sub in ("test", "all"):
        d = df[df.split == "test"] if sub == "test" else df
        t = main_table(d); t.to_csv(out / f"main_{sub}.csv", index=False)
        parts += [f"## Main results ({sub})\n", md(t), "\n", f"### By question type ({sub})\n", md(main_table(d, True)), "\n"]
    st = stats_table(df, "test"); st.to_csv(out / "stats_test.csv", index=False)
    parts += ["## Significance (test split, Bonferroni over all rows)\n", md(st), "\n"]
    ab = ablation_table(items, retr); ab.to_csv(out / "ablation_hops.csv", index=False)
    parts += ["## Ablation: hops (retrieval level, test split)\n", md(ab), "\n"]
    summ, cases, _ = error_analysis(items, recs)
    summ.to_csv(out / "error_categories.csv", index=False); cases.to_csv(out / "error_cases_to_annotate.csv", index=False)
    parts += ["## Error categories (all failures)\n", md(summ), "\n"]
    k = work / "human" / "kappa.json"
    if k.exists():
        parts += ["## Human validation\n", "```\n" + k.read_text() + "\n```\n"]
    gs = work / "graph_stats.json"
    if gs.exists():
        parts += ["## Graph statistics\n", "```\n" + gs.read_text() + "\n```\n"]
    (out / "summary.md").write_text("\n".join(parts), encoding="utf-8")
    log.info("wrote %s", out / "summary.md")


# ----------------------------------------------------------------------------- artifact inspection for API/UI
def load_research_artifacts() -> dict:
    """Read real dataset, graph stats, and evaluation result CSVs from GRAPHRAG_DIR without fabricating."""
    work = get_work_dir()
    ws_path = work / "working_set.json"
    gs_path = work / "graph_stats.json"
    res_dir = work / "results"

    dataset_total = None
    processed_questions = 0
    if ws_path.exists():
        try:
            ws = json.loads(ws_path.read_text(encoding="utf-8"))
            dataset_total = len(ws)
        except Exception:
            dataset_total = None

    graph_stats = None
    if gs_path.exists():
        try:
            graph_stats = json.loads(gs_path.read_text(encoding="utf-8"))
        except Exception:
            graph_stats = None

    def _sanitize_val(v):
        if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
            return None
        return v

    def _read_csv_records(filename: str):
        p = res_dir / filename
        if not p.exists() or p.stat().st_size == 0:
            return None
        try:
            df = _pd.read_csv(p)
        except _pd.errors.EmptyDataError:
            return None
        if df.empty:
            return None
        df_obj = df.astype(object).where(_pd.notnull(df), None)
        return [{k: _sanitize_val(v) for k, v in row.items()} for row in df_obj.to_dict(orient="records")]

    per_question = _read_csv_records("per_question.csv")
    if per_question:
        processed_questions = len({r["qid"] for r in per_question if "qid" in r})

    cache_files = sorted((work / "cache").glob("answers_*.jsonl")) if (work / "cache").exists() else []
    cache_tags = [p.stem.replace("answers_", "") for p in cache_files]

    summary_md = None
    if (res_dir / "summary.md").exists():
        summary_md = (res_dir / "summary.md").read_text(encoding="utf-8")

    return {
        "work_dir": str(work),
        "dataset_questions": dataset_total,
        "processed_questions": processed_questions,
        "graph_stats": graph_stats,
        "evaluation_available": per_question is not None or _read_csv_records("main_all.csv") is not None,
        "cache_tags": cache_tags,
        "main_test": _read_csv_records("main_test.csv"),
        "main_all": _read_csv_records("main_all.csv"),
        "per_question": per_question,
        "stats_test": _read_csv_records("stats_test.csv"),
        "ablation_hops": _read_csv_records("ablation_hops.csv"),
        "error_categories": _read_csv_records("error_categories.csv"),
        "summary_md": summary_md,
    }
