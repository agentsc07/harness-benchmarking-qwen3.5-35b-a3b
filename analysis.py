"""Reproduce every number and figure in README.md from the files in data/.

    python3 analysis.py           # print the results and write figures/results.svg
    python3 analysis.py --json    # print every README number as JSON (used to fill the README)

Requires Python 3.9+ and numpy. Reads only data/runs.csv, data/tasks.csv, data/runs_108.csv and data/tasks_108.csv.
No network access.
"""
from __future__ import annotations

import csv
import itertools
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from math import comb
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
B = 100_000          # bootstrap resamples (over tasks)
SEED = 0             # numpy seed for the bootstrap
WINDOW = 262_144     # served context window (tokens)

# Neutral order, used everywhere (table, figure): earlier batch, then later batch, alphabetical within each.
EARLY = ["mini-swe-agent", "openhands", "swe-agent"]        # earlier batch, host1
LATER = ["codex", "freehand", "opencode", "pi"]             # later batch, host2
H = EARLY + LATER
NAME = {"mini-swe-agent": "mini-swe-agent", "swe-agent": "SWE-agent", "openhands": "OpenHands",
        "opencode": "opencode", "codex": "Codex CLI", "pi": "pi", "freehand": "FreeHand"}


# ---------------------------------------------------------------------------------------------------- helpers
def rnd(x: float, nd: int = 0) -> str:
    """Round half up (not Python's round-half-to-even), returned as text."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def pct(x: float, nd: int = 0) -> str:
    return rnd(100 * x, nd) + "%"


def tok(x: float) -> str:
    return rnd(x / 1e6, 1) + "M" if x >= 1e6 else rnd(x / 1e3) + "k"


def b(v: str) -> bool:
    return v == "True"


def f(v: str):
    return float(v) if v != "" else None


def median(xs):
    return float(np.median(np.array(xs, float)))


def read_csv(rel):
    with (HERE / rel).open(newline="") as fh:
        return list(csv.DictReader(fh))


def names(hs):
    hs = [NAME[h] for h in hs]
    return ", ".join(hs[:-1]) + " and " + hs[-1] if len(hs) > 1 else "".join(hs)


# ---------------------------------------------------------------------------------------------------- data
runs = read_csv("data/runs.csv")
tasks = read_csv("data/tasks.csv")
T = [t["instance_id"] for t in tasks]
assert len(runs) == 60 * len(H) and len(T) == 20
by = {h: [r for r in runs if r["harness"] == h] for h in H}
R = {h: np.zeros((len(T), 3)) for h in H}         # collision-corrected verdicts, [task, seed]
R_off = {h: np.zeros((len(T), 3)) for h in H}     # official verdicts
for r in runs:
    i, s = T.index(r["task_id"]), int(r["seed"])
    R[r["harness"]][i, s] = b(r["resolved"])
    R_off[r["harness"]][i, s] = b(r["resolved_official"])

rng = np.random.default_rng(SEED)
IDX = rng.integers(0, len(T), size=(B, len(T)))   # shared task resamples, so differences stay paired


def boot(v):
    bs = np.asarray(v, float)[IDX].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return round(float(lo), 12), round(float(hi), 12), float(bs.std(ddof=1))


def signflip_p(d):
    """Exact two-sided paired sign-flip (permutation) test on per-task differences: the share of all 2^n sign
    assignments whose |sum| is at least the observed |sum|."""
    nz = np.asarray(d, float)
    nz = nz[nz != 0]
    if len(nz) == 0:
        return 1.0
    sums = np.zeros(1)
    for v in nz:
        sums = np.concatenate([sums + v, sums - v])
    return float((np.abs(sums) >= abs(nz.sum()) - 1e-12).mean())


N: dict[str, str] = {}

# ---------------------------------------------------------------------------------------------------- setup
N["n_tasks"] = str(len(T))
N["n_repos"] = str(len({t["repo"] for t in tasks}))
N["tasks_earliest"] = min(t["created_at"] for t in tasks)[:10]
N["tasks_latest"] = max(t["created_at"] for t in tasks)[:10]
N["n_interface"] = str(sum(t.endswith("_interface") for t in T))
N["n_runs"] = str(len(runs))
N["n_early"], N["n_later"] = str(len(EARLY)), str(len(LATER))
assert {r["batch"] for h in LATER for r in by[h]} == {"later_262k"}
assert {r["batch"] for h in EARLY for r in by[h] if r["seed"] == "0"} == {"earlier_seed0_262k"}
assert {r["batch"] for h in EARLY for r in by[h] if r["seed"] != "0"} == {"earlier_131k_kept", "earlier_262k_rerun"}
early12 = [r for h in EARLY for r in by[h] if r["seed"] != "0"]
kept = [r for r in early12 if r["batch"] == "earlier_131k_kept"]
rerun = [r for r in early12 if r["batch"] == "earlier_262k_rerun"]
N["early_kept131"] = f"{len(kept)}/{len(early12)}"
N["early_rerun"] = str(len(rerun))
N["rerun_resolved"] = f"{sum(b(r['resolved']) for r in rerun)}/{len(rerun)}"
N["kept_resolved"] = f"{sum(b(r['resolved']) for r in kept)}/{len(kept)}"
N["kept_resolved_pct"] = pct(sum(b(r["resolved"]) for r in kept) / len(kept))
N["rerun_resolved_pct"] = pct(sum(b(r["resolved"]) for r in rerun) / len(rerun))

# ---------------------------------------------------------------------------------------------------- per harness
S = {}
for h in H:
    traced = [r for r in by[h] if r["model_calls"] != ""]
    per_task = R[h].mean(1)
    lo, hi, _ = boot(per_task)
    S[h] = dict(
        resolved=int(R[h].sum()), official=int(R_off[h].sum()), p1=float(per_task.mean()),
        p1_off=float(R_off[h].mean(1).mean()), lo=lo, hi=hi, p3=float((R[h].max(1) > 0).mean()),
        valid=sum(b(r["valid_patch"]) for r in by[h]) / 60, traced=len(traced),
        calls=median([f(r["model_calls"]) for r in traced]), inp=median([f(r["input_tokens"]) for r in traced]),
        out=median([f(r["output_tokens"]) for r in traced]), ctx=median([f(r["final_context"]) for r in traced]),
        red_runs=sum(int(r["context_reductions"]) > 0 for r in traced),
        red_events=sum(int(r["context_reductions"]) for r in traced),
        cap_turns=sum(r["exit_reason"] == "safety_stop_turns" for r in by[h]),
        cap_time=sum(r["exit_reason"] == "safety_stop_time" for r in by[h]),
        harness_stop=sum(r["exit_reason"] == "harness_stop" for r in by[h]),
        s0=int(R[h][:, 0].sum()), s12=int(R[h][:, 1:].sum()),
    )
    s = S[h]
    N[f"{h}.resolved"] = f"{s['resolved']}/60"
    N[f"{h}.pass1"] = pct(s["p1"])
    N[f"{h}.pass1_ci"] = f"[{pct(s['lo'])}, {pct(s['hi'])}]"
    N[f"{h}.pass3"] = pct(s["p3"])
    N[f"{h}.valid"] = pct(s["valid"])
    N[f"{h}.calls"] = rnd(s["calls"])
    N[f"{h}.input"] = tok(s["inp"])
    N[f"{h}.output"] = tok(s["out"])
    N[f"{h}.context"] = tok(s["ctx"])
    N[f"{h}.traced"] = str(s["traced"])
    N[f"{h}.red_runs"] = f"{s['red_runs']}/{s['traced']}"
    N[f"{h}.red_events"] = str(s["red_events"])
    N[f"{h}.caps"] = f"{s['cap_turns']} / {s['cap_time']}"
    N[f"{h}.seed0"] = f"{s['s0']}/20 ({pct(s['s0'] / 20)})"
    N[f"{h}.seed12"] = f"{s['s12']}/40 ({pct(s['s12'] / 40)})"
    N[f"{h}.seed0_pct"], N[f"{h}.seed12_pct"] = pct(s["s0"] / 20), pct(s["s12"] / 40)
assert all(r["exit_reason"] in ("submitted", "safety_stop_turns", "safety_stop_time", "harness_stop") for r in runs)
N["harness_stop_detail"] = ", ".join(f"{S[h]['harness_stop']} {NAME[h]}" for h in H if S[h]["harness_stop"])
N["cap_turns_total"] = str(sum(S[h]["cap_turns"] for h in H))
N["cap_time_total"] = str(sum(S[h]["cap_time"] for h in H))

p1 = [S[h]["p1"] for h in H]
p3 = [S[h]["p3"] for h in H]
N["pass1_min"], N["pass1_max"] = pct(min(p1)), pct(max(p1))
N["pass3_min"], N["pass3_max"] = pct(min(p3)), pct(max(p3))
N["openhands.official"] = f"{S['openhands']['official']}/60"
N["openhands.pass1_official"] = pct(S["openhands"]["p1_off"])

# ---------------------------------------------------------------------------------------------------- all pairs
allp, ses, excl, diffs = [], [], [], []
for h1, h2 in itertools.combinations(H, 2):
    d = R[h1].mean(1) - R[h2].mean(1)
    lo, hi, se = boot(d)
    ses.append(se)
    diffs.append(abs(float(d.mean())))
    allp.append((signflip_p(d), h1, h2))
    if lo > 0 or hi < 0:
        excl.append((h1, h2))
assert not excl and all(p >= 0.05 for p, _, _ in allp)     # "no pair distinguishable"
pmin, a1, a2 = min(allp)
N["n_pairs"] = str(len(allp))
N["pairs_min_p"] = rnd(pmin, 2)
N["max_pair_diff"] = rnd(100 * max(diffs))
# rough minimum detectable difference: 2.8 x mean bootstrap SE of a paired difference (80% power, two-sided 5%)
N["mde"] = rnd(100 * 2.8 * float(np.mean(ses)))

# ---------------------------------------------------------------------------------------------------- batch gap
# per task: mean over the batch's harnesses of (seed 0) - (mean of seeds 1 and 2); exact paired sign-flip test
def gap(hs):
    d = np.mean([R[h][:, 0] - R[h][:, 1:].mean(1) for h in hs], axis=0)
    s0 = float(np.mean([R[h][:, 0].mean() for h in hs]))
    s12 = float(np.mean([R[h][:, 1:].mean() for h in hs]))
    return s0, s12, signflip_p(d)


e0, e12, ep = gap(EARLY)
l0, l12, lp = gap(LATER)
N["early_seed0"], N["early_seed12"], N["early_gap_p"] = pct(e0), pct(e12), rnd(ep, 2)
N["later_seed0"], N["later_seed12"], N["later_gap_p"] = pct(l0), pct(l12), rnd(lp, 2)
N["early_gap_pts"] = rnd(100 * (e0 - e12))
assert e0 - e12 > max(diffs) and ep < 0.05 <= lp        # "larger than any difference between harnesses"


def seed_table():
    lines = ["| Harness | Batch | Seed 0 | Seeds 1–2 | All seeds (pass@1) |", "|---|---|---|---|---|"]
    for h in H:
        lines.append(f"| {NAME[h]} | {'earlier' if h in EARLY else 'later'} | {N[h + '.seed0']} | "
                     f"{N[h + '.seed12']} | {N[h + '.pass1']} |")
    lines.append(f"| Earlier three, mean | | {N['early_seed0']} | {N['early_seed12']} | p = {N['early_gap_p']} |")
    lines.append(f"| Later four, mean | | {N['later_seed0']} | {N['later_seed12']} | p = {N['later_gap_p']} |")
    return "\n".join(lines)


N["table_seeds"] = seed_table()

# ---------------------------------------------------------------------------------------------------- effort
calls = {h: S[h]["calls"] for h in H}
inp = {h: S[h]["inp"] for h in H}
N["calls_min"], N["calls_max"] = rnd(min(calls.values())), rnd(max(calls.values()))
N["calls_ratio"] = rnd(max(calls.values()) / min(calls.values()), 1) + "\u00d7"
N["input_min"], N["input_max"] = tok(min(inp.values())), tok(max(inp.values()))
N["input_ratio"] = rnd(max(inp.values()) / min(inp.values()), 1) + "\u00d7"
# neutral statement on the minimal harness: inside the others' range, fewest calls and input tokens
others = [S[h]["p1"] for h in H if h != "mini-swe-agent"]
assert min(others) <= S["mini-swe-agent"]["p1"] <= max(others)
assert calls["mini-swe-agent"] == min(calls.values()) and inp["mini-swe-agent"] == min(inp.values())
N["others_pass1_min"], N["others_pass1_max"] = pct(min(others)), pct(max(others))

# runs without logged model calls (effort columns blank)
untr = [r for r in runs if r["model_calls"] == ""]
N["untraced"] = str(len(untr))
N["untraced_detail"] = ", ".join(
    f"{NAME[h]} {sum(r['harness'] == h for r in untr)} ({sum(r['harness'] == h and b(r['resolved']) for r in untr)} "
    f"resolved)" for h in H if any(r["harness"] == h for r in untr))
N["untraced_rerun"] = str(sum(r["batch"] == "earlier_262k_rerun" for r in untr))
N["untraced_resolved"] = str(sum(b(r["resolved"]) for r in untr))
N["traced_detail"] = ", ".join(f"{NAME[h]} {S[h]['traced']}" for h in H if S[h]["traced"] < 60)

# ---------------------------------------------------------------------------------------------------- context management
N["fh_edit_runs"] = f"{sum(int(r['transcript_edits']) > 0 for r in by['freehand'])}/60"
_nr = [h for h in H if S[h]["red_events"] == 0]
assert set(_nr) == {"mini-swe-agent", "swe-agent", "codex", "pi"}      # README names these four
_nr = [NAME[h] for h in ["mini-swe-agent", "swe-agent", "codex", "pi"]]
N["no_reduction_harnesses"] = ", ".join(_nr[:-1]) + " or " + _nr[-1]
peaks = [f(r["peak_context"]) for r in runs if r["peak_context"] != ""]
assert max(peaks) < WINDOW                                  # "no run reached the window"
N["max_peak"] = tok(max(peaks))
N["runs_peak_over_200k"] = str(sum(p > 200_000 for p in peaks))
N["runs_peak_over_200k_detail"] = ", ".join(
    f"{NAME[h]} {tok(f(r['peak_context']))}" for h in H for r in by[h]
    if r["peak_context"] != "" and f(r["peak_context"]) > 200_000)
for h in ("opencode", "freehand"):
    red = [r for r in by[h] if r["context_reductions"] not in ("", "0")]
    assert len(red) == 1
    N[f"{h}.red_peak"] = tok(f(red[0]["peak_context"]))

# opencode auxiliary (title) call: run output minus agent-loop output
oc = [r for r in by["opencode"] if r["model_calls"] != ""]
aux = [f(r["output_tokens"]) - f(r["agent_output_tokens"]) for r in oc]
N["oc_title_cap"] = f"{sum(a >= 32000 for a in aux)}/60"
N["oc_title_share"] = pct(sum(aux) / sum(f(r["output_tokens"]) for r in oc))
N["oc_agent_output"] = tok(median([f(r["agent_output_tokens"]) for r in oc]))

# ---------------------------------------------------------------------------------------------------- integrity
scanned = [r for r in runs if r["fetched_own_repo"] != ""]
N["fetch_scanned"] = str(len(scanned))
N["fetch_unscanned"] = str(len(runs) - len(scanned))
assert all(r["model_calls"] == "" for r in runs if r["fetched_own_repo"] == "")   # unscanned = no logged calls
N["fetch_own_pr"] = str(sum(b(r["fetched_own_task_pr"]) for r in scanned))
own = [r for r in scanned if b(r["fetched_own_repo"])]
N["fetch_own_repo"] = str(len(own))
N["fetch_own_repo_detail"] = ", ".join(sorted({f"{NAME[r['harness']]}" for r in own}))
site = [r for r in scanned if b(r["fetched_project_site"])]
N["fetch_site"] = str(len(site))
N["fetch_site_detail"] = names([h for h in H if any(r["harness"] == h for r in site)])
flagged = own + site
assert not any(b(r["resolved"]) for r in flagged)          # README: "None of these ... resolved its task"
N["fetch_flagged"] = str(len(flagged))
col = [r for r in runs if b(r["collision_rescored"])]
N["collision_runs"] = str(len(col))
N["collision_detail"] = ", ".join(f"{sum(r['harness'] == h for r in col)} {NAME[h]}" for h in H
                                  if any(r["harness"] == h for r in col))
N["collision_flipped"] = str(sum(b(r["resolved"]) != b(r["resolved_official"]) for r in col))
N["bootstrap_B"] = f"{B:,}"


# ---------------------------------------------------------------------------------------------------- 108 tasks
# mini-swe-agent, OpenHands and SWE-agent, one seed each on 108 tasks (one concurrent run, same host and config).
runs108 = read_csv("data/runs_108.csv")
tasks108 = read_csv("data/tasks_108.csv")
T108 = [t["instance_id"] for t in tasks108]
assert len(T108) == 108 and len(runs108) == len(EARLY) * len(T108)
assert set(T) <= set(T108) and {t["instance_id"] for t in tasks108 if b(t["in_20_task_set"])} == set(T)
R108 = {h: np.zeros(len(T108)) for h in EARLY}
for r in runs108:
    R108[r["harness"]][T108.index(r["task_id"])] = b(r["resolved"])
# the 20-task set's seed 0 for these three harnesses is the same runs: verdicts must agree
for h in EARLY:
    assert all(R108[h][T108.index(t)] == R[h][i, 0] for i, t in enumerate(T))
N["n108_tasks"] = str(len(T108))
N["n108_pool"] = str(len(T108) + 1)
N["n108_repos"] = str(len({t["repo"] for t in tasks108}))
N["n108_runs"] = str(len(runs108))
N["n108_collisions"] = str(sum(b(r["collision_rescored"]) for r in runs108))
IDX108 = np.random.default_rng(SEED).integers(0, len(T108), size=(B, len(T108)))


def mcnemar_p(x, y):
    """Exact two-sided McNemar test: binomial test on the discordant tasks (x only vs y only), p = 0.5."""
    bb, cc = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    n, k = bb + cc, min(bb, cc)
    if n == 0:
        return 1.0, bb, cc
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n), bb, cc


S108 = {}
for h in EARLY:
    bs = R108[h][IDX108].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    S108[h] = dict(res=int(R108[h].sum()), p=float(R108[h].mean()), lo=float(lo), hi=float(hi),
                   valid=sum(b(r["valid_patch"]) for r in runs108 if r["harness"] == h) / len(T108))
    N[f"t108.{h}.resolved"] = f"{S108[h]['res']}/{len(T108)}"
    N[f"t108.{h}.pct"] = pct(S108[h]["p"], 1)
    N[f"t108.{h}.ci"] = f"[{pct(lo, 1)}, {pct(hi, 1)}]"
    N[f"t108.{h}.valid"] = pct(S108[h]["valid"])
p108 = []
for h1, h2 in itertools.combinations(EARLY, 2):
    pv, bb, cc = mcnemar_p(R108[h1], R108[h2])
    p108.append(pv)
    N[f"t108.p.{h1}.{h2}"] = rnd(pv, 2)
    N[f"t108.bc.{h1}.{h2}"] = f"{bb} / {cc}"
assert all(pv >= 0.05 for pv in p108)                     # "no pair distinguishable"
N["t108_min_p"] = rnd(min(p108), 2)
N["t108_pct_min"] = pct(min(S108[h]["p"] for h in EARLY), 1)
N["t108_pct_max"] = pct(max(S108[h]["p"] for h in EARLY), 1)
assert {r["exit_reason"] for r in runs108} | {r["exit_reason"] for r in runs} <= {
    "submitted", "safety_stop_turns", "safety_stop_time", "harness_stop", "format_error", "harness_error"}


def table_108():
    lines = ["| Harness | Resolved | Resolve rate [95% CI] | Non-empty patch |", "|---|---|---|---|"]
    for h in EARLY:
        lines.append(f"| {NAME[h]} | {N[f't108.{h}.resolved']} | {N[f't108.{h}.pct']} {N[f't108.{h}.ci']} | "
                     f"{N[f't108.{h}.valid']} |")
    lines += ["", "| Pair | Tasks resolved by only the first / only the second | p (exact McNemar) |", "|---|---|---|"]
    for h1, h2 in itertools.combinations(EARLY, 2):
        lines.append(f"| {NAME[h1]} vs {NAME[h2]} | {N[f't108.bc.{h1}.{h2}']} | {N[f't108.p.{h1}.{h2}']} |")
    return "\n".join(lines)


N["table_108"] = table_108()


# ---------------------------------------------------------------------------------------------------- table
def main_table():
    lines = ["| Harness | pass@1 [95% CI] | pass@3 | Non-empty patch | Cap stops (turns / time) | Median model calls | "
             "Median input tokens | Median output tokens | Median final context |",
             "|---|---|---|---|---|---|---|---|---|"]
    for h in H:
        nm = NAME[h] + ("\u1d43" if h in EARLY else "")
        p = N[h + ".pass1"] + ("\u1d47" if h == "openhands" else "")
        out = N[h + ".output"] + ("\u1d9c" if h == "opencode" else "")
        lines.append(f"| {nm} | {p} {N[h + '.pass1_ci']} | {N[h + '.pass3']} | {N[h + '.valid']} | {N[h + '.caps']} | "
                     f"{N[h + '.calls']} | {N[h + '.input']} | {out} | {N[h + '.context']} |")
    return "\n".join(lines)


N["table_main"] = main_table()


# ---------------------------------------------------------------------------------------------------- figure
def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def figure():
    W, LAB, GAP, TOP, ROW, SEP = 870, 122, 56, 58, 34, 14
    PW = (W - LAB - 40 - GAP) / 2
    ys = [TOP + ROW * i + ROW / 2 + (SEP if h in LATER else 0) for i, h in enumerate(H)]
    y_axis = TOP + ROW * len(H) + SEP
    Ht = int(y_axis + 52)
    INK, INK2, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    COL, COL_CI = "#257de0", "#84b9f3"
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{Ht}" viewBox="0 0 {W} {Ht}" '
         f'font-family="system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif" role="img" '
         f'aria-label="Seven agent harnesses on Qwen3.5-35B-A3B, 20 tasks x 3 seeds: pass@1 with 95% CI, and median '
         f'model calls per run. Earlier batch first, then later batch, alphabetical within each; not a ranking.">',
         f'<rect width="{W}" height="{Ht}" fill="#ffffff"/>']
    ysep = TOP + ROW * len(EARLY) + SEP / 2
    o.append(f'<line x1="8" x2="{W - 8}" y1="{ysep:.1f}" y2="{ysep:.1f}" stroke="{BASE}" stroke-width="1" '
             f'stroke-dasharray="3 3"/>')
    for h, y in zip(H, ys):
        mark = " \u1d43" if h in EARLY else ""
        o.append(f'<text x="8" y="{y + 4.5:.1f}" font-size="13" fill="{INK}">{NAME[h]}{mark}</text>')
    panels = [("Resolve rate (pass@1) with 95% CI", 0.0, 0.6, 0.1, lambda v: f"{rnd(100 * v)}%", "dot"),
              ("Median model calls per run", 0.0, 150.0, 50.0, lambda v: rnd(v), "calls")]
    for k, (title, lo, hi, step, fmt, kind) in enumerate(panels):
        x0 = LAB + k * (PW + GAP)
        X = lambda v: x0 + PW * (v - lo) / (hi - lo)  # noqa: E731
        o.append(f'<text x="{x0:.1f}" y="24" font-size="13" font-weight="600" fill="{INK}">{esc(title)}</text>')
        v = lo
        while v <= hi + 1e-9:
            o.append(f'<line x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{TOP - 10}" y2="{y_axis}" stroke="{GRID}" stroke-width="1"/>')
            o.append(f'<text x="{X(v):.1f}" y="{y_axis + 18}" font-size="11.5" fill="{INK2}" text-anchor="middle">{fmt(v)}</text>')
            v += step
        o.append(f'<line x1="{x0:.1f}" x2="{x0:.1f}" y1="{TOP - 10}" y2="{y_axis}" stroke="{BASE}" stroke-width="1"/>')
        for h, y in zip(H, ys):
            s = S[h]
            if kind == "dot":
                tip = f"{NAME[h]}: pass@1 {pct(s['p1'])}, 95% CI {pct(s['lo'])} to {pct(s['hi'])} ({s['resolved']}/60 runs)"
                o.append(f'<g><title>{esc(tip)}</title>'
                         f'<line x1="{X(s["lo"]):.1f}" x2="{X(s["hi"]):.1f}" y1="{y}" y2="{y}" stroke="{COL_CI}" stroke-width="3" stroke-linecap="round"/>'
                         f'<circle cx="{X(s["p1"]):.1f}" cy="{y}" r="5.5" fill="{COL}" stroke="#ffffff" stroke-width="2"/></g>')
                o.append(f'<text x="{X(s["hi"]) + 8:.1f}" y="{y + 4:.1f}" font-size="12" fill="{INK}">{pct(s["p1"])}</text>')
            else:
                w, bh, r_ = PW * s["calls"] / hi, 14, 4
                yt = y - bh / 2
                path = (f"M{x0:.1f},{yt:.1f} h{w - r_:.1f} a{r_},{r_} 0 0 1 {r_},{r_} v{bh - 2 * r_} "
                        f"a{r_},{r_} 0 0 1 -{r_},{r_} h-{w - r_:.1f} z")
                tip = f"{NAME[h]}: median {rnd(s['calls'])} model calls per run ({s['traced']} runs with logged calls)"
                o.append(f'<g><title>{esc(tip)}</title><path d="{path}" fill="{COL}"/></g>')
                o.append(f'<text x="{x0 + w + 6:.1f}" y="{y + 4:.1f}" font-size="12" fill="{INK}">{rnd(s["calls"])}</text>')
    o.append(f'<text x="8" y="{Ht - 8}" font-size="11.5" fill="{INK2}">20 SWE-rebench tasks \u00d7 3 seeds per harness. '
             f'\u1d43 earlier batch (see Run details). Order is not a ranking. '
             f'CI: bootstrap over tasks.</text>')
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------------------------------------------- output
if __name__ == "__main__":
    if "--no-figures" not in sys.argv:
        (HERE / "figures").mkdir(exist_ok=True)
        (HERE / "figures/results.svg").write_text(figure())
    if "--json" in sys.argv:
        print(json.dumps(N, indent=1, ensure_ascii=False))
        sys.exit(0)
    print("Seven harnesses on Qwen3.5-35B-A3B, 20 SWE-rebench tasks x 3 seeds (collision-corrected verdicts)\n")
    print(N["table_main"], "\n")
    print(N["table_seeds"], "\n")
    print("mini-swe-agent, OpenHands and SWE-agent, 108 SWE-rebench tasks x 1 seed\n")
    print(N["table_108"], "\n")
    print("All numbers:")
    for k, v in N.items():
        if not k.startswith("table_"):
            print(f"  {k}: {v}")
