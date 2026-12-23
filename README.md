# Seven coding-agent harnesses on an open-weights model: results on SWE-rebench (Qwen3.5-35B-A3B)

We ran seven publicly available coding-agent harnesses ([mini-swe-agent](https://github.com/SWE-agent/mini-swe-agent),
[OpenHands](https://github.com/OpenHands/software-agent-sdk), [SWE-agent](https://github.com/SWE-agent/SWE-agent),
[Codex CLI](https://github.com/openai/codex), [FreeHand](https://github.com/microsoft/FreeHand),
[opencode](https://github.com/anomalyco/opencode) and [pi](https://github.com/earendil-works/pi)) on one open-weights
model, Qwen3.5-35B-A3B, each with its default prompt and tools and the same model settings, limits and scorer. On
20 SWE-rebench tasks × 3 seeds, pass@1 ranged from 27% to 40% with no two harnesses
distinguishable, while median effort differed 1.9× in model calls and 3.4× in input tokens; on
108 tasks with one seed, mini-swe-agent, OpenHands and SWE-agent resolved 36.1%–42.6%,
again not distinguishable.

## Setup

| | |
|---|---|
| Model | [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) (35B total, about 3B active parameters), revision `2508b2437e382c605eb0fc52b83f5545960f6b4a`, thinking on |
| Serving | vLLM 0.35.0 on 2× H100; temperature 1.0, top_p 0.95, top_k 20; context window 262,144 tokens; native tool calling |
| Tasks | Test split of [SWE-rebench](https://arxiv.org/abs/2505.20411) ([`nebius/SWE-rebench-leaderboard`](https://huggingface.co/datasets/nebius/SWE-rebench-leaderboard)): all tasks created on or after 2026-03-01, at most 3 per repository, in a seeded random order of repositories (109 tasks). The 20 tasks are the first 20 in that order (one per repository, `data/tasks.csv`); the 108 are all but one whose reference patch fails in its own environment (`data/tasks_108.csv`) |
| Seeds | 3 runs per task and harness on the 20 tasks, 1 on the 108; no sampling seed set |
| Harness versions | mini-swe-agent 2.4.6; OpenHands software-agent-sdk commit 43376f1 with [OpenHands/benchmarks](https://github.com/OpenHands/benchmarks) commit 07f0e16; SWE-agent commit 3ea751c; Codex CLI 0.179.0; FreeHand 0.1.6; opencode 1.19.6; pi 1.10.0 |
| Stops | 250 model calls or 90 minutes per run |
| Scoring | SWE-rebench's evaluator ([`SWE-rebench/SWE-bench-fork`](https://github.com/SWE-rebench/SWE-bench-fork), commit e4907b7) with each task's Docker image; resolved = all hidden FAIL_TO_PASS and PASS_TO_PASS tests pass |

Each harness received the problem statement verbatim inside a SWE-bench-style instruction (mini-swe-agent, OpenHands
and SWE-agent: their own SWE-bench templates; the four CLI harnesses: one shared template).

Not comparable to the [SWE-rebench leaderboard](https://swe-rebench.com), which uses a different task window, scaffold
and protocol.

## Results (20 tasks × 3 seeds)

![pass@1 with 95% CI and median model calls for seven harnesses](figures/results.svg)

mini-swe-agent, OpenHands and SWE-agent ran in an earlier batch; per-seed numbers are in Run details. The order is not
a ranking.

| Harness | pass@1 [95% CI] | pass@3 | Non-empty patch | Cap stops (turns / time) | Median model calls | Median input tokens | Median output tokens | Median final context |
|---|---|---|---|---|---|---|---|---|
| mini-swe-agentᵃ | 28% [15%, 43%] | 50% | 98% | 1 / 0 | 75 | 2.3M | 19k | 57k |
| OpenHandsᵃ | 33%ᵇ [15%, 53%] | 40% | 98% | 2 / 0 | 104 | 5.6M | 24k | 74k |
| SWE-agentᵃ | 40% [22%, 58%] | 55% | 97% | 1 / 0 | 134 | 7.7M | 27k | 96k |
| Codex CLI | 33% [17%, 50%] | 50% | 100% | 7 / 0 | 131 | 6.2M | 29k | 85k |
| FreeHand | 33% [18%, 50%] | 55% | 100% | 6 / 3 | 141 | 7.7M | 41k | 99k |
| opencode | 27% [13%, 40%] | 50% | 100% | 2 / 0 | 115 | 5.7M | 50kᶜ | 86k |
| pi | 32% [17%, 48%] | 50% | 100% | 2 / 2 | 112 | 4.9M | 26k | 82k |

- **pass@1**: mean over tasks of the share of seeds that resolved the task; 95% CI by percentile bootstrap over tasks
  (100,000 resamples). **pass@3**: share of tasks resolved in at least one seed.
- **Cap stops**: runs stopped by the call or time limit. **Model calls** include auxiliary calls. **Input tokens** sum
  prompt tokens over calls; **output tokens** include reasoning; **final context** is the last call's size.

ᵃ Earlier batch; see Run details.

ᵇ Official 18/60 (30%). 3 runs (2 OpenHands, 1 opencode) created a file at a path the hidden test patch adds, so the test patch could not apply; re-scored without that file for every harness, 2 changed.

ᶜ Includes opencode's title-generation call; agent loop alone: median 26k.

## 108 tasks, one seed (mini-swe-agent, OpenHands, SWE-agent)

The three harnesses ran concurrently on the same host and configuration. The 20 tasks above are a subset of
these 108; on them, these runs are seed 0 of the same harnesses above.

| Harness | Resolved | Resolve rate [95% CI] | Non-empty patch |
|---|---|---|---|
| mini-swe-agent | 46/108 | 42.6% [33.3%, 51.9%] | 98% |
| OpenHands | 39/108 | 36.1% [26.9%, 45.4%] | 93% |
| SWE-agent | 42/108 | 38.9% [29.6%, 48.1%] | 91% |

| Pair | Tasks resolved by only the first / only the second | p (exact McNemar) |
|---|---|---|
| mini-swe-agent vs OpenHands | 19 / 12 | 0.28 |
| mini-swe-agent vs SWE-agent | 17 / 13 | 0.58 |
| OpenHands vs SWE-agent | 11 / 14 | 0.69 |

95% CI: percentile bootstrap over tasks (100,000 resamples); test-file collisions in this set:
0.

## Key observations

1. **Resolve rates were not distinguishable.** pass@1 ranged from 27% to 40%; no pair differed
   significantly (exact paired sign-flip test, 21 pairs, smallest p = 0.12), and with
   20 tasks only differences of about 19 points or more would be detectable with 80% power. On
   108 tasks, the three harnesses were also not distinguishable (smallest p = 0.28).
2. **Effort varied.** Median model calls per run ranged from 75 to 141 (1.9×) and
   median input tokens from 2.3M to 7.7M (3.4×).
3. **Outcomes varied across seeds.** pass@3 was 40%–55%, against pass@1 of
   27%–40%.

## Data and reproduction

- `data/runs.csv` (420 runs) and `data/tasks.csv`: the 20-task results.
- `data/runs_108.csv` (324 runs) and `data/tasks_108.csv`: the 108-task results.
- Columns follow the tables above; `batch` and `host` label the runs described in Run details; blank effort cells are
  runs without logged calls. `exit_reason`: `submitted`; `safety_stop_turns` / `safety_stop_time` (call or time cap);
  `harness_stop` (ended by the harness, e.g. repeated command timeouts); `format_error` (repeated malformed replies);
  `harness_error` (any other harness exit).
- `python3 analysis.py` (Python ≥ 3.9 and numpy) prints every number in this README and redraws `figures/results.svg`.

<details>
<summary>Run details</summary>

**Batches.** mini-swe-agent, OpenHands and SWE-agent ran in an earlier batch on one host; the other four ran together
later on another (same vLLM version, flags and weights). In the earlier batch, seed 0 is the 108-task run.
Seeds 1–2 came from a run with a 131k context window: the 103/120 runs that never reached 131k were kept and
the 17 that did were re-run at 262k (re-runs resolved 2/17, kept runs 33/103).

| Harness | Batch | Seed 0 | Seeds 1–2 | All seeds (pass@1) |
|---|---|---|---|---|
| mini-swe-agent | earlier | 9/20 (45%) | 8/40 (20%) | 28% |
| OpenHands | earlier | 7/20 (35%) | 13/40 (33%) | 33% |
| SWE-agent | earlier | 10/20 (50%) | 14/40 (35%) | 40% |
| Codex CLI | later | 6/20 (30%) | 14/40 (35%) | 33% |
| FreeHand | later | 6/20 (30%) | 14/40 (35%) | 33% |
| opencode | later | 6/20 (30%) | 10/40 (25%) | 27% |
| pi | later | 5/20 (25%) | 14/40 (35%) | 32% |
| Earlier three, mean | | 43% | 29% | p = 0.01 |
| Later four, mean | | 29% | 32% | p = 0.55 |

p: exact two-sided paired sign-flip test over tasks, seed 0 minus the mean of seeds 1–2, averaged over the batch's
harnesses.

**Changes from defaults.**
- OpenHands: 1 critic-guided run and 1 retry per task (default 3 critic runs); runner patched to use each task's own
  Docker image (the upstream image-name lookup fails on mixed-case task IDs).
- Cost limits off: mini-swe-agent, SWE-agent, FreeHand.
- Each harness's turn or step limit set to 250; Codex CLI has none, so the logging proxy refused its 251st call.
- Context window set to 262,144 where the harness takes one: SWE-agent, Codex CLI, FreeHand, opencode, pi.
- Output limit 32,000 tokens per call: opencode (no default for a custom model), pi (default 16,384).
- Codex CLI: web search, sub-agents and tools that need services we did not run (apps, plugins, image generation,
  goals, user-input requests, model-catalog lookup, tool suggestions) off.
- mini-swe-agent: image-pull timeout 30 min. Configs: mini-swe-agent `swebench.yaml`, SWE-agent `config/default.yaml`.

**Runners.** mini-swe-agent `mini-extra swebench`; SWE-agent `sweagent run-batch`; OpenHands its benchmarks SWE-bench
runner; Codex CLI, opencode and pi through [Harbor](https://github.com/harbor-framework/harbor)'s built-in agents
(commit 36742e1); FreeHand (`freehand -p`) through our own Harbor adapter. Codex CLI used the Responses API, the others
Chat Completions; every call went through a logging proxy.

**Internet.** Sandboxes had internet access. Of the 406 runs with logged calls, 0 fetched
their task's pull request; 2 fetched an older issue or pull request from the task's repository and
2 a data file from the project's site, none of which resolved its task.

**Runs without logged calls.** 14 runs are scored but have no logged model calls:
mini-swe-agent 4 (2 resolved), OpenHands 1 (0 resolved), SWE-agent 9 (2 resolved). Effort medians exclude them; 11 of them are 262k re-runs.

**Wall-clock time** is not compared, because the hosts differed.

</details>
