"""Per-category breakdown of the stored experiment results. No model calls, no
keys: it only re-reads the result JSON files, so it runs anywhere in a second.

The headline numbers in docs/EXPERIMENTS.md are averages over all tasks. An
average hides where a router wins and where it loses, so this script splits
every result by task category (easy / medium / hard / schema) and asks three
questions:

  1. Experiment 1: where does the "59% cheaper" come from, and what happens to
     latency in each category?
  2. Experiment 4: in which category does the router lose to calling one cheap
     strong cloud directly, and which tier is the money going to?
  3. Experiment 7: how does the keyword classifier the live gateway uses compare
     with the gold label "the edge tier is good enough", on the same 48 prompts
     the trained predictor was scored on?

    PYTHONPATH=src python benchmarks/analyze_by_category.py
"""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "src"))

from router.classifier import HeuristicClassifier  # noqa: E402
from router.types import CompletionRequest  # noqa: E402

# Task ids in tasks.jsonl start with the category letter.
CATEGORY = {"e": "easy", "m": "medium", "h": "hard", "s": "schema"}
ORDER = ("easy", "medium", "hard", "schema")
# Equivalent hosted price per 1K tokens used by run_bench.py for the local tiers.
PRICE_EXP1 = {"edge": 0.0001, "mid": 0.0006, "frontier": 0.01}


def _walk(row: dict, chain: list[str], threshold: float, cost_of) -> tuple[str, float, float, float]:
    """The benchmark's router: walk the chain, stop at the first tier whose
    JUDGE score clears the threshold. Returns (tier, score, cost, latency_ms)."""
    cost = latency = 0.0
    for name in chain:
        cell = row[name]
        cost += cost_of(name, cell)
        latency += cell["latency_ms"]
        if cell["score"] >= threshold:
            return name, cell["score"], cost, latency
    return chain[-1], row[chain[-1]]["score"], cost, latency


def experiment_1() -> None:
    data = json.loads((HERE / "results.json").read_text())
    matrix, tiers = data["matrix"], data["tiers"]
    cost_of = lambda name, cell: cell["tokens"] / 1000 * PRICE_EXP1[name]  # noqa: E731

    print("EXPERIMENT 1  local ladder, judged by the frontier model itself, router at threshold 0.6")
    print(f"{'category':<9}{'n':>3}  {'answered by':<24}{'quality':>8}{'router $':>11}{'frontier $':>12}{'saved':>7}{'router s':>10}{'frontier s':>12}")
    total_r = total_f = 0.0
    for cat in ORDER:
        ids = [t for t in matrix if CATEGORY[t[0]] == cat]
        runs = [_walk(matrix[t], tiers, 0.6, cost_of) for t in ids]
        mix: dict[str, int] = defaultdict(int)
        for tier, *_ in runs:
            mix[tier] += 1
        router_cost = sum(r[2] for r in runs)
        frontier_cost = sum(cost_of("frontier", matrix[t]["frontier"]) for t in ids)
        total_r += router_cost
        total_f += frontier_cost
        print(f"{cat:<9}{len(ids):>3}  {str(dict(mix)):<24}{st.mean(r[1] for r in runs):>8.2f}"
              f"{router_cost:>11.5f}{frontier_cost:>12.5f}{1 - router_cost / frontier_cost:>7.0%}"
              f"{st.mean(r[3] for r in runs) / 1000:>10.1f}{st.mean(matrix[t]['frontier']['latency_ms'] for t in ids) / 1000:>12.1f}")
    print(f"{'all':<9}{len(matrix):>3}  {'':<24}{'':>8}{total_r:>11.5f}{total_f:>12.5f}{1 - total_r / total_f:>7.0%}")
    print()
    print("tier quality by category (self-judged):")
    for cat in ORDER:
        ids = [t for t in matrix if CATEGORY[t[0]] == cat]
        print(f"  {cat:<8}" + "  ".join(f"{n}={st.mean(matrix[t][n]['score'] for t in ids):.2f}" for n in tiers))


def experiment_4() -> None:
    data = json.loads((HERE / "results_hosted.json").read_text())
    matrix, chain = data["matrix"], data["select_chain"]
    cost_of = lambda name, cell: cell["cost"]  # noqa: E731
    best = data["best_value_cloud"]

    print("EXPERIMENT 4  local tiers plus three clouds, judged by an independent model")
    print(f"router-select chain: {' -> '.join(chain)}, threshold 0.9.  Compared with calling {best} alone.")
    print(f"{'category':<9}{'n':>3}  {'answered by':<34}{'router q':>9}{'router $':>10}{'router s':>10}{'cloud q':>9}{'cloud $':>9}{'cloud s':>9}")
    for cat in ORDER:
        ids = [t for t in matrix if CATEGORY[t[0]] == cat]
        runs = [_walk(matrix[t], chain, 0.9, cost_of) for t in ids]
        mix: dict[str, int] = defaultdict(int)
        for tier, *_ in runs:
            mix[tier.replace("cloud:", "")] += 1
        print(f"{cat:<9}{len(ids):>3}  {str(dict(mix)):<34}{st.mean(r[1] for r in runs):>9.2f}"
              f"{sum(r[2] for r in runs):>10.4f}{st.mean(r[3] for r in runs) / 1000:>10.1f}"
              f"{st.mean(matrix[t][best]['score'] for t in ids):>9.2f}{sum(matrix[t][best]['cost'] for t in ids):>9.4f}"
              f"{st.mean(matrix[t][best]['latency_ms'] for t in ids) / 1000:>9.1f}")
    print()
    print("tier quality / cost for the whole category (gold-judged):")
    for cat in ORDER:
        ids = [t for t in matrix if CATEGORY[t[0]] == cat]
        print(f"  {cat:<8}" + "  ".join(
            f"{n.replace('cloud:', '')}={st.mean(matrix[t][n]['score'] for t in ids):.2f}/${sum(matrix[t][n]['cost'] for t in ids):.4f}"
            for n in data["tiers"]))


def experiment_7() -> None:
    labels = json.loads((HERE / "results_predictor_labels.json").read_text())
    stored = json.loads((HERE / "results_predictor.json").read_text())
    clf = HeuristicClassifier()
    predicted = [clf.classify(CompletionRequest(prompt=r["prompt"])).value for r in labels]

    print("EXPERIMENT 7  the live keyword classifier against the gold label 'edge is good enough'")
    print(f"{'predicted':<10}{'n':>4}{'edge ok':>9}{'edge not ok':>13}{'edge score':>12}{'cloud score':>13}")
    for d in ("easy", "medium", "hard"):
        rows = [r for r, p in zip(labels, predicted) if p == d]
        ok = sum(r["edge_ok"] for r in rows)
        print(f"{d:<10}{len(rows):>4}{ok:>9}{len(rows) - ok:>13}"
              f"{st.mean(r['edge_score'] for r in rows):>12.2f}{st.mean(r['cloud_score'] for r in rows):>13.2f}")

    def route_once(to_edge) -> tuple[float, float]:
        scores = [r["edge_score"] if e else r["cloud_score"] for r, e in zip(labels, to_edge)]
        cost = sum(r["edge_cost"] if e else r["cloud_cost"] for r, e in zip(labels, to_edge))
        return round(st.mean(scores), 3), round(cost, 6)

    easy_rule = [p == "easy" for p in predicted]
    accuracy = sum(e == bool(r["edge_ok"]) for r, e in zip(labels, easy_rule)) / len(labels)
    majority = max(sum(r["edge_ok"] for r in labels), len(labels) - sum(r["edge_ok"] for r in labels)) / len(labels)
    print()
    print(f"accuracy at predicting 'edge is good enough':  keyword rule {accuracy:.0%}   "
          f"trained LR {stored['acc_lr']:.0%}   trained k-NN {stored['acc_knn']:.0%}   majority baseline {majority:.0%}")
    q, c = route_once(easy_rule)
    print(f"route once with the keyword rule (easy -> edge, else cloud): quality {q}, cost ${c}")
    for name in ("cloud-only", "cascade (pays edge then escalates)", "oracle (route-once perfect)", "predictive-LR@0.6"):
        s = stored["strategies"][name]
        print(f"  stored {name:<36} quality {s['quality']}, cost ${s['cost']}")
    print()
    print("prompts the keyword rule calls easy that the edge model fails:")
    for r, p in zip(labels, predicted):
        if p == "easy" and not r["edge_ok"]:
            print(f"  edge {r['edge_score']:.2f}  cloud {r['cloud_score']:.2f}  {r['prompt'][:72]}")


if __name__ == "__main__":
    for section in (experiment_1, experiment_4, experiment_7):
        section()
        print("\n" + "-" * 110 + "\n")
