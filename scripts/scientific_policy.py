"""Audit and compare frozen policy scores without invoking a ranker or selector model."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

from scripts.scientific_dataset import GLOBAL, PROCESSED, ROOT, sha
from src.integration import m5_selector as selector
from src.integration.global_policy import KS, compile_policy, select

OUT = GLOBAL / "scientific_evaluation"
BUDGETS = (5, 10, 20, 30, 50, 100)
COHORTS = (("0–50", 0, 50), ("51–100", 51, 100), ("101–256", 101, 256),
           ("257–512", 257, 512), ("513–1024", 513, 1024), ("1025–2048", 1025, 2048))
SEED, REPS = 42, 500
HEAD, TOKEN, BLOCK = selector.HEAD_MACS, selector.TOKEN_MACS, 32
DENOMINATORS = np.array([50, 50*16, HEAD+50*TOKEN])
RESOURCES = ("read_tokens", "model_tokens", "linear_macs", "logical_bytes", "summary_rows", "normalized_cost")
QUALITY = ("auc", "gauc", "logloss")
FULL = "recent_2048"


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def metadata(path):
    return json.loads(path.read_text())


def require_scores(scores):
    assert np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all()


def log_losses(y, scores):
    p = np.clip(scores.astype(float), np.finfo(float).eps, 1-np.finfo(float).eps)
    return -(y*np.log(p)+(1-y)*np.log1p(-p))


@dataclass
class Policy:
    family: str
    source: str
    scores: np.ndarray
    resources: dict
    actions: np.ndarray | None
    scope: str = "same_snapshot_offline_replay"

    def means(self, mask):
        return {
            key: float(np.mean(val[mask])) if isinstance(val, np.ndarray) else
            float(val) if val is not None and mask.all() else np.nan
            for key, val in self.resources.items()
        }


def resource_rows(read_tokens, model_tokens, summary_rows):
    mac = HEAD + TOKEN*np.maximum(model_tokens, 1)
    payload = 16*read_tokens + 48*summary_rows
    cost = (read_tokens/DENOMINATORS[0] + payload/DENOMINATORS[1] + mac/DENOMINATORS[2])/3
    return dict(zip(RESOURCES, (read_tokens, model_tokens, mac, payload, summary_rows, cost)))


def matched_resources(resources):
    return (resources["read_tokens"] / 50 + resources["logical_bytes"] / 800
            + resources["linear_macs"] / DENOMINATORS[2]) / 3


class PairedBootstrap:
    """Same cluster multiplicities across policies, exact tie handling for weighted AUC."""
    def __init__(self, y, users):
        self.y = y.astype(int)
        self.users, self.groups = np.unique(users, return_inverse=True)
        self.counts = np.bincount(self.groups)
        order = np.argsort(self.groups, kind="stable")
        self.user_rows = np.split(order, np.cumsum(self.counts)[:-1])
        rng = np.random.default_rng(SEED)
        draws = rng.multinomial(len(self.users), np.full(len(self.users), 1/len(self.users)), size=REPS)
        self.draws = np.vstack([np.ones(len(self.users), dtype=int), draws])
        self.group_pos = np.bincount(self.groups, weights=self.y)
        self.eligible = (self.group_pos > 0) & (self.group_pos < self.counts)

    def measure(self, scores):
        order = np.argsort(scores, kind="stable")
        starts = np.r_[0, np.flatnonzero(np.diff(scores[order]))+1]
        sorted_y = self.y[order]
        auc = []
        for draw in np.array_split(self.draws, 10):
            weights = draw[:, self.groups[order]]
            positives = np.add.reduceat(weights*sorted_y, starts, axis=1)
            negatives = np.add.reduceat(weights*(1-sorted_y), starts, axis=1)
            pairs = positives.sum(1)*negatives.sum(1)
            assert (pairs > 0).all()
            auc.extend(np.sum(positives*(np.cumsum(negatives, axis=1)-0.5*negatives), axis=1)/pairs)
        user_auc = user_aucs(scores, self.y, self.user_rows, self.eligible, self.group_pos)
        weights = self.counts*self.eligible
        denominator = self.draws @ weights
        gauc = (self.draws @ (weights*user_auc))/denominator
        loss = self.draws @ np.bincount(self.groups, weights=log_losses(self.y, scores))
        return np.column_stack([auc, gauc, loss/(self.draws @ self.counts)])


def user_aucs(scores, y, groups, eligible, positives):
    values = np.zeros(len(groups))
    for index in np.flatnonzero(eligible):
        ids, pos = groups[index], positives[index]
        ranks = rankdata(scores[ids], method="average")
        values[index] = (ranks[y[ids] == 1].sum()-pos*(pos+1)/2)/(pos*(len(ids)-pos))
    return values


def point_measures(y, users, scores):
    u, groups, counts = np.unique(users, return_inverse=True, return_counts=True)
    pos = np.bincount(groups, weights=y)
    eligible = (pos > 0) & (pos < counts)
    ordered = np.split(np.argsort(groups, kind="stable"), np.cumsum(counts)[:-1])
    grouped = user_aucs(scores, y, ordered, eligible, pos)
    return {
        "auc": roc_auc_score(y, scores) if np.unique(y).size == 2 else np.nan,
        "gauc": np.average(grouped[eligible], weights=counts[eligible]) if eligible.any() else np.nan,
        "logloss": log_losses(y, scores).mean(),
    }


def intervals(draws, reference):
    diff = draws - reference
    return {name: float(val) for i, metric in enumerate(QUALITY) for name, val in
            zip((f"delta_{metric}", f"delta_{metric}_lo95", f"delta_{metric}_hi95"),
                [diff[0, i], *np.quantile(diff[1:, i], [.025, .975])])}


def verify_split(name, ids, y, u, n):
    split = pd.read_parquet(PROCESSED / f"{name}.parquet", columns=["eval_idx"])
    assert split.eval_idx.is_unique and set(ids) == set(split.eval_idx) and len(ids) == len(split)
    events = pd.read_parquet(PROCESSED / "evaluation_events.parquet",
                             columns=["evaluation_id", "user_id", "long_view"]).set_index("evaluation_id")
    events = events.loc[ids]
    assert np.array_equal(y, events.long_view) and np.array_equal(u, events.user_id)
    histories = pd.read_parquet(PROCESSED / "phase7/history_KFull.parquet",
                                columns=["evaluation_id", "history_len"]).set_index("evaluation_id")
    assert np.array_equal(n, histories.loc[ids, "history_len"])


def load_caches():
    m5 = ROOT/"reports/m5_release_v1"
    m6 = ROOT/"reports/m6_cache_v1"
    m4 = ROOT/"reports/m4_research_v3"
    cal = metadata(GLOBAL/"calibration.json")
    contract = metadata(m6/"contract.json")
    summary = metadata(m5/"summary.json")
    selected = metadata(m4/"summary.json")["selected_on_validation"]
    files = {"checkpoint": m4/f"{selected}.pt", "m5_predictions": m5/"predictions.npz"}
    checked = {label: sha(path) for label, path in files.items()}
    assert cal["checkpoint_sha256"] == summary["checkpoint_sha256"] == contract["checkpoint"] == checked["checkpoint"]
    assert cal["snapshot_id"] == summary["snapshot_id"] == contract["snapshot"]
    assert checked["m5_predictions"] == contract["test_predictions_sha256"]
    assert tuple(summary["actions"]) == selector.ACTION_NAMES
    contract_paths = {"video_vocab.parquet", "phase7/history_KFull.parquet",
                      "validation.parquet", "test.parquet", "evaluation_events.parquet"}
    found = set()
    for original, digest in contract["input_hashes"].items():
        relative = original.split("/data/processed/", 1)[-1]
        assert relative in contract_paths and sha(PROCESSED/relative) == digest
        checked[f"processed/{relative}"] = digest
        found.add(relative)
    assert found == contract_paths and cal["vocab_sha256"] == checked["processed/video_vocab.parquet"]

    test = read(files["m5_predictions"])
    ids, y, users = (test[k] for k in ("evaluation_ids", "labels", "users"))
    feature_test = read(m6/"test_features.npz")
    assert np.array_equal(ids, feature_test["ids"])
    n = feature_test["N"].astype(int)
    verify_split("test", ids, y, users, n)
    assert test["action_predictions"].shape == (len(ids), len(selector.ACTIONS))
    require_scores(test["action_predictions"])

    val = read(m6/"validation_features.npz")
    verify_split("validation", val["ids"], val["labels"], val["users"], val["N"])
    cache_names = tuple(name for (mode, k), name in zip(selector.ACTIONS, selector.ACTION_NAMES) if k in KS)
    assert tuple(contract["actions"]) == cache_names
    grouped = np.unique(val["users"])
    np.random.default_rng(SEED).shuffle(grouped)
    fit = np.isin(val["users"], grouped[:max(1, int(.65*len(grouped)))])
    scans = []
    for action in cache_names:
        file = m6/f"val_{action}.npz"
        rows = read(file)
        assert np.array_equal(rows["ids"], val["ids"]) and rows["pred"].shape == val["ids"].shape
        require_scores(rows["pred"])
        scans.append(rows["pred"])
        checked[f"validation/{action}"] = sha(file)
    val["P"] = np.column_stack(scans)
    assert int(fit.sum()) == cal["fit_requests"]
    for row in cal["rows"]:
        k = row["k"]
        effective = np.minimum(val["N"][fit], k)
        bce = selector.loss_matrix(val["labels"][fit], val["P"][fit])[:, cache_names.index(f"recent_{k}")]
        assert np.allclose([effective.mean(), bce.mean(), (HEAD+TOKEN*np.maximum(effective, 1)).mean()],
                           [row["mean_tokens"], row["mean_bce"], row["mean_macs"]])
    for p in [m6/"test_features.npz", m6/"validation_features.npz", m4/"int8.npz",
              ROOT/"reports/m6_selector_v1/selected_actions.npz"]:
        checked[p.parent.name+"/"+p.name] = sha(p)
    return cal, test, n, val, fit, cache_names, checked


def grid_policy(test, n, action, family=None):
    mode, k = action.split("_")
    eff = np.minimum(n, int(k))
    rows = (n+BLOCK-1)//BLOCK if mode == "semantic" else np.zeros_like(n)
    return Policy(family or ("Fixed recent-K" if mode == "recent" else "Target-aware semantic"),
                  "M5 test action cache", test["action_predictions"][:, selector.ACTION_NAMES.index(action)],
                  resource_rows(eff, eff, rows), np.full(len(n), action))


def mixture(test, n, a, b, prob, family, source):
    plan = {"k_a": a, "k_b": b, "prob_b": prob}
    ks = np.asarray([select(plan, str(int(key))) for key in test["evaluation_ids"]])
    actions = np.asarray([f"recent_{k}" for k in ks])
    columns = np.array([selector.ACTION_NAMES.index(act) for act in actions])
    eff = np.minimum(n, ks)
    return Policy(family, source, test["action_predictions"][np.arange(len(n)), columns],
                  resource_rows(eff, eff, np.zeros_like(n)), actions)


def validation_means(val, mask, names):
    y, n, pred = val["labels"][mask], val["N"][mask], val["P"][mask]
    ks = list(KS)
    cols = [names.index(f"recent_{k}") for k in ks]
    n = np.minimum(n[:, None], ks)
    costs = resource_rows(n, n, np.zeros_like(n))
    data = {k: v.mean(0) for k, v in costs.items()}
    data["bce"] = np.array([log_losses(y, pred[:, i]).mean() for i in cols])
    return pd.DataFrame(data, index=ks)


def common_budget_mix(v, axis, budget):
    """Minimize expected validation BCE across fixed points and feasible line intersections."""
    candidates = [(r.bce, r[axis], k, k, 0.) for k, r in v.iterrows() if r[axis] <= budget+1e-10]
    for a, b in combinations(v.index, 2):
        lo, hi = v.loc[a], v.loc[b]
        if lo[axis] < budget < hi[axis]:
            p = (budget-lo[axis])/(hi[axis]-lo[axis])
            candidates.append(((1-p)*lo.bce+p*hi.bce, budget, a, b, p))
    return min(candidates) if candidates else None


def choose_match(policies, test, n, val_summary, v, compiled):
    matched = []
    for axis in ("read_tokens", "normalized_cost"):
        targets = BUDGETS if axis == "read_tokens" else [b/50 for b in BUDGETS]
        for target in targets:
            mix = common_budget_mix(v, axis, target)
            assert mix is not None
            bce, cost, a, b, p = mix
            key = f"matched_context_free_{axis}_{target:g}"
            policies[key] = mixture(test, n, a, b, p, "Context-free matched mixture", "M6 validation holdout BCE")
            options = [("Context-free optimized mixture", key, bce, cost, a, b, p)]
            feasible = v.loc[v[axis] <= target+1e-10]
            if not feasible.empty:
                k = feasible.sort_values(["bce", axis]).index[0]
                options.append(("Best feasible fixed recent-K", f"recent_{k}", v.loc[k, "bce"],
                                v.loc[k, axis], k, k, 0.))
            global_options = []
            for profile, frozen in compiled.items():
                i, j, w = (frozen[k] for k in ("k_a", "k_b", "prob_b"))
                means = v.loc[i]*(1-w)+v.loc[j]*w
                if means[axis] <= target+1e-10:
                    global_options.append((means.bce, means[axis], profile, i, j, w))
            if global_options:
                g_bce, g_cost, profile, i, j, w = min(global_options)
                options.append(("Feasible published Global plan", f"global_{profile}", g_bce, g_cost, i, j, w))

            # Candidate pool consists only of the previously frozen M6 choices.
            learned = val_summary.loc[val_summary.method.ne("global")].copy()
            learned["validation_axis"] = learned.mean_k if axis == "read_tokens" else (
                learned.mean_k/50 + learned.mean_bytes/800 + learned.mean_macs/DENOMINATORS[2]
            )/3
            learned = learned.loc[learned.validation_axis <= target+1e-10]
            if not learned.empty:
                r = learned.sort_values(["logloss", "validation_axis", "method", "profile"]).iloc[0]
                options.append(("Feasible context-aware selector", f"m6_{r.method}__{r.profile}",
                                r.logloss, r.validation_axis, np.nan, np.nan, np.nan))
            else:
                options.append(("Feasible context-aware selector", None, np.nan, np.nan, np.nan, np.nan, np.nan))

            if axis == "read_tokens":
                frozen = compiled[f"budget_{target}"]
                i, j, w = (frozen[k] for k in ("k_a", "k_b", "prob_b"))
                means = v.loc[i]*(1-w)+v.loc[j]*w
                options.append(("Published Global nominal target", f"global_budget_{target}",
                                means.bce, means[axis], i, j, w))
            for category, policy, expected_bce, expected_cost, i, j, w in options:
                validation_tokens = validation_cost = np.nan
                if policy and category == "Feasible context-aware selector":
                    validation_tokens = r.mean_k
                    validation_cost = (r.mean_k/50 + r.mean_bytes/800 + r.mean_macs/DENOMINATORS[2])/3
                elif policy is not None:
                    means = v.loc[i]*(1-w)+v.loc[j]*w
                    validation_tokens, validation_cost = means.read_tokens, means.normalized_cost
                matched.append({
                    "constraint": axis, "target": target, "family_comparator": category, "policy": policy,
                    "validation_bce": expected_bce, "validation_expected_resource": expected_cost,
                    "validation_expected_read_tokens": validation_tokens,
                    "validation_expected_normalized_cost": validation_cost,
                    "validation_feasible": bool(expected_cost <= target+1e-10),
                    "k_a": i, "k_b": j, "probability_b": w, "context_free_reference": key,
                })
    return pd.DataFrame(matched)


def pareto(data, x, y, maximize=True):
    values = data[[x, y]].to_numpy(copy=True, dtype=float)
    if maximize:
        values[:, 1] *= -1
    no_worse = (values[:, None] <= values[None, :]).all(axis=2)
    strictly_better = (values[:, None] < values[None, :]).any(axis=2)
    is_valid = np.isfinite(values).all(1)
    return is_valid & ~(no_worse & strictly_better).any(axis=0)


def benchmarks_frontier():
    columns = []
    windows = pd.read_csv(GLOBAL/"execution_integrity/trial_windows.csv")
    keys = ["environment", "workers", "profile"]
    uncertainty = (windows.loc[windows.disposition.eq("retained_overlap_uncertain")]
                   .groupby(keys).size().rename("timing_uncertain_repeats"))
    for suite in ("docker_benchmark", "cloud_sensitivity"):
        comp = pd.read_csv(GLOBAL/suite/"comparison.csv")
        if suite == "cloud_sensitivity":
            comp = comp.join(uncertainty, on=keys)
            comp["timing_uncertain_repeats"] = comp.timing_uncertain_repeats.fillna(0).astype(int)
        else:
            comp["timing_uncertain_repeats"] = 0
        for _, group in comp.groupby(["environment", "workers"], sort=False):
            for cost in ("p95_ms", "mean_rpc_body_bytes", "mean_logical_bytes"):
                if cost == "mean_rpc_body_bytes" and group.environment.iloc[0] == "local_direct":
                    continue
                item = group[[*keys, "timing_uncertain_repeats", cost, "rps"]].rename(columns={cost: "cost"})
                item = item.assign(suite=suite, cost_metric=cost,
                                   non_dominated=pareto(group, cost, "rps"))
                columns.append(item)
    return pd.concat(columns, ignore_index=True)


def prior_policies(policies, test, n, cache_names):
    ids, y, u = (test[k] for k in ("evaluation_ids", "labels", "users"))
    m4 = ROOT/"reports/m4_research_v3"
    m6 = ROOT/"reports/m6_selector_v1"
    old = read(m4/"int8.npz")
    assert all(np.array_equal(old[k], test[k]) for k in ("evaluation_ids", "labels", "users"))
    for alias, name in (("full", FULL), ("fixed50", "recent_50"), ("semantic50", "semantic_50")):
        assert np.allclose(old[alias], policies[name].scores, atol=2e-5, rtol=0)

    recording = metadata(m4/"int8.json")
    assert recording["snapshot_id"] == metadata(GLOBAL/"calibration.json")["snapshot_id"]
    assert recording["status"] == "PASS" and recording["requests"] == len(ids)
    families = {
        "random50": "Random-K", "semantic50": "Target-aware semantic", "adaptive": "Historical adaptive",
        "prune": "Token pruning", "merge": "Token merging", "hybrid": "Hybrid",
    }
    provenance = "M4 native HTTP INT8, same frozen ranker and snapshot"
    for row in recording["rows"]:
        name = row["policy"]
        if name not in families:
            continue
        scores = old[name]
        require_scores(scores)
        point = point_measures(y, u, scores)
        assert np.allclose([point[k] for k in QUALITY], [row[k] for k in QUALITY])
        storage = row["storage_totals"]
        resources = dict(
            read_tokens=row["mean_read_tokens"], model_tokens=row["mean_k"],
            linear_macs=row["mean_linear_macs"], logical_bytes=storage["logical_payload_bytes"]/len(y),
            summary_rows=storage["summary_rows"]/len(y),
        )
        assert np.isclose(resources["read_tokens"], storage["token_rows"]/len(y))
        actions = None
        if name in ("random50", "semantic50"):
            read_tokens = np.minimum(n, 50)
            summary = (n+BLOCK-1)//BLOCK if name == "semantic50" else np.zeros_like(n)
            exact = resource_rows(read_tokens, read_tokens, summary)
            assert all(np.isclose(v, exact[k].mean()) for k, v in resources.items())
            resources = exact
            actions = np.full(len(ids), name)
        resources["normalized_cost"] = matched_resources(resources)
        policies[f"m4_{name}"] = Policy(families[name], provenance, scores, resources, actions,
                                         "same_snapshot_native_http_resources")

    actions = read(m6/"selected_actions.npz")
    assert np.array_equal(ids, actions.pop("evaluation_ids"))
    validation = pd.read_csv(m6/"validation_comparison.csv")
    testing = pd.read_csv(m6/"test_comparison.csv")
    assert len(actions) == len(testing) == len(validation)
    for rule in ("method", "profile"):
        assert set(validation[rule]) == set(testing[rule])
    for row in testing.itertuples():
        key = f"{row.method}__{row.profile}"
        ix = actions[key]
        assert ix.shape == ids.shape and np.issubdtype(ix.dtype, np.integer)
        assert ix.min() >= 0 and ix.max() < len(cache_names)
        names = np.asarray(cache_names)[ix]
        counts = dict(zip(*np.unique(names, return_counts=True)))
        assert counts == json.loads(row.actions)
        cols = [selector.ACTION_NAMES.index(name) for name in cache_names]
        score = test["action_predictions"][np.arange(len(ids)), np.asarray(cols)[ix]]
        point = point_measures(y, u, score)
        assert np.allclose([point[k] for k in QUALITY], [getattr(row, k) for k in QUALITY])
        budgets = np.asarray([int(name.split("_")[-1]) for name in cache_names])[ix]
        effective = np.minimum(n, budgets)
        summary_used = row.method in ("full_recent", "full_joint", "m5_extra_trees")
        summaries = (n+BLOCK-1)//BLOCK if summary_used else np.zeros_like(n)
        resources = resource_rows(effective, effective, summaries)
        assert np.allclose([resources[k].mean() for k in ("model_tokens", "logical_bytes", "linear_macs")],
                           [row.mean_k, row.mean_bytes, row.mean_macs])
        family = "M6 context-free fixed" if row.method == "global" else f"M6 {row.method}"
        policies[f"m6_{key}"] = Policy(family, "M6 frozen choices × M5 test action cache", score, resources, names)
    return validation



def m4_frontiers():
    """Keep quality–latency comparisons within M4's own matched native HTTP run."""
    prior = metadata(ROOT/"reports/m4_research_v3/int8.json")
    names = {"full", "fixed50", "random50", "semantic50", "adaptive", "prune", "merge", "hybrid"}
    frame = pd.DataFrame(r for r in prior["rows"] if r["policy"] in names)
    fields = ["policy", "p95_ms", "mean_selector_ms", "mean_storage_ms", "mean_model_ms", "throughput_rps"]
    return pd.concat([
        frame[fields + [metric]].rename(columns={metric: "quality"}).assign(
            quality_metric=metric, non_dominated=pareto(frame, "p95_ms", metric, maximize=metric != "logloss"),
            unique_examples=prior["requests"], repeats=prior["repeats"],
            scope="M4 INT8 native HTTP, single client; median of repeats",
        )
        for metric in QUALITY
    ], ignore_index=True)

def analyze(policies, test, n, match):
    ids, y, users = (test[k] for k in ("evaluation_ids", "labels", "users"))
    bootstrap = PairedBootstrap(y, users)
    all_rows = np.ones(len(ids), dtype=bool)
    boot = {}
    estimates = {}
    groups = defaultdict(list)
    for name, policy in policies.items():
        boot[name] = bootstrap.measure(policy.scores)
        means = policy.means(all_rows)
        groups[(policy.scores.tobytes(), tuple(means.values()))].append(name)
        estimates[name] = dict(policy=name, family=policy.family, source=policy.source,
                               scope=policy.scope, examples=len(y), users=len(bootstrap.users),
                               **dict(zip(QUALITY, boot[name][0])), **means)
    equivalent = {name: group[0] for group in groups.values() for name in group}
    full = estimates[FULL]
    for key, row in estimates.items():
        row["exact_score_resource_equivalence"] = equivalent[key]
        row.update(intervals(boot[key], boot[FULL]))
        for metric in RESOURCES:
            row[f"{metric}_saved_vs_full_pct"] = 100*(1-row[metric]/full[metric]) if full[metric] else np.nan
    frame = pd.DataFrame(estimates.values())
    frame.to_csv(OUT/"policy_comparison/unified_policies.csv", index=False)

    summaries, actions, cohort_intervals = [], [], []
    cohort_references = ["recent_50", "recent_128", "global_budget_30", "global_budget_50",
                         "m4_merge", "m6_m5_extra_trees__q0.9_cap50"]
    masks = [("all", all_rows), *((label, (n >= lo) & (n <= hi)) for label, lo, hi in COHORTS)]
    for label, mask in masks:
        yy, uu = y[mask], users[mask]
        yy_groups = pd.DataFrame({"label": yy, "user": uu}).groupby("user").label.nunique()
        ref = point_measures(yy, uu, policies[FULL].scores[mask])
        ref_cost = policies[FULL].means(mask)
        if label != "all" and min(int(yy.sum()), len(yy)-int(yy.sum())) >= 10 and yy_groups.eq(2).sum() >= 10:
            cohort_boot = PairedBootstrap(yy, uu)
            draws = cohort_boot.measure(policies[FULL].scores[mask])
            for name in cohort_references:
                diffs = intervals(cohort_boot.measure(policies[name].scores[mask]), draws)
                cohort_intervals.append(dict(policy=name, cohort=label, examples=len(yy), users=len(cohort_boot.users), **diffs))
        for name, policy in policies.items():
            q = point_measures(yy, uu, policy.scores[mask])
            # Suppress rank metrics for sparse class counts or too few eligible users.
            if min(int(yy.sum()), len(yy)-int(yy.sum())) < 10:
                q["auc"] = ref["auc"] = np.nan
            if int(yy_groups.eq(2).sum()) < 10:
                q["gauc"] = ref["gauc"] = np.nan
            cost = policy.means(mask)
            summaries.append(dict(
                policy=name, family=policy.family, cohort=label, examples=len(yy), users=yy_groups.size,
                users_eligible_for_gauc=yy_groups.eq(2).sum(), positive_count=yy.sum(),
                positive_fraction=yy.mean(), **q, **cost,
                **{f"delta_{k}": q[k]-ref[k] for k in QUALITY},
                **{f"{k}_saved_vs_full_pct": 100*(1-cost[k]/ref_cost[k]) if ref_cost[k] else np.nan
                   for k in RESOURCES},
            ))
            if policy.actions is not None:
                for act, count in zip(*np.unique(policy.actions[mask], return_counts=True)):
                    actions.append(dict(policy=name, cohort=label, action=act, requests=count))
    pd.DataFrame(summaries).to_csv(OUT/"policy_comparison/history_cohorts.csv", index=False)
    pd.DataFrame(actions).to_csv(OUT/"policy_comparison/action_distribution.csv", index=False)
    pd.DataFrame(cohort_intervals).to_csv(OUT/"policy_comparison/cohort_uncertainty.csv", index=False)

    m = []
    for r in match.to_dict("records"):
        key = r["policy"]
        if key is None:
            m.append(r)
            continue
        measured = estimates[key]
        test_cost = measured[r["constraint"]]
        m.append(dict(
            **r, realized_test_resource=test_cost,
            realized_test_read_tokens=measured["read_tokens"],
            realized_test_normalized_cost=measured["normalized_cost"],
            test_minus_target=test_cost-r["target"],
            test_minus_validation=test_cost-r["validation_expected_resource"],
            **{k: measured[k] for k in QUALITY},
            **intervals(boot[key], boot[r["context_free_reference"]]),
        ))
    pd.DataFrame(m).to_csv(OUT/"frontier/matched_budget.csv", index=False)

    frontier = []
    for q in QUALITY:
        for cost in RESOURCES:
            rows = frame[["policy", "family", "exact_score_resource_equivalence", q, cost]].rename(
                columns={q: "quality", cost: "resource"})
            best_fixed = frame[frame.family.isin(("No history", "Fixed recent-K", "Full history"))]
            fixed_augmented = pd.concat([best_fixed, frame], ignore_index=True)
            expanded = pareto(fixed_augmented, cost, q, maximize=q != "logloss")[len(best_fixed):]
            # Whether any original fixed point dominates, with equality marked separately.
            better = q != "logloss"
            dominated = []
            for row in frame.to_dict("records"):
                comparison = best_fixed[q] >= row[q] if better else best_fixed[q] <= row[q]
                strict_quality = best_fixed[q] > row[q] if better else best_fixed[q] < row[q]
                dominated.append(bool((comparison & (best_fixed[cost] <= row[cost])
                                       & (strict_quality | (best_fixed[cost] < row[cost]))).any()))
            rows = rows.assign(quality_metric=q, resource_metric=cost, non_dominated=expanded,
                               dominated_by_fixed=dominated)
            frontier.append(rows)
    pd.concat(frontier, ignore_index=True).to_csv(OUT/"frontier/offline_pareto.csv", index=False)

    quality_margin = []
    for margin in (.001, .002, .005, .010):
        for metric in RESOURCES:
            for pool, candidates in [
                ("All comparable", frame),
                ("Fixed recent only", frame[frame.family.isin(("No history", "Fixed recent-K", "Full history"))]),
                ("Published Global only", frame[frame.policy.str.startswith("global_")]),
            ]:
                available = candidates.loc[candidates.auc.ge(full["auc"]-margin) & candidates[metric].notna()]
                detail = dict(auc_margin=margin, resource_metric=metric, pool=pool,
                              feasible=len(available)>0, candidates=len(available))
                if not available.empty:
                    winner = available.sort_values([metric, "auc", "policy"], ascending=[True, False, True]).iloc[0]
                    detail.update(policy=winner.policy, auc=winner.auc, resource=winner[metric],
                                  delta_auc=winner.delta_auc, delta_auc_lo95=winner.delta_auc_lo95,
                                  delta_auc_hi95=winner.delta_auc_hi95)
                quality_margin.append(detail)
    pd.DataFrame(quality_margin).to_csv(OUT/"frontier/matched_quality.csv", index=False)
    benchmarks_frontier().to_csv(OUT/"frontier/serving_efficiency.csv", index=False)
    m4_frontiers().to_csv(OUT/"frontier/m4_native_quality_latency.csv", index=False)
    return frame, bootstrap


def main():
    cal, test, n, val, fit, cache_names, hashes = load_caches()
    print("Cache provenance and calibration verified", flush=True)
    policies = {}
    for name in selector.ACTION_NAMES:
        family = {"recent_0": "No history", FULL: "Full history"}.get(name)
        policies[name] = grid_policy(test, n, name, family)
    compiled = metadata(GLOBAL/"compiled_plans.json")
    for profile, p in compiled.items():
        original = compile_policy(cal, {k: p[k] for k in ("revision", "preferences", "average_tokens")})
        assert (original["k_a"], original["k_b"], original["prob_b"]) == (p["k_a"], p["k_b"], p["prob_b"])
        family = "Global fixed" if p["k_a"] == p["k_b"] else "Global deterministic mixture"
        policies[f"global_{profile}"] = mixture(
            test, n, p["k_a"], p["k_b"], p["prob_b"], family, "Committed Global compiled plan × M5 test action cache",
        )
    validation = prior_policies(policies, test, n, cache_names)
    print("M4 INT8 and M6 policy selections verified", flush=True)
    validation_measured = validation_means(val, ~fit, cache_names)
    check = validation.query("method == 'global' and profile == 'q0'").iloc[0]
    assert np.isclose(check.logloss, validation_measured.loc[0, "bce"]) and np.isclose(
        check.mean_cost, validation_measured.loc[0, "normalized_cost"])
    matched = choose_match(policies, test, n, validation, validation_measured, compiled)
    frame, bootstrap = analyze(policies, test, n, matched)
    release = pd.read_csv(GLOBAL/"quality_cost.csv")
    observed = frame.set_index("policy")
    for r in release.itertuples():
        key = r.profile.replace("fixed_", "recent_", 1) if r.profile.startswith("fixed_") else f"global_{r.profile}"
        assert np.allclose(observed.loc[key, list(QUALITY)].astype(float), [r.auc, r.gauc, r.logloss])
        assert np.isclose(observed.loc[key, "read_tokens"], r.test_mean_tokens)
    for artifact in (
        GLOBAL/"calibration.json", GLOBAL/"compiled_plans.json", GLOBAL/"quality_cost.csv",
        ROOT/"reports/m4_research_v3/int8.json", ROOT/"reports/m6_selector_v1/test_comparison.csv",
        ROOT/"reports/m6_selector_v1/validation_comparison.csv",
        GLOBAL/"docker_benchmark/comparison.csv", GLOBAL/"cloud_sensitivity/comparison.csv",
    ):
        hashes[str(artifact.relative_to(ROOT))] = sha(artifact)
    series = {
        "policies": len(frame), "test_examples": len(n), "test_users": len(bootstrap.users),
        "global_calibration_fit_requests": int(fit.sum()), "matched_validation_requests": int((~fit).sum()),
        "bootstrap": {"seed": SEED, "replicates": REPS, "confidence": .95,
                      "cluster": "user", "paired": True, "interval": "percentile, pointwise"},
        "scope": "Exploratory; test timestamps overlap training timestamps in the actual keyed memberships.",
        "resource_proxies": ["effective read tokens", "model tokens", "linear MACs", "logical bytes",
                             "summary rows", "equal-weight normalized cost"],
        "fixed_grid": [k for action, k in selector.ACTIONS if action == "recent"],
        "dropped_or_separate": {
            "M4 FP32": "different snapshot encoding and different learned action variants",
            "shared_variable_k": "different experimental checkpoint",
            "M4 aggregate-only cohort resources": "missing per-request cost/action traces for adaptive, pruning, merging and hybrid",
            "independent_holdout": "no verified unused compatible holdout",
        },
        "hashes": hashes,
    }
    (OUT/"policy_comparison/provenance.json").write_text(json.dumps(series, indent=2) + "\n")
    print(f"Saved {len(frame)} rows from {len(n)} paired test examples", flush=True)


if __name__ == "__main__":
    main()
