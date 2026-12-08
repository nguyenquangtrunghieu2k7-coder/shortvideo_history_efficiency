"""Targeted corrected chronological evaluation (Batch 02 Task A5).

Preserves the exact canonical M4 Behavior Ranker architecture, train-only PPMI
behavioral pretraining, shared variable-budget training protocol, Global History
Policy compiler, and resource accounting, while replacing the broken eval_idx ->
evaluation_id join with the verified strict chronological Phase 7 splits and a
strictly train-only vocabulary with explicit <UNK> handling.

Writes exclusively to an isolated output directory and never touches canonical
release artifacts.
"""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import log_loss, roc_auc_score

from src.integration import global_policy as gp
from src.integration import m5_selector as s
from src.integration.m3_train import select_semantic
from src.integration.m4_behavior import behavioral_vectors
from src.integration.m4_ranker import Ranker


def forward(model, b, device, mode, k):
    c, h, m, y, u, _ = [x.to(device) for x in b]
    if mode == "recent":
        k = min(k, h.shape[1])
        n = m.sum(1).long()
        ix = (n[:, None] - k + torch.arange(k, device=device)).clamp(0, h.shape[1] - 1)
        valid = torch.arange(k, device=device)[None, :] >= k - n[:, None]
        h = h.gather(1, ix) * valid
        m = valid
    else:
        h, m = select_semantic(model, c, h, m, k if mode == "semantic" else min(512, 2 * k))
    return model(c, u, h, m, "recent" if mode == "semantic" else mode, k), y


ALL_BUDGETS = (0, 1, 5, 10, 16, 20, 32, 50, 64, 100, 128, 256, 512, 2048)
ORIGINAL_BUDGETS = tuple(s.ORIGINAL_BUDGETS)


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return file_digest(fh, "sha256").hexdigest()


def gauc(y: np.ndarray, users: np.ndarray, score: np.ndarray) -> float:
    df = pd.DataFrame({"u": users, "y": y, "s": score})
    num, den = 0.0, 0
    for _, grp in df.groupby("u", sort=False):
        if grp["y"].nunique() < 2:
            continue
        num += len(grp) * float(roc_auc_score(grp["y"], grp["s"]))
        den += len(grp)
    return num / den if den > 0 else float("nan")


def user_cluster_bootstrap_delta(
    y: np.ndarray,
    users: np.ndarray,
    score_a: np.ndarray,
    score_ref: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired user-cluster bootstrap for AUC(score_a) - AUC(score_ref)."""
    obs = float(roc_auc_score(y, score_a) - roc_auc_score(y, score_ref))
    uniq_users, inv = np.unique(users, return_inverse=True)
    user_indices = [np.flatnonzero(inv == i) for i in range(len(uniq_users))]
    rng = np.random.default_rng(seed)
    deltas = []
    n_u = len(uniq_users)
    for _ in range(n_boot):
        draw = rng.integers(0, n_u, size=n_u)
        idx = np.concatenate([user_indices[i] for i in draw])
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        deltas.append(float(roc_auc_score(yb, score_a[idx]) - roc_auc_score(yb, score_ref[idx])))
    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return obs, float(lo), float(hi)


class ChronologicalDataset(Dataset):
    """Strict chronological split loader with train-only vocab and explicit <UNK>."""

    def __init__(self, parquet_path: Path, vocab_map: dict[int, int], unk_model_idx: int):
        df = pd.read_parquet(
            parquet_path,
            columns=["evaluation_id", "user_id", "video_id", "time_ms", "long_view", "history"],
        )
        assert df["evaluation_id"].is_unique
        assert not df.duplicated(["user_id", "video_id", "time_ms"]).any()
        self.evaluation_ids = df["evaluation_id"].astype(np.int64).tolist()
        self.user_ids = df["user_id"].astype(np.int64).tolist()
        self.time_ms = df["time_ms"].astype(np.int64).to_numpy()
        self.labels = df["long_view"].astype(np.int64).tolist()

        cand_oov = 0
        self.candidate_ids: list[int] = []
        for vid in df["video_id"].astype(np.int64).tolist():
            idx = vocab_map.get(vid)
            if idx is None:
                cand_oov += 1
                self.candidate_ids.append(unk_model_idx)
            else:
                self.candidate_ids.append(idx + 1)

        hist_oov = 0
        hist_total = 0
        self.history_ids: list[list[int]] = []
        for raw_hist in df["history"].tolist():
            mapped = []
            for vid in raw_hist:
                hist_total += 1
                idx = vocab_map.get(int(vid))
                if idx is None:
                    hist_oov += 1
                    mapped.append(unk_model_idx)
                else:
                    mapped.append(idx + 1)
            self.history_ids.append(mapped)

        self.oov_stats = {
            "rows": len(df),
            "users": int(df["user_id"].nunique()),
            "candidate_oov_rows": int(cand_oov),
            "candidate_oov_fraction": float(cand_oov / len(df)),
            "history_total_tokens": int(hist_total),
            "history_oov_tokens": int(hist_oov),
            "history_oov_fraction": float(hist_oov / hist_total) if hist_total else 0.0,
            "start_ms": int(self.time_ms.min()),
            "end_ms": int(self.time_ms.max()),
            "positive_count": int(sum(self.labels)),
            "positive_rate": float(np.mean(self.labels)),
            "mean_history_len": float(np.mean([len(h) for h in self.history_ids])),
            "median_history_len": float(np.median([len(h) for h in self.history_ids])),
        }

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        return (
            self.candidate_ids[i],
            self.history_ids[i],
            self.labels[i],
            self.user_ids[i],
            self.evaluation_ids[i],
        )


def collate_batch(batch):
    c = torch.tensor([x[0] for x in batch], dtype=torch.long)
    y = torch.tensor([x[2] for x in batch], dtype=torch.float32)
    u = torch.tensor([x[3] for x in batch], dtype=torch.long)
    e = torch.tensor([x[4] for x in batch], dtype=torch.long)
    max_len = max((len(x[1]) for x in batch), default=0)
    max_len = max(1, max_len)
    h = torch.zeros((len(batch), max_len), dtype=torch.long)
    m = torch.zeros((len(batch), max_len), dtype=torch.bool)
    for i, x in enumerate(batch):
        seq = x[1]
        if seq:
            h[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            m[i, : len(seq)] = True
    return c, h, m, y, u, e


@torch.inference_mode()
def score_recent_k(model: Ranker, ds: ChronologicalDataset, k: int, device: torch.device, batch_size: int = 128) -> np.ndarray:
    model.eval()
    preds = []
    n = len(ds)
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        c = torch.tensor(ds.candidate_ids[start:end], dtype=torch.long, device=device)
        u = torch.tensor(ds.user_ids[start:end], dtype=torch.long, device=device)
        seqs = [ds.history_ids[i][-k:] if k > 0 else [] for i in range(start, end)]
        max_len = max((len(seq) for seq in seqs), default=0)
        max_len = max(1, max_len)
        h = torch.zeros((end - start, max_len), dtype=torch.long)
        m = torch.zeros((end - start, max_len), dtype=torch.bool)
        for row_i, seq in enumerate(seqs):
            if seq:
                h[row_i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                m[row_i, : len(seq)] = True
        z, _, _ = model(c, u, h.to(device), m.to(device), "recent", k)
        preds.append(torch.sigmoid(z).cpu().numpy())
    return np.concatenate(preds).astype(np.float64)


def build_compact_block_features(model: Ranker, ds: ChronologicalDataset, block_size: int = 32) -> np.ndarray:
    """Build exact M5 compact INT8 block-summary features for Learned Adaptive Selection."""
    with torch.no_grad():
        emb = model.item.weight.detach().cpu().numpy()
        res = model.item.residual.weight.detach().cpu().numpy()
        user_emb = model.user.weight.detach().cpu().numpy()
    num_res = res.shape[0] - 1

    def item_vecs(ids: np.ndarray) -> np.ndarray:
        buckets = np.where(ids > 0, 1 + (ids - 1) % num_res, 0)
        return emb[ids] + res[buckets]

    feats = []
    for cand, user, hist in zip(ds.candidate_ids, ds.user_ids, ds.history_ids):
        q = item_vecs(np.asarray([cand], dtype=np.int64))[0]
        uvec = user_emb[user % len(user_emb)]
        n_tok = len(hist)
        blocks = []
        if n_tok > 0:
            h_arr = np.asarray(hist, dtype=np.int64)
            hv = item_vecs(h_arr)
            for bstart in range(0, n_tok, block_size):
                bend = min(n_tok, bstart + block_size)
                mean_v = hv[bstart:bend].mean(axis=0)
                scale = max(float(np.abs(mean_v).max()) / 127.0, 1e-8)
                q_v = np.round(mean_v / scale).clip(-127, 127) * scale
                blocks.append((bstart, bend, q_v))
        feats.append(s.feature_vector(n_tok, blocks, q, uvec))
    return np.asarray(feats, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    splits_dir = args.processed_dir / "splits" / "KFull"

    # 1. Build strictly train-only vocabulary + explicit <UNK> slot.
    tr_raw = pd.read_parquet(
        splits_dir / "train.parquet",
        columns=["evaluation_id", "user_id", "video_id", "time_ms", "long_view", "history"],
    )
    train_items = set(tr_raw["video_id"].astype(np.int64).tolist())
    for h in tr_raw["history"].tolist():
        train_items.update(int(x) for x in h)
    sorted_train_items = sorted(train_items)
    vocab_df = pd.DataFrame(
        {
            "raw_video_id": sorted_train_items,
            "video_idx": np.arange(len(sorted_train_items), dtype=np.int64),
        }
    )
    vocab_path = out / "train_only_video_vocab.parquet"
    vocab_df.to_parquet(vocab_path, index=False)
    vocab_map = dict(zip(sorted_train_items, range(len(sorted_train_items))))
    # Model index 0 = padding; 1..len(train_items) = train items; len(train_items)+1 = <UNK>.
    unk_model_idx = len(sorted_train_items) + 1
    vocab_size = unk_model_idx  # Ranker allocates weight of shape (vocab_size + 1, 32)

    tr = ChronologicalDataset(splits_dir / "train.parquet", vocab_map, unk_model_idx)
    va = ChronologicalDataset(splits_dir / "validation.parquet", vocab_map, unk_model_idx)
    te = ChronologicalDataset(splits_dir / "test.parquet", vocab_map, unk_model_idx)

    # Strict temporal and identity invariants
    assert not (set(tr.evaluation_ids) & set(va.evaluation_ids))
    assert not (set(tr.evaluation_ids) & set(te.evaluation_ids))
    assert not (set(va.evaluation_ids) & set(te.evaluation_ids))
    assert tr.oov_stats["end_ms"] < va.oov_stats["start_ms"]
    assert va.oov_stats["end_ms"] < te.oov_stats["start_ms"]
    assert tr.oov_stats["candidate_oov_rows"] == 0
    assert tr.oov_stats["history_oov_tokens"] == 0

    print(
        json.dumps(
            {
                "protocol": "strict_chronological_phase7_train_only_vocab",
                "train_vocab_items": len(sorted_train_items),
                "unk_model_idx": unk_model_idx,
                "train": tr.oov_stats,
                "validation": va.oov_stats,
                "test": te.oov_stats,
            },
            indent=2,
        ),
        flush=True,
    )

    # 2. Train unchanged M4 Behavior Ranker with exact canonical hyperparameters.
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = Ranker(vocab_size, 32)
    vec, beh_stats = behavioral_vectors(tr.history_ids, vocab_size, 32, args.seed)
    assert float(np.abs(vec[unk_model_idx]).max()) == 0.0, "<UNK> behavioral vector must be zero"
    with torch.no_grad():
        model.item.weight.copy_(torch.from_numpy(vec))
    del vec
    print(json.dumps({"device": str(device), "behavioral_pretraining": beh_stats}), flush=True)

    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=0.01)
    tr_loader = DataLoader(tr, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
    va_loader = DataLoader(va, batch_size=args.batch_size, shuffle=False, collate_fn=collate_batch)

    conditions = [
        ("recent", 50),
        ("recent", 2048),
        ("semantic", 50),
        ("semantic", 128),
        ("prune", 50),
        ("merge", 50),
        ("hybrid", 50),
    ]
    ckpt_path = out / "behavior_chronological.pt"
    best = -1.0
    stale = 0
    training_log = []
    train_start = time.perf_counter()

    for ep in range(args.epochs):
        model.train()
        losses = []
        for b in tr_loader:
            mode = str(rng.choice(["recent", "recent", "semantic", "semantic", "prune", "merge", "hybrid"]))
            k = int(rng.choice([16, 32, 50, 64, 128, 256, 512, 2048] if mode == "recent" else [16, 32, 50, 64, 128, 256]))
            (z, aux, _), y = forward(model, b, device, mode, k)
            loss = F.binary_cross_entropy_with_logits(z, y) + aux
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        model.eval()
        scores = {}
        with torch.inference_mode():
            for mode, k in conditions:
                pred = []
                for b in va_loader:
                    (z, _, _), _ = forward(model, b, device, mode, k)
                    pred.extend(torch.sigmoid(z).cpu().tolist())
                scores[f"{mode}_{k}"] = float(roc_auc_score(va.labels, pred))
        quality = float(np.mean(list(scores.values())))
        row = {"epoch": ep + 1, "loss": float(np.mean(losses)), "val_auc": scores, "selection_score": quality}
        training_log.append(row)
        print(json.dumps(row), flush=True)
        if quality > best:
            best = quality
            stale = 0
            torch.save(
                {
                    "state": {k_: v_.detach().cpu() for k_, v_ in model.state_dict().items()},
                    "dim": 32,
                    "vocab_size": vocab_size,
                    "vocab_sha256": sha256_file(vocab_path),
                    "unk_model_idx": unk_model_idx,
                    "architecture": "m4",
                    "epoch": ep + 1,
                    "seed": args.seed,
                    "behavior": True,
                    "distill": False,
                    "behavioral_stats": beh_stats,
                    "val_auc": scores,
                    "selection_score": quality,
                },
                ckpt_path,
            )
        else:
            stale += 1
            if stale >= args.patience:
                break

    train_seconds = time.perf_counter() - train_start
    (out / "training_log.json").write_text(json.dumps(training_log, indent=2) + "\n")

    # Reload best validation checkpoint strictly before scoring.
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["state"])
    model.to(device)
    model.eval()
    print(f"Loaded best checkpoint from epoch {ck['epoch']} (selection_score={ck['selection_score']:.6f})", flush=True)

    # 3. Score all 14 Fixed-K budgets on chronological validation and test.
    val_preds = np.column_stack([score_recent_k(model, va, k, device) for k in ALL_BUDGETS])
    test_preds = np.column_stack([score_recent_k(model, te, k, device) for k in ALL_BUDGETS])
    val_y = np.asarray(va.labels, dtype=np.int64)
    val_u = np.asarray(va.user_ids, dtype=np.int64)
    val_n = np.asarray([len(h) for h in va.history_ids], dtype=np.int64)
    test_y = np.asarray(te.labels, dtype=np.int64)
    test_u = np.asarray(te.user_ids, dtype=np.int64)
    test_n = np.asarray([len(h) for h in te.history_ids], dtype=np.int64)
    test_ids = np.asarray(te.evaluation_ids, dtype=np.int64)

    np.savez_compressed(
        out / "predictions_14k.npz",
        budgets=np.asarray(ALL_BUDGETS, dtype=np.int64),
        val_ids=np.asarray(va.evaluation_ids, dtype=np.int64),
        val_labels=val_y,
        val_users=val_u,
        val_lengths=val_n,
        val_preds=val_preds,
        test_ids=test_ids,
        test_labels=test_y,
        test_users=test_u,
        test_lengths=test_n,
        test_preds=test_preds,
    )

    # 4. Calibrate Global History Policy strictly on 65% validation users (same rule as global_release.py).
    orig_cols = [ALL_BUDGETS.index(k) for k in ORIGINAL_BUDGETS]
    vp_orig = val_preds[:, orig_cols]
    tp_orig = test_preds[:, orig_cols]

    uniq_val_u = np.unique(val_u)
    np.random.default_rng(42).shuffle(uniq_val_u)
    fit_mask = np.isin(val_u, uniq_val_u[: max(1, int(0.65 * len(uniq_val_u)))])
    loss_fit = s.loss_matrix(val_y[fit_mask], vp_orig[fit_mask])
    n_fit = val_n[fit_mask]
    cal_rows = []
    for i, k in enumerate(ORIGINAL_BUDGETS):
        eff = np.minimum(n_fit, k)
        cal_rows.append(
            {
                "k": int(k),
                "mean_tokens": float(eff.mean()),
                "mean_bce": float(loss_fit[:, i].mean()),
                "mean_macs": float((s.HEAD_MACS + s.TOKEN_MACS * np.maximum(eff, 1)).mean()),
            }
        )
    cal_table = {
        "schema": 1,
        "protocol": "strict_chronological_phase7_train_only_vocab",
        "checkpoint_sha256": sha256_file(ckpt_path),
        "vocab_sha256": sha256_file(vocab_path),
        "fit_requests": int(fit_mask.sum()),
        "fit_users": int(np.unique(val_u[fit_mask]).size),
        "rows": cal_rows,
    }
    (out / "calibration.json").write_text(json.dumps(cal_table, indent=2) + "\n")

    # 5. Fit lightweight Learned Adaptive Selection (ExtraTrees) on the same 65% validation users
    # over the 8 original recent-K actions using compact INT8 block-summary features.
    X_val = build_compact_block_features(model, va)
    X_test = build_compact_block_features(model, te)
    regrets_fit = loss_fit - loss_fit[:, -1:]
    et = ExtraTreesRegressor(n_estimators=100, min_samples_leaf=8, random_state=42, n_jobs=-1)
    et.fit(X_val[fit_mask], regrets_fit)
    pred_regrets_test = et.predict(X_test)
    orig_k_arr = np.asarray(ORIGINAL_BUDGETS, dtype=np.int64)
    eff_mat_test = np.minimum(test_n[:, None], orig_k_arr[None, :])
    summary_bytes_test = ((test_n + 31) // 32) * 48
    res_mat_test = np.stack(
        (
            eff_mat_test,
            16 * eff_mat_test + summary_bytes_test[:, None],
            s.HEAD_MACS + s.TOKEN_MACS * np.maximum(eff_mat_test, 1),
        ),
        axis=-1,
    )

    def choose_et(pref_dict: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pref = s.preference(**pref_dict)
        cost = (res_mat_test / np.asarray([50.0, 800.0, s.HEAD_MACS + s.TOKEN_MACS * 50.0])) @ np.asarray(pref["cost_weights"])
        feas = res_mat_test[:, :, 0] <= pref["max_read_tokens"]
        if pref["max_logical_bytes"] is not None:
            feas &= res_mat_test[:, :, 1] <= pref["max_logical_bytes"]
        if pref["max_linear_macs"] is not None:
            feas &= res_mat_test[:, :, 2] <= pref["max_linear_macs"]
        util = pref["quality_weight"] * pred_regrets_test / s.QUALITY_SCALE + pref["cost_weight"] * cost
        util = np.where(feas, util, np.inf)
        idx = np.argmin(util, axis=1)
        rows_i = np.arange(len(test_y))
        return tp_orig[rows_i, idx], eff_mat_test[rows_i, idx], res_mat_test[rows_i, idx, 1], res_mat_test[rows_i, idx, 2]

    # 6. Evaluate all 14 Fixed-K policies, compiled Global policies, and Learned Adaptive comparators.
    full_scores = test_preds[:, ALL_BUDGETS.index(2048)]
    fixed50_scores = test_preds[:, ALL_BUDGETS.index(50)]

    results = []
    compiled_plans = {}

    def record_policy(name: str, family: str, scores: np.ndarray, eff_tok: np.ndarray, bytes_arr: np.ndarray, macs_arr: np.ndarray, extra: dict | None = None):
        d_full, lo_full, hi_full = user_cluster_bootstrap_delta(test_y, test_u, scores, full_scores)
        d_f50, lo_f50, hi_f50 = user_cluster_bootstrap_delta(test_y, test_u, scores, fixed50_scores)
        row = {
            "policy": name,
            "family": family,
            "auc": float(roc_auc_score(test_y, scores)),
            "gauc": float(gauc(test_y, test_u, scores)),
            "logloss": float(log_loss(test_y, scores, labels=[0, 1])),
            "mean_read_tokens": float(np.mean(eff_tok)),
            "mean_model_tokens": float(np.mean(eff_tok)),
            "mean_linear_macs": float(np.mean(macs_arr)),
            "mean_logical_bytes": float(np.mean(bytes_arr)),
            "delta_auc_vs_full": d_full,
            "ci95_vs_full_lo": lo_full,
            "ci95_vs_full_hi": hi_full,
            "delta_auc_vs_fixed50": d_f50,
            "ci95_vs_fixed50_lo": lo_f50,
            "ci95_vs_fixed50_hi": hi_f50,
        }
        if extra:
            row.update(extra)
        results.append(row)

    for i, k in enumerate(ALL_BUDGETS):
        eff = np.minimum(test_n, k)
        record_policy(
            f"fixed_{k}",
            "Fixed-K",
            test_preds[:, i],
            eff,
            16 * eff,
            s.HEAD_MACS + s.TOKEN_MACS * np.maximum(eff, 1),
        )

    ghp_configs = [
        ("global_q0", {"quality_weight": 0.0}, None),
        ("global_q0.5", {"quality_weight": 0.5}, None),
        ("global_q0.9", {"quality_weight": 0.9}, None),
        ("global_q0.95", {"quality_weight": 0.95}, None),
        ("global_q0.99", {"quality_weight": 0.99}, None),
        ("global_q1", {"quality_weight": 1.0}, None),
        ("global_budget_10", {"quality_weight": 1.0}, 10),
        ("global_budget_20", {"quality_weight": 1.0}, 20),
        ("global_budget_30", {"quality_weight": 1.0}, 30),
        ("global_budget_50", {"quality_weight": 1.0}, 50),
        ("global_budget_100", {"quality_weight": 1.0}, 100),
        (
            "global_cap50",
            {
                "quality_weight": 0.99,
                "max_read_tokens": 50,
                "max_logical_bytes": 800,
                "max_linear_macs": s.HEAD_MACS + 50 * s.TOKEN_MACS,
            },
            None,
        ),
    ]
    rows_i = np.arange(len(test_y))
    for rev, (name, pref, budget) in enumerate(ghp_configs, start=1):
        doc = {"revision": rev, "preferences": pref, "average_tokens": budget}
        plan = gp.compile_policy(cal_table, doc)
        compiled_plans[name] = plan
        ks = np.asarray([gp.select(plan, str(int(key))) for key in test_ids], dtype=np.int64)
        ix = np.asarray([ORIGINAL_BUDGETS.index(int(k)) for k in ks], dtype=np.int64)
        eff = np.minimum(test_n, ks)
        record_policy(
            name,
            "Global History Policy",
            tp_orig[rows_i, ix],
            eff,
            16 * eff,
            s.HEAD_MACS + s.TOKEN_MACS * np.maximum(eff, 1),
            extra={
                "k_a": plan["k_a"],
                "k_b": plan["k_b"],
                "prob_b": plan["prob_b"],
                "expected_val_tokens": plan["expected_tokens"],
            },
        )

    for et_name, pref in [
        ("learned_et_q0.9", {"quality_weight": 0.9}),
        ("learned_et_q0.9_cap50", {"quality_weight": 0.9, "max_read_tokens": 50}),
    ]:
        sc, eff, bts, macs = choose_et(pref)
        record_policy(et_name, "Learned Adaptive (ExtraTrees)", sc, eff, bts, macs)

    res_df = pd.DataFrame(results)
    res_df.to_csv(out / "policy_results.csv", index=False)
    (out / "compiled_plans.json").write_text(json.dumps(compiled_plans, indent=2) + "\n")

    summary = {
        "protocol": "strict_chronological_phase7_train_only_vocab",
        "device": str(device),
        "seed": args.seed,
        "train_seconds": round(train_seconds, 2),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "best_epoch": int(ck["epoch"]),
        "best_val_selection_score": float(ck["selection_score"]),
        "best_val_auc_by_condition": ck["val_auc"],
        "behavioral_stats": beh_stats,
        "vocab_size_incl_unk": vocab_size,
        "train_vocab_items": len(sorted_train_items),
        "unk_model_idx": unk_model_idx,
        "splits": {"train": tr.oov_stats, "validation": va.oov_stats, "test": te.oov_stats},
        "artifacts": {
            "checkpoint_sha256": sha256_file(ckpt_path),
            "vocab_sha256": sha256_file(vocab_path),
            "predictions_sha256": sha256_file(out / "predictions_14k.npz"),
            "calibration_sha256": sha256_file(out / "calibration.json"),
            "policy_results_sha256": sha256_file(out / "policy_results.csv"),
        },
        "bootstrap": {"replicates": 500, "seed": 42, "clusters": int(np.unique(test_u).size)},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    cols = ["policy", "auc", "gauc", "logloss", "mean_read_tokens", "mean_logical_bytes", "delta_auc_vs_full", "ci95_vs_full_lo", "ci95_vs_full_hi"]
    print("\n=== CORRECTED CHRONOLOGICAL TEST RESULTS ===")
    print(res_df[cols].to_string(index=False))
    print(f"\nDONE in {summary['total_seconds']}s -> {out}")


if __name__ == "__main__":
    main()
