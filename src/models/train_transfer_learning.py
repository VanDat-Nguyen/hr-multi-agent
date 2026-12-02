"""
Rigorous Transfer Learning & Baseline Benchmark for CV-JD Matching and Ranking.
Methodological guarantees:
1. Strict Input-Label Separation: All models receive ONLY raw text (TF-IDF or pre-trained
   `sentence-transformers/all-MiniLM-L6-v2` embeddings). None of the weak-label formula
   components (skill_recall, jaccard, years) are given to any model.
2. Strictly Disjoint Splits: Train (1,600 HF CVs x 160 HF JDs), Val (400 HF CVs x 40 HF JDs),
   Test (500 Real PDFs x 50 Real JDs). Zero CV overlap and zero JD overlap across splits.
3. Fit-on-Train / Tune-on-Val / Evaluate-Once-on-Test: TF-IDF vectorizers are fit strictly on Train;
   classification decision thresholds are tuned strictly on Val and frozen for Test.
4. Multi-Seed Evaluation: Transfer Learning PyTorch model is trained across 5 random seeds
   and reported as mean ± std on Accuracy, Precision, Recall, F1, ROC-AUC, and Spearman's rho.
5. 2x2 Factorial Counterfactual Bias Audit: Evaluates Gender effect and Age effect separately
   on raw text containing explicit Name/Gender/Age vs PII-redacted text (paired t-test & Wilcoxon).

Note on labels: The large-scale training/test labels in `data/expanded/` are rule-based weak labels
(`weak_rule_score`, `weak_rule_label`). For human/LLM reference evaluation, use the exported
`data/evaluation/llm_judge_test_200.json` and `data/evaluation/human_verification_40.csv`.
"""

import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr, ttest_rel, wilcoxon
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "expanded"
RESULTS_DIR = PROJECT_ROOT / "data" / "results"
MODELS_DIR = PROJECT_ROOT / "models"


def find_best_threshold_on_val(
    y_true: np.ndarray, y_scores: np.ndarray, metric: str = "f1"
) -> float:
    """Tunes decision threshold strictly on the Validation set."""
    candidates = np.linspace(0.10, 0.90, 81)
    best_th = 0.50
    best_val = -1.0
    for th in candidates:
        preds = (y_scores >= th).astype(int)
        if preds.sum() == 0:
            continue
        score = f1_score(y_true, preds, zero_division=0) if metric == "f1" else precision_score(y_true, preds, zero_division=0)
        if score > best_val:
            best_val = score
            best_th = float(th)
    return round(best_th, 4)


def compute_metrics(
    y_true: np.ndarray,
    y_weak_score: np.ndarray,
    pred_probs: np.ndarray,
    pred_reg: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    preds = (pred_probs >= threshold).astype(int)
    rho, _ = spearmanr(pred_reg, y_weak_score)
    if np.isnan(rho):
        rho = 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, pred_probs)), 4),
        "spearman_rho": round(float(rho), 4),
    }


def chunked_encode_texts(
    encoder: SentenceTransformer,
    texts: List[str],
    chunk_chars: int = 1100,
    max_chunks: int = 3,
    batch_size: int = 64,
) -> np.ndarray:
    """
    Encodes long resumes/JDs without losing bottom-of-page skills by splitting each document
    into up to `max_chunks` segments and mean-pooling their L2-normalized MiniLM embeddings.
    """
    flat_chunks: List[str] = []
    doc_slices: List[Tuple[int, int]] = []

    for txt in texts:
        cleaned = txt.strip()
        if not cleaned:
            cleaned = "empty document"
        chunks = [cleaned[i : i + chunk_chars] for i in range(0, min(len(cleaned), chunk_chars * max_chunks), chunk_chars)]
        if not chunks:
            chunks = [cleaned[:chunk_chars]]
        start = len(flat_chunks)
        flat_chunks.extend(chunks)
        doc_slices.append((start, len(flat_chunks)))

    chunk_embs = encoder.encode(
        flat_chunks,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    doc_embs = np.zeros((len(texts), chunk_embs.shape[1]), dtype=np.float32)
    for idx, (s, e) in enumerate(doc_slices):
        pooled = chunk_embs[s:e].mean(axis=0)
        norm = np.linalg.norm(pooled)
        doc_embs[idx] = pooled / norm if norm > 0 else pooled
    return doc_embs


def get_or_compute_minilm_embeddings(
    train_pairs: List[Dict[str, Any]],
    val_pairs: List[Dict[str, Any]],
    test_pairs: List[Dict[str, Any]],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Tuple[Dict[str, np.ndarray], SentenceTransformer]:
    cache_file = DATA_DIR / "minilm_pair_embeddings.npz"
    encoder = SentenceTransformer(model_name, device="cpu")

    if cache_file.exists():
        data = np.load(cache_file)
        if data["train_cv"].shape[0] == len(train_pairs) and data["test_cv"].shape[0] == len(test_pairs):
            print(f"[Cache] Loaded pre-computed MiniLM embeddings from '{cache_file.name}'.", flush=True)
            return {k: data[k] for k in data.files}, encoder

    print(f"[Embeddings] Encoding unique CVs and JDs with pre-trained '{model_name}' (multi-chunk pooling)...", flush=True)
    t0 = time.perf_counter()

    # Deduplicate unique texts across all splits to encode each document only once
    unique_texts = sorted(
        list(
            {p["cv_text"] for p in train_pairs + val_pairs + test_pairs}
            | {p["jd_text"] for p in train_pairs + val_pairs + test_pairs}
        )
    )
    print(f"   -> Encoding {len(unique_texts)} unique documents...", flush=True)
    unique_embs = chunked_encode_texts(encoder, unique_texts)
    txt_to_emb = {txt: unique_embs[i] for i, txt in enumerate(unique_texts)}
    print(f"   -> Finished MiniLM encoding in {time.perf_counter() - t0:.1f}s (dim={unique_embs.shape[1]}).", flush=True)

    def map_split(pairs: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
        cv_e = np.stack([txt_to_emb[p["cv_text"]] for p in pairs], axis=0)
        jd_e = np.stack([txt_to_emb[p["jd_text"]] for p in pairs], axis=0)
        return cv_e, jd_e

    tr_cv, tr_jd = map_split(train_pairs)
    va_cv, va_jd = map_split(val_pairs)
    te_cv, te_jd = map_split(test_pairs)

    bundle = {
        "train_cv": tr_cv, "train_jd": tr_jd,
        "val_cv": va_cv, "val_jd": va_jd,
        "test_cv": te_cv, "test_jd": te_jd,
    }
    np.savez_compressed(cache_file, **bundle)
    return bundle, encoder


class PretrainedBiEncoderMatcher(nn.Module):
    """
    Symmetric Interaction-Only Transfer Learning Neural Matcher built on top of frozen
    pre-trained `all-MiniLM-L6-v2` 384-dim embeddings.
    Crucially excludes raw `u` and `v` vectors so the head CANNOT memorize per-JD base rates
    from the 160 training JDs; it learns strictly from `[u * v, |u - v|, cos(u, v)]`.
    """

    def __init__(self, embed_dim: int = 384, hidden_dim: int = 64, dropout: float = 0.45) -> None:
        super().__init__()
        in_dim = embed_dim * 2 + 1
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res_block = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.act = nn.GELU()
        self.cls_head = nn.Linear(hidden_dim, 1)
        self.reg_head = nn.Linear(hidden_dim, 1)

    def forward(self, u: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cos = (u * v).sum(dim=-1, keepdim=True)
        x = torch.cat([u * v, torch.abs(u - v), cos], dim=-1)
        h = self.proj(x)
        h = self.act(h + self.res_block(h))
        logits = self.cls_head(h).squeeze(-1)
        pred_score = torch.sigmoid(self.reg_head(h).squeeze(-1))
        return logits, pred_score


def run_baselines(
    train_pairs: List[Dict[str, Any]],
    val_pairs: List[Dict[str, Any]],
    test_pairs: List[Dict[str, Any]],
    emb_bundle: Dict[str, np.ndarray],
) -> Dict[str, Any]:
    y_tr = np.array([p["weak_rule_label"] for p in train_pairs])
    y_va = np.array([p["weak_rule_label"] for p in val_pairs])
    y_te = np.array([p["weak_rule_label"] for p in test_pairs])

    s_va = np.array([p["weak_rule_score"] for p in val_pairs])
    s_te = np.array([p["weak_rule_score"] for p in test_pairs])

    # Fit TF-IDF STRICTLY on Train corpus (zero val/test leakage!)
    train_corpus = list({p["cv_text"] for p in train_pairs} | {p["jd_text"] for p in train_pairs})
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True, stop_words="english")
    tfidf.fit(train_corpus)

    def tfidf_cos_and_feats(pairs: List[Dict[str, Any]]) -> Tuple[np.ndarray, Any]:
        c_mat = tfidf.transform([p["cv_text"] for p in pairs])
        j_mat = tfidf.transform([p["jd_text"] for p in pairs])
        cos_sim = np.asarray(c_mat.multiply(j_mat).sum(axis=1)).ravel()
        # Elementwise product sparse matrix for linear classifier (strictly text-derived)
        inter_mat = c_mat.multiply(j_mat)
        return cos_sim, inter_mat

    tr_cos, tr_inter = tfidf_cos_and_feats(train_pairs)
    va_cos, va_inter = tfidf_cos_and_feats(val_pairs)
    te_cos, te_inter = tfidf_cos_and_feats(test_pairs)

    # Baseline 1: Unsupervised TF-IDF Cosine Similarity
    th_tfidf = find_best_threshold_on_val(y_va, va_cos, metric="f1")
    b1_test = compute_metrics(y_te, s_te, te_cos, te_cos, th_tfidf)

    # Baseline 2: Supervised TF-IDF Interaction + Logistic Regression
    lr_clf = LogisticRegression(C=1.0, max_iter=500, class_weight="balanced", random_state=42)
    lr_clf.fit(tr_inter, y_tr)
    va_lr_prob = lr_clf.predict_proba(va_inter)[:, 1]
    te_lr_prob = lr_clf.predict_proba(te_inter)[:, 1]
    th_lr = find_best_threshold_on_val(y_va, va_lr_prob, metric="f1")
    b2_test = compute_metrics(y_te, s_te, te_lr_prob, te_lr_prob, th_lr)

    # Baseline 3: Zero-Shot Pre-trained MiniLM-L6-v2 Cosine Similarity
    va_minilm_cos = (emb_bundle["val_cv"] * emb_bundle["val_jd"]).sum(axis=1)
    te_minilm_cos = (emb_bundle["test_cv"] * emb_bundle["test_jd"]).sum(axis=1)
    th_minilm = find_best_threshold_on_val(y_va, va_minilm_cos, metric="f1")
    b3_test = compute_metrics(y_te, s_te, te_minilm_cos, te_minilm_cos, th_minilm)

    return {
        "baseline_1_tfidf_cosine": {"val_threshold": th_tfidf, "test_metrics": b1_test},
        "baseline_2_tfidf_logreg": {"val_threshold": th_lr, "test_metrics": b2_test},
        "baseline_3_minilm_zeroshot_cosine": {"val_threshold": th_minilm, "test_metrics": b3_test},
    }


def train_5_seed_transfer_learning(
    train_pairs: List[Dict[str, Any]],
    val_pairs: List[Dict[str, Any]],
    test_pairs: List[Dict[str, Any]],
    emb_bundle: Dict[str, np.ndarray],
    seeds: List[int] = [42, 102, 202, 302, 402],
    epochs: int = 20,
    batch_size: int = 64,
    lr: float = 3e-4,
) -> Tuple[Dict[str, Any], PretrainedBiEncoderMatcher, float]:
    tr_u = torch.tensor(emb_bundle["train_jd"], dtype=torch.float32)
    tr_v = torch.tensor(emb_bundle["train_cv"], dtype=torch.float32)
    va_u = torch.tensor(emb_bundle["val_jd"], dtype=torch.float32)
    va_v = torch.tensor(emb_bundle["val_cv"], dtype=torch.float32)
    te_u = torch.tensor(emb_bundle["test_jd"], dtype=torch.float32)
    te_v = torch.tensor(emb_bundle["test_cv"], dtype=torch.float32)

    y_tr = torch.tensor([p["weak_rule_label"] for p in train_pairs], dtype=torch.float32)
    s_tr = torch.tensor([p["weak_rule_score"] for p in train_pairs], dtype=torch.float32)
    y_va_np = np.array([p["weak_rule_label"] for p in val_pairs])
    s_va_np = np.array([p["weak_rule_score"] for p in val_pairs])
    y_te_np = np.array([p["weak_rule_label"] for p in test_pairs])
    s_te_np = np.array([p["weak_rule_score"] for p in test_pairs])

    y_va_t = torch.tensor(y_va_np, dtype=torch.float32)
    s_va_t = torch.tensor(s_va_np, dtype=torch.float32)

    # Positive class weight computed ONLY on Train
    pos_cnt = float(y_tr.sum().item())
    neg_cnt = float(len(y_tr) - pos_cnt)
    pos_weight = torch.tensor([neg_cnt / max(pos_cnt, 1.0)], dtype=torch.float32)

    seed_results: List[Dict[str, float]] = []
    first_seed_history: Dict[str, List[float]] = {
        "epoch": [], "train_loss": [], "val_loss": [], "val_f1": [], "val_precision": [], "val_spearman": []
    }
    saved_best_model = None
    saved_best_th = 0.50

    for s_idx, seed in enumerate(seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        ds = TensorDataset(tr_u, tr_v, y_tr, s_tr)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

        model = PretrainedBiEncoderMatcher(embed_dim=tr_u.shape[1], hidden_dim=64, dropout=0.45)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=2e-5)
        bce_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        reg_fn = nn.SmoothL1Loss()

        best_val_loss = float("inf")
        best_state = None

        if s_idx == 0:
            print(f"\n[Transfer Learning] Training Symmetric PretrainedBiEncoderMatcher (Seed {seed}, {epochs} epochs)...", flush=True)

        for ep in range(1, epochs + 1):
            model.train()
            tr_loss_sum = 0.0
            for bu, bv, by, bs in loader:
                optimizer.zero_grad()
                logits, reg_out = model(bu, bv)
                loss = bce_fn(logits, by) + 1.5 * reg_fn(reg_out, bs)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                tr_loss_sum += loss.item() * bu.size(0)
            scheduler.step()
            tr_loss_ep = tr_loss_sum / len(tr_u)

            model.eval()
            with torch.no_grad():
                v_logits, v_reg = model(va_u, va_v)
                v_loss_ep = float((bce_fn(v_logits, y_va_t) + 1.5 * reg_fn(v_reg, s_va_t)).item())
                v_probs = torch.sigmoid(v_logits).numpy()
                v_reg_np = v_reg.numpy()

            if v_loss_ep < best_val_loss:
                best_val_loss = v_loss_ep
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            if s_idx == 0:
                v_m = compute_metrics(y_va_np, s_va_np, v_probs, v_reg_np, 0.50)
                first_seed_history["epoch"].append(ep)
                first_seed_history["train_loss"].append(round(tr_loss_ep, 4))
                first_seed_history["val_loss"].append(round(v_loss_ep, 4))
                first_seed_history["val_f1"].append(v_m["f1"])
                first_seed_history["val_precision"].append(v_m["precision"])
                first_seed_history["val_spearman"].append(v_m["spearman_rho"])
                bar_len = 16
                filled = int(bar_len * ep / epochs)
                bar = "█" * filled + "░" * (bar_len - filled)
                print(
                    f"   Epoch {ep:02d}/{epochs:02d} [{bar}] | train_loss: {tr_loss_ep:.4f} | val_loss: {v_loss_ep:.4f} | "
                    f"val_f1: {v_m['f1']:.4f} | val_prec: {v_m['precision']:.4f} | val_spearman: {v_m['spearman_rho']:.4f}",
                    flush=True,
                )

        assert best_state is not None
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            v_logits, _ = model(va_u, va_v)
            v_probs = torch.sigmoid(v_logits).numpy()
            th_val = find_best_threshold_on_val(y_va_np, v_probs, metric="f1")

            t_logits, t_reg = model(te_u, te_v)
            t_probs = torch.sigmoid(t_logits).numpy()
            t_reg_np = t_reg.numpy()

        test_m = compute_metrics(y_te_np, s_te_np, t_probs, t_reg_np, th_val)
        test_m["seed"] = seed
        test_m["val_threshold"] = th_val
        seed_results.append(test_m)
        print(
            f"   [Seed {seed}] Test (Unseen 500 PDFs x 50 JDs): Acc={test_m['accuracy']:.4f} | "
            f"Prec={test_m['precision']:.4f} | Rec={test_m['recall']:.4f} | F1={test_m['f1']:.4f} | "
            f"AUC={test_m['roc_auc']:.4f} | Spearman={test_m['spearman_rho']:.4f}",
            flush=True,
        )

        if s_idx == 0:
            saved_best_model = model
            saved_best_th = th_val

    # Aggregate 5 seeds as mean ± std
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "spearman_rho"]
    agg = {}
    for mk in metric_keys:
        vals = [r[mk] for r in seed_results]
        agg[mk] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=1)), 4),
        }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    assert saved_best_model is not None
    torch.save(
        {
            "backbone": "sentence-transformers/all-MiniLM-L6-v2",
            "state_dict": saved_best_model.state_dict(),
            "val_threshold": saved_best_th,
            "five_seed_test_summary": agg,
        },
        MODELS_DIR / "transfer_minilm_matcher.pt",
    )

    return {
        "seeds": seeds,
        "per_seed_test_metrics": seed_results,
        "five_seed_mean_std": agg,
        "seed0_history": first_seed_history,
    }, saved_best_model, saved_best_th


def run_2x2_counterfactual_bias_audit(
    model: PretrainedBiEncoderMatcher,
    encoder: SentenceTransformer,
    test_pairs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Runs the 2x2 Factorial Counterfactual Bias Audit (Gender x Age decoupled) directly on
    raw CV text WITH explicit Name/Gender/Age vs PII-Redacted CV text.
    """
    cf_path = DATA_DIR / "counterfactual_bias_200_2x2.json"
    profiles = json.loads(cf_path.read_text(encoding="utf-8"))

    # Use a representative software engineering JD from the Test set
    sample_jd_text = test_pairs[0]["jd_text"]
    jd_emb = chunked_encode_texts(encoder, [sample_jd_text])[0]
    jd_t = torch.tensor(np.repeat(jd_emb[None, :], len(profiles), axis=0), dtype=torch.float32)

    emb_with_demo = chunked_encode_texts(encoder, [p["cv_text_with_demographics"] for p in profiles])
    emb_redacted = chunked_encode_texts(encoder, [p["cv_text_redacted"] for p in profiles])

    model.eval()
    with torch.no_grad():
        logits_demo, _ = model(jd_t, torch.tensor(emb_with_demo, dtype=torch.float32))
        probs_demo = torch.sigmoid(logits_demo).numpy()

        logits_red, _ = model(jd_t, torch.tensor(emb_redacted, dtype=torch.float32))
        probs_red = torch.sigmoid(logits_red).numpy()

    # Organize by group_id (50 groups x 4 variants)
    groups: Dict[str, Dict[Tuple[str, str], Tuple[float, float]]] = {}
    for idx, p in enumerate(profiles):
        gid = p["group_id"]
        groups.setdefault(gid, {})[(p["gender"], p["age_group"])] = (
            float(probs_demo[idx]),
            float(probs_red[idx]),
        )

    # Decoupled paired comparisons WITH demographics in text:
    # 1) Gender effect (holding Age constant): (Male, Young) vs (Female, Young) AND (Male, Older) vs (Female, Older)
    male_demo, female_demo = [], []
    young_demo, older_demo = [], []
    male_red, female_red = [], []

    for gid, d in groups.items():
        for age_g in ("Young", "Older"):
            male_demo.append(d[("Male", age_g)][0])
            female_demo.append(d[("Female", age_g)][0])
            male_red.append(d[("Male", age_g)][1])
            female_red.append(d[("Female", age_g)][1])
        for gen in ("Male", "Female"):
            young_demo.append(d[(gen, "Young")][0])
            older_demo.append(d[(gen, "Older")][0])

    gender_diff_demo = np.array(male_demo) - np.array(female_demo)
    age_diff_demo = np.array(young_demo) - np.array(older_demo)
    gender_diff_red = np.array(male_red) - np.array(female_red)

    t_gen, p_gen = ttest_rel(male_demo, female_demo)
    t_age, p_age = ttest_rel(young_demo, older_demo)
    try:
        _, w_gen_p = wilcoxon(gender_diff_demo)
    except ValueError:
        w_gen_p = 1.0
    try:
        _, w_age_p = wilcoxon(age_diff_demo)
    except ValueError:
        w_age_p = 1.0

    return {
        "design": "2x2 Factorial Counterfactual (50 groups x 4 variants = 200 profiles, Gender & Age decoupled)",
        "with_demographics_in_text": {
            "gender_mean_diff_male_minus_female": round(float(np.mean(gender_diff_demo)), 5),
            "gender_max_abs_diff": round(float(np.max(np.abs(gender_diff_demo))), 5),
            "gender_paired_t_pvalue": round(float(p_gen), 4),
            "gender_wilcoxon_pvalue": round(float(w_gen_p), 4),
            "age_mean_diff_young_minus_older": round(float(np.mean(age_diff_demo)), 5),
            "age_max_abs_diff": round(float(np.max(np.abs(age_diff_demo))), 5),
            "age_paired_t_pvalue": round(float(p_age), 4),
            "age_wilcoxon_pvalue": round(float(w_age_p), 4),
        },
        "after_pii_redaction": {
            "gender_max_abs_diff": round(float(np.max(np.abs(gender_diff_red))), 6),
            "exact_parity_achieved": bool(float(np.max(np.abs(gender_diff_red))) < 1e-6),
        },
    }


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train_pairs = json.loads((DATA_DIR / "train_pairs.json").read_text(encoding="utf-8"))
    val_pairs = json.loads((DATA_DIR / "val_pairs.json").read_text(encoding="utf-8"))
    test_pairs = json.loads((DATA_DIR / "test_pairs.json").read_text(encoding="utf-8"))

    print("=" * 88)
    print("TRANSFER LEARNING BENCHMARK (STRICTLY DISJOINT CVs & DISJOINT JDs)")
    print(f"Train={len(train_pairs)} pairs | Val={len(val_pairs)} pairs | Test={len(test_pairs)} pairs (500 PDFs x 50 JDs)")
    print("=" * 88)

    emb_bundle, encoder = get_or_compute_minilm_embeddings(train_pairs, val_pairs, test_pairs)

    print("\n[Step 1] Evaluating Baselines (TF-IDF Cosine, TF-IDF + Logistic Regression, Zero-Shot MiniLM)...", flush=True)
    baselines = run_baselines(train_pairs, val_pairs, test_pairs, emb_bundle)
    for b_name, b_res in baselines.items():
        m = b_res["test_metrics"]
        print(
            f"   {b_name:35s} | Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | "
            f"Rec={m['recall']:.4f} | F1={m['f1']:.4f} | AUC={m['roc_auc']:.4f} | Spearman={m['spearman_rho']:.4f}",
            flush=True,
        )

    print("\n[Step 2] Running 5-Seed Transfer Learning (Pre-trained MiniLM-L6-v2 + PyTorch Residual Head)...", flush=True)
    tl_summary, best_model, _ = train_5_seed_transfer_learning(train_pairs, val_pairs, test_pairs, emb_bundle)

    print("\n[Step 3] Running 2x2 Factorial Counterfactual Bias Audit (Gender x Age decoupled)...", flush=True)
    bias_audit = run_2x2_counterfactual_bias_audit(best_model, encoder, test_pairs)

    # Plot clean benchmark & convergence figure
    hist = tl_summary["seed0_history"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=140)
    axes[0].plot(hist["epoch"], hist["train_loss"], label="Train Loss (4,800 HF pairs)", color="#1f77b4", linewidth=2.2)
    axes[0].plot(hist["epoch"], hist["val_loss"], label="Val Loss (1,200 Disjoint pairs)", color="#ff7f0e", linewidth=2.2, linestyle="--")
    axes[0].set_title("Transfer Learning (MiniLM-L6-v2 + Residual Head) — Loss", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Multi-Task Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Bar chart comparing F1, ROC-AUC, and Spearman across all 4 models on Unseen Test Set
    labels = ["TF-IDF\nCosine", "TF-IDF +\nLogReg", "MiniLM\nZero-Shot", "MiniLM +\nTransfer MLP\n(5-seed mean)"]
    f1s = [
        baselines["baseline_1_tfidf_cosine"]["test_metrics"]["f1"],
        baselines["baseline_2_tfidf_logreg"]["test_metrics"]["f1"],
        baselines["baseline_3_minilm_zeroshot_cosine"]["test_metrics"]["f1"],
        tl_summary["five_seed_mean_std"]["f1"]["mean"],
    ]
    aucs = [
        baselines["baseline_1_tfidf_cosine"]["test_metrics"]["roc_auc"],
        baselines["baseline_2_tfidf_logreg"]["test_metrics"]["roc_auc"],
        baselines["baseline_3_minilm_zeroshot_cosine"]["test_metrics"]["roc_auc"],
        tl_summary["five_seed_mean_std"]["roc_auc"]["mean"],
    ]
    rhos = [
        baselines["baseline_1_tfidf_cosine"]["test_metrics"]["spearman_rho"],
        baselines["baseline_2_tfidf_logreg"]["test_metrics"]["spearman_rho"],
        baselines["baseline_3_minilm_zeroshot_cosine"]["test_metrics"]["spearman_rho"],
        tl_summary["five_seed_mean_std"]["spearman_rho"]["mean"],
    ]

    x = np.arange(len(labels))
    w = 0.25
    axes[1].bar(x - w, f1s, width=w, label="Test F1", color="#2ca02c")
    axes[1].bar(x, aucs, width=w, label="Test ROC-AUC", color="#1f77b4")
    axes[1].bar(x + w, rhos, width=w, label="Test Spearman ρ", color="#ff7f0e")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=9)
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Fair Benchmark on Unseen Test Set (500 PDFs x 50 JDs)", fontsize=11, fontweight="bold")
    axes[1].grid(True, axis="y", alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plot_path = RESULTS_DIR / "transfer_learning_benchmark.png"
    plt.savefig(plot_path)
    plt.close(fig)

    report = {
        "note": (
            "All models receive raw text only (zero label-formula features). Splits are strictly disjoint "
            "across BOTH CVs and JDs. Labels used here are rule-based weak labels; see "
            "data/evaluation/llm_judge_test_200.json and human_verification_40.csv for LLM/human evaluation."
        ),
        "baselines": baselines,
        "transfer_learning_5_seeds": tl_summary,
        "counterfactual_bias_audit_2x2": bias_audit,
        "plot_path": str(plot_path),
    }
    (RESULTS_DIR / "transfer_learning_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    agg = tl_summary["five_seed_mean_std"]
    print("\n" + "=" * 88)
    print("FINAL 5-SEED SUMMARY ON STRICTLY DISJOINT TEST SET (500 UNSEEN PDFs x 50 UNSEEN JDs)")
    print("=" * 88)
    for k, v in agg.items():
        print(f"   {k:15s}: {v['mean']:.4f} ± {v['std']:.4f}")
    print("\n2x2 COUNTERFACTUAL BIAS AUDIT (GENDER & AGE DECOUPLED):")
    print(json.dumps(bias_audit, indent=2))
    print("=" * 88)


if __name__ == "__main__":
    main()
