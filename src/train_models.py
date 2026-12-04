"""Train the ML models used in the project.

1. User taste model   - predict favourite genre from demographics + habits.
2. Track popularity   - predict Spotify popularity from audio features.
3. Track genre model  - recognise playlist genre from sound alone.
4. Track clustering   - segment the catalogue with KMeans.

Artifacts land in models/, metrics in reports/model_metrics.json.

Run:  python -m src.train_models
"""
from __future__ import annotations

import json
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    AUDIO_FEATURES,
    CLEAN_TRACKS,
    CLEAN_USERS,
    FIGURES,
    METRICS_FILE,
    ML_GENRES,
    MODELS,
    RANDOM_STATE,
    TABLES,
    TRACK_GENRES,
    ensure_dirs,
)
from src.features import (
    AUDIO_ONLY,
    TRACK_CATEGORICAL,
    TRACK_NUMERIC,
    USER_CATEGORICAL,
    USER_NUMERIC,
    audio_feature_frame,
    track_feature_frame,
    user_feature_frame,
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 150, "savefig.bbox": "tight",
                     "axes.titleweight": "bold", "font.family": "DejaVu Sans"})
GREEN = "#1DB954"
DARK = "#191414"


def save_fig(fig, name: str) -> None:
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    print(f"  figure -> {name}.png")


def build_preprocessor(categorical: list[str], numeric: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01,
                                  sparse_output=False), categorical),
            ("num", StandardScaler(), numeric),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


# --------------------------------------------------------------------------
# 1. user taste model
# --------------------------------------------------------------------------
def train_user_genre(users: pd.DataFrame) -> dict:
    print("\n[1/5] user taste classifier")
    df = users[users["genre_primary"].isin(ML_GENRES)].copy()
    X = user_feature_frame(df)
    y = df["genre_primary"].astype(str)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    pipe = Pipeline([
        ("prep", build_preprocessor(USER_CATEGORICAL, USER_NUMERIC)),
        ("clf", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, max_features="sqrt",
            n_jobs=-1, random_state=RANDOM_STATE,
        )),
    ])
    t0 = time.time()
    pipe.fit(X_tr, y_tr)
    fit_s = round(time.time() - t0, 1)

    pred = pipe.predict(X_te)
    proba = pipe.predict_proba(X_te)
    labels = list(pipe.classes_)

    baseline = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    base_pred = baseline.predict(X_te)
    base_acc = accuracy_score(y_te, base_pred)
    base_macro_f1 = f1_score(y_te, base_pred, average="macro")

    acc = accuracy_score(y_te, pred)
    mac = f1_score(y_te, pred, average="macro")
    scores = {
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_te, pred)), 4),
        "macro_f1": round(float(mac), 4),
        "weighted_f1": round(float(f1_score(y_te, pred, average="weighted")), 4),
        "baseline_accuracy": round(float(base_acc), 4),
        "baseline_macro_f1": round(float(base_macro_f1), 4),
        "accuracy_lift_pp": round(float((acc - base_acc) * 100), 2),
        "macro_f1_lift_pct": round(float((mac / base_macro_f1 - 1) * 100), 1),
        "fit_seconds": fit_s,
    }

    # confusion matrix
    cm = confusion_matrix(y_te, pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(8.6, 6.6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Greens", xticklabels=labels,
                yticklabels=labels, cbar_kws={"label": "share of true class"}, ax=ax)
    ax.set_xlabel("Predicted genre")
    ax.set_ylabel("True genre")
    ax.set_title("User taste model — normalised confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    save_fig(fig, "30_user_genre_confusion")

    # feature importance
    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=names)
    imp = imp.sort_values(ascending=False)
    top = imp.head(18)
    pd.DataFrame({"feature": top.index, "importance": top.round(4).values}).to_csv(
        TABLES / "30_user_genre_importance.csv", index=False, encoding="utf-8")

    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    sns.barplot(x=top.values, y=top.index, color=GREEN, ax=ax)
    ax.set_title("What predicts a user's favourite genre?")
    ax.set_xlabel("Random-forest importance")
    ax.set_ylabel("")
    save_fig(fig, "31_user_genre_importance")

    per_class = pd.DataFrame(
        classification_report(y_te, pred, output_dict=True, zero_division=0)
    ).T.loc[labels, ["precision", "recall", "f1-score", "support"]].round(3)
    per_class.to_csv(TABLES / "31_user_genre_per_class.csv", encoding="utf-8")

    joblib.dump({"pipeline": pipe, "classes": labels, "features": USER_CATEGORICAL + USER_NUMERIC},
                MODELS / "user_genre_model.joblib", compress=3)

    return {
        "task": "predict favourite genre from demographics + listening habits",
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "classes": labels,
        "scores": scores,
        "top_features": imp.head(6).round(3).to_dict(),
    }


# --------------------------------------------------------------------------
# 2. track popularity
# --------------------------------------------------------------------------
def train_popularity(tracks: pd.DataFrame) -> dict:
    print("\n[2/4] track popularity regressor")
    X = track_feature_frame(tracks)
    y = tracks["track_popularity"].astype(float)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    pipe = Pipeline([
        ("prep", build_preprocessor(TRACK_CATEGORICAL, TRACK_NUMERIC)),
        ("reg", GradientBoostingRegressor(
            n_estimators=350, learning_rate=0.05, max_depth=4,
            subsample=0.85, random_state=RANDOM_STATE,
        )),
    ])
    t0 = time.time()
    pipe.fit(X_tr, y_tr)
    fit_s = round(time.time() - t0, 1)

    pred = pipe.predict(X_te)
    base = DummyRegressor(strategy="mean").fit(X_tr, y_tr)
    base_pred = base.predict(X_te)

    scores = {
        "r2": round(float(r2_score(y_te, pred)), 4),
        "mae": round(float(mean_absolute_error(y_te, pred)), 2),
        "rmse": round(float(np.sqrt(mean_squared_error(y_te, pred))), 2),
        "baseline_mae": round(float(mean_absolute_error(y_te, base_pred)), 2),
        "fit_seconds": fit_s,
    }

    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["reg"].feature_importances_, index=names).sort_values(
        ascending=False)
    pd.DataFrame({"feature": imp.index, "importance": imp.round(4).values}).to_csv(
        TABLES / "32_popularity_importance.csv", index=False, encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8),
                             gridspec_kw={"width_ratios": [1.4, 1]})
    axes[0].scatter(y_te, pred, s=6, alpha=0.25, color=GREEN, edgecolors="none")
    axes[0].plot([0, 100], [0, 100], color=DARK, ls="--", lw=1)
    axes[0].set_xlim(0, 100); axes[0].set_ylim(0, 100)
    axes[0].set_title("Predicted vs actual track popularity")
    axes[0].set_xlabel("Actual popularity"); axes[0].set_ylabel("Predicted popularity")

    top = imp.head(10)
    sns.barplot(x=top.values, y=top.index, color=DARK, ax=axes[1])
    axes[1].set_title("Drivers of popularity")
    axes[1].set_xlabel("Importance"); axes[1].set_ylabel("")
    save_fig(fig, "32_popularity_model")

    joblib.dump({"pipeline": pipe, "features": TRACK_NUMERIC + TRACK_CATEGORICAL},
                MODELS / "track_popularity_model.joblib", compress=3)

    return {
        "task": "predict track popularity (0-100) from audio features + genre",
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "scores": scores,
        "top_features": imp.head(6).round(3).to_dict(),
    }


# --------------------------------------------------------------------------
# 3. hit / flop classifier
# --------------------------------------------------------------------------
def train_hits(tracks: pd.DataFrame) -> dict:
    print("\n[3/5] hit vs flop classifier")
    X = track_feature_frame(tracks)
    y = (tracks["track_popularity"] >= 70).astype(int)
    print(f"  hit rate: {y.mean():.1%}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    pipe = Pipeline([
        ("prep", build_preprocessor(TRACK_CATEGORICAL, TRACK_NUMERIC)),
        ("clf", RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, max_features="sqrt",
            n_jobs=-1, random_state=RANDOM_STATE,
        )),
    ])
    t0 = time.time()
    pipe.fit(X_tr, y_tr)
    fit_s = round(time.time() - t0, 1)

    proba = pipe.predict_proba(X_te)[:, 1]
    pred = (proba >= 0.5).astype(int)
    base_rate = float(y_te.mean())
    base_pred = (np.full(len(y_te), base_rate) >= 0.5).astype(int)

    scores = {
        "roc_auc": round(float(roc_auc_score(y_te, proba)), 4),
        "average_precision": round(float(average_precision_score(y_te, proba)), 4),
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "baseline_accuracy": round(float(accuracy_score(y_te, base_pred)), 4),
        "hit_rate_test": round(base_rate, 4),
        "fit_seconds": fit_s,
    }

    fpr, tpr, _ = roc_curve(y_te, proba)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8),
                             gridspec_kw={"width_ratios": [1, 1.2]})
    axes[0].plot(fpr, tpr, color=GREEN, lw=2.2,
                 label=f"AUC = {scores['roc_auc']:.3f}")
    axes[0].plot([0, 1], [0, 1], color=DARK, ls="--", lw=1)
    axes[0].set_title("Hit classifier — ROC curve")
    axes[0].set_xlabel("False positive rate"); axes[0].set_ylabel("True positive rate")
    axes[0].legend(loc="lower right")

    names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(pipe.named_steps["clf"].feature_importances_, index=names).sort_values(
        ascending=False)
    pd.DataFrame({"feature": imp.index, "importance": imp.round(4).values}).to_csv(
        TABLES / "31b_hit_importance.csv", index=False, encoding="utf-8")
    top = imp.head(10)
    sns.barplot(x=top.values, y=top.index, color=DARK, ax=axes[1])
    axes[1].set_title("Signals of a hit (popularity ≥ 70)")
    axes[1].set_xlabel("Importance"); axes[1].set_ylabel("")
    save_fig(fig, "32b_hit_model")

    joblib.dump({"pipeline": pipe, "features": TRACK_NUMERIC + TRACK_CATEGORICAL},
                MODELS / "track_hit_model.joblib", compress=3)
    return {
        "task": "classify a track as a hit (popularity >= 70)",
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "scores": scores,
        "top_features": imp.head(6).round(3).to_dict(),
    }


# --------------------------------------------------------------------------
# 4. genre from audio
# --------------------------------------------------------------------------
def train_track_genre(tracks: pd.DataFrame) -> dict:
    print("\n[4/5] track genre classifier")
    X = audio_feature_frame(tracks)
    y = tracks["playlist_genre"].astype(str)

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, max_features="sqrt",
        n_jobs=-1, random_state=RANDOM_STATE,
    )
    t0 = time.time()
    model.fit(X_tr, y_tr)
    fit_s = round(time.time() - t0, 1)

    pred = model.predict(X_te)
    base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    base_acc = accuracy_score(y_te, base.predict(X_te))

    labels = sorted(y.unique())
    scores = {
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_te, pred)), 4),
        "macro_f1": round(float(f1_score(y_te, pred, average="macro")), 4),
        "baseline_accuracy": round(float(base_acc), 4),
        "fit_seconds": fit_s,
    }

    cm = confusion_matrix(y_te, pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Greens", xticklabels=labels,
                yticklabels=labels, cbar_kws={"label": "share of true class"}, ax=ax)
    ax.set_xlabel("Predicted genre"); ax.set_ylabel("True genre")
    ax.set_title("Genre recognition from audio features")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    save_fig(fig, "33_genre_confusion")

    imp = pd.Series(model.feature_importances_, index=AUDIO_ONLY).sort_values(ascending=False)
    pd.DataFrame({"feature": imp.index, "importance": imp.round(4).values}).to_csv(
        TABLES / "33_genre_audio_importance.csv", index=False, encoding="utf-8")

    joblib.dump({"model": model, "features": AUDIO_ONLY, "classes": labels},
                MODELS / "track_genre_model.joblib", compress=3)
    return {
        "task": "recognise playlist genre from audio features",
        "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
        "scores": scores,
        "top_features": imp.head(6).round(3).to_dict(),
    }


# --------------------------------------------------------------------------
# 5. clustering
# --------------------------------------------------------------------------
def train_clusters(tracks: pd.DataFrame) -> dict:
    print("\n[5/5] catalogue clustering")
    feats = tracks[AUDIO_FEATURES].copy()
    scaler = StandardScaler().fit(feats)
    Xs = scaler.transform(feats)

    k = 5
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    labels = km.labels_

    sample_idx = np.random.default_rng(RANDOM_STATE).choice(
        len(Xs), size=min(6000, len(Xs)), replace=False)
    sil = float(silhouette_score(Xs[sample_idx], labels[sample_idx]))

    tagged = tracks.assign(cluster=labels)
    prof = tagged.groupby("cluster").agg(
        tracks=("track_id", "count"),
        popularity=("track_popularity", "mean"),
        danceability=("danceability", "mean"),
        energy=("energy", "mean"),
        valence=("valence", "mean"),
        acousticness=("acousticness", "mean"),
        instrumentalness=("instrumentalness", "mean"),
        tempo=("tempo", "mean"),
        duration_min=("duration_min", "mean"),
    ).round(2)
    dominant = tagged.groupby("cluster")["playlist_genre"].agg(
        lambda s: s.value_counts().idxmax())
    prof["dominant_genre"] = dominant
    prof["label"] = [
        f"{row.dominant_genre.upper()} · energy {row.energy:.2f} · valence {row.valence:.2f}"
        for row in prof.itertuples()
    ]
    prof.to_csv(TABLES / "34_cluster_profiles.csv", encoding="utf-8")
    pd.DataFrame({"track_id": tracks["track_id"], "cluster": labels}).to_csv(
        TABLES / "35_track_clusters.csv", index=False, encoding="utf-8")

    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(Xs)
    xy = pca.transform(Xs)
    plot_idx = sample_idx
    fig, ax = plt.subplots(figsize=(9, 6.2))
    palette = ["#1DB954", "#191414", "#535353", "#7BD88F", "#B3B3B3"]
    for c in range(k):
        m = labels[plot_idx] == c
        ax.scatter(xy[plot_idx][m, 0], xy[plot_idx][m, 1], s=7, alpha=0.55,
                   color=palette[c], label=f"C{c} · {dominant.iloc[c]}")
    ax.set_title("Spotify catalogue segments (PCA of audio features)")
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.legend(markerscale=2.5, fontsize=9, loc="best")
    save_fig(fig, "34_clusters_pca")

    joblib.dump({"kmeans": km, "scaler": scaler, "pca": pca,
                 "features": AUDIO_FEATURES, "profile": prof},
                MODELS / "track_clusters.joblib", compress=3)

    return {
        "task": "segment tracks by audio features",
        "k": k,
        "silhouette": round(sil, 4),
        "clusters": prof.reset_index().to_dict(orient="records"),
    }


# --------------------------------------------------------------------------
def main() -> None:
    ensure_dirs()
    users = pd.read_csv(CLEAN_USERS, low_memory=False)
    tracks = pd.read_csv(CLEAN_TRACKS)

    results = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "models": {},
        "headline": ["track_genre_classifier", "track_popularity_regressor", "track_hit_classifier"],
    }
    results["models"]["user_genre_classifier"] = train_user_genre(users)
    results["models"]["track_popularity_regressor"] = train_popularity(tracks)
    results["models"]["track_hit_classifier"] = train_hits(tracks)
    results["models"]["track_genre_classifier"] = train_track_genre(tracks)
    results["models"]["track_clusters"] = train_clusters(tracks)

    results["comment"] = (
        "The taste model barely beats the majority-class baseline: in this survey, "
        "favourite genre is almost independent of gender, age and habits (a useful "
        "negative result — recommend from behaviour, not demographics). "
        "Audio features identify playlist genre well (~3x the baseline) and flag "
        "likely hits with solid ROC-AUC, but they explain only ~20% of popularity "
        "variance: hits come from artist, playlist placement and marketing."
    )

    METRICS_FILE.write_text(json.dumps(results, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    print("\n" + "=" * 64)
    for name, block in results["models"].items():
        payload = block.get("scores") or {k: block[k] for k in ("k", "silhouette") if k in block}
        print(f"{name}: {json.dumps(payload, ensure_ascii=False)}")
    print("=" * 64)


if __name__ == "__main__":
    main()
