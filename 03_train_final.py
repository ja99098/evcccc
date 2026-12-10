"""
Step 3 - Train the final SOH models, test them, and export everything the web app needs.

Two models are trained with the same method:
  main  - 9 charge-curve features + the BMS cycle counter (cycle_efc)       -> used when the history is known
  curve - the 9 charge-curve features only                                  -> fallback for a second-hand battery
                                                                               whose cycle count is unknown

Outputs (in <out_dir>):
  soh_model.json, soh_model_curve.json - gradient-boosted trees for in-browser inference + metadata
  oof_predictions.csv                  - leave-one-battery-out predictions for every sample (the accuracy test)
  metrics.json                         - accuracy figures of both models
  figures/*.png                        - charts for the report / slides

Usage:
    python -I scripts/03_train_final.py data/features_rw.csv model
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut

# "curve" = everything measurable on the battery today (charge curve + 10 s resistance), no usage history
CURVE_FEATURES = ["cc_charge_ratio", "cc_time_min", "cv_time_min", "v41_to_cv_min", "cc_end_slope_mv_min",
                  "cv_tau_min", "dcir_mohm", "temp_start_c", "temp_rise_c", "dcir10_mohm"]
# Physics-based monotonic constraints (+1: SOH may only rise with the feature, -1: only fall, 0: free).
# Longer CC phase / larger CC share / longer 4.1 V->CV time = more stored charge -> healthier;
# steeper end-of-CC voltage slope, higher internal resistance and more cycles -> more degraded.
PHYSICS = {"cc_charge_ratio": 1, "cc_time_min": 1, "v41_to_cv_min": 1, "cc_end_slope_mv_min": -1,
           "dcir_mohm": -1, "dcir10_mohm": -1, "cycle_efc": -1}
MAIN_FEATURES = CURVE_FEATURES + ["cycle_efc"]
# The main model drives the what-if sliders, so it must respond in the physical direction (costs ~0.01 MAE).
MAIN_CST = [PHYSICS.get(f, 0) for f in MAIN_FEATURES]
# The backup model (unknown history, CSV upload only, no sliders) is left unconstrained: the constraints
# would cost ~0.17 MAE there (scripts/test_monotonic.py).
CURVE_CST = None
# Quantities the app shows as sliders; the model features are derived from them in the browser.
UI_PARAMS = ["cycle_efc", "dcir10_mohm", "total_time_min", "temp_start_c", "temp_max_c", "dcir_mohm",
             "cc_charge_ratio", "v41_to_cv_min", "cc_end_slope_mv_min", "cv_tau_min"]
BASE = dict(max_iter=150, learning_rate=0.1, max_depth=3, min_samples_leaf=10)
GRADE_EDGES = [(90, "A"), (80, "B"), (60, "C")]   # below 60 -> D
DEMO_BATTERY = "RW18"   # LOBO error close to the median battery -> a fair, not cherry-picked, demo


def make_model(cst=None, **over):
    cfg = {**BASE, **over}
    if cst is not None:
        cfg["monotonic_cst"] = cst
    return HistGradientBoostingRegressor(random_state=0, **cfg)


def grade(soh):
    soh = np.asarray(soh)
    return np.select([soh >= 90, soh >= 80, soh >= 60], ["A", "B", "C"], default="D")


def lobo_predict(X, y, groups, cst, perm_repeats=0, rng=None):
    """Leave-one-battery-out predictions (+ permutation importance measured on the held-out battery)."""
    oof = np.zeros_like(y)
    perm = np.zeros(X.shape[1])
    n_perm = 0
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        m = make_model(cst).fit(X[tr], y[tr])
        oof[te] = m.predict(X[te])
        if perm_repeats:
            base = mean_absolute_error(y[te], oof[te])
            for j in range(X.shape[1]):
                for _ in range(perm_repeats):
                    Xp = X[te].copy()
                    Xp[:, j] = rng.choice(X[:, j], size=len(te), replace=False)
                    perm[j] += (mean_absolute_error(y[te], m.predict(Xp)) - base) * len(te)
            n_perm += len(te) * perm_repeats
    return oof, (perm / n_perm if perm_repeats else None)


def summarize(y, oof, groups, df, X, cst):
    err = oof - y
    abs_err = np.abs(err)
    labels = ["A", "B", "C", "D"]
    yg, pg = grade(y), grade(oof)
    rt = (df["temp_group"] == "RT").to_numpy()
    m_rt = make_model(cst).fit(X[rt], y[rt])
    per_batt = (pd.DataFrame({"battery": groups, "err": err, "abs": abs_err})
                .groupby("battery").agg(n=("err", "size"), MAE=("abs", "mean"), bias=("err", "mean")))
    return {
        "MAE": float(mean_absolute_error(y, oof)),
        "RMSE": float(np.sqrt(mean_squared_error(y, oof))),
        "R2": float(r2_score(y, oof)),
        "MAPE_pct": float(np.mean(abs_err / y) * 100),
        "within_2pt": float(np.mean(abs_err <= 2)),
        "within_5pt": float(np.mean(abs_err <= 5)),
        "max_abs_err": float(abs_err.max()),
        "interval90_halfwidth": float(np.quantile(abs_err, 0.90)),
        "grade_accuracy": float(np.mean(yg == pg)),
        "grade_within_one": float(np.mean(np.abs(np.searchsorted(labels, yg) - np.searchsorted(labels, pg)) <= 1)),
        "grade_confusion": {"labels": labels, "matrix": confusion_matrix(yg, pg, labels=labels).tolist()},
        "MAE_train_RT_test_40C": float(mean_absolute_error(y[~rt], m_rt.predict(X[~rt]))),
        "per_battery": {b: {"n": int(r.n), "MAE": round(float(r.MAE), 3), "bias": round(float(r.bias), 3)}
                        for b, r in per_batt.iterrows()},
    }


def export_trees(model):
    """Serialise sklearn HistGradientBoostingRegressor trees to compact arrays.

    For each tree node: feature index (-1 = leaf), threshold, left child, right child,
    missing-goes-left flag, leaf value. Prediction = baseline + sum of leaf values.
    Rule used by sklearn: go left if x[f] <= threshold (or x is NaN and missing-goes-left).
    """
    trees = []
    for it in model._predictors:
        nodes = it[0].nodes
        f, th, l, r, ml, val = [], [], [], [], [], []
        for nd in nodes:
            leaf = bool(nd["is_leaf"])
            f.append(-1 if leaf else int(nd["feature_idx"]))
            th.append(0 if leaf else float(nd["num_threshold"]))   # full precision: thresholds sit between close values
            l.append(int(nd["left"]))
            r.append(int(nd["right"]))
            ml.append(int(nd["missing_go_to_left"]))
            val.append(float(f"{nd['value']:.8g}") if leaf else 0)
        trees.append({"f": f, "t": th, "l": l, "r": r, "m": ml, "v": val})
    return {"baseline": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}


def predict_json(exported, row):
    s = exported["baseline"]
    for t in exported["trees"]:
        k = 0
        while t["f"][k] != -1:
            x = row[t["f"][k]]
            go_left = (t["m"][k] == 1) if np.isnan(x) else (x <= t["t"][k])
            k = t["l"][k] if go_left else t["r"][k]
        s += t["v"][k]
    return s


def stats(series):
    return {"min": float(np.nanmin(series)), "p05": float(np.nanpercentile(series, 5)),
            "median": float(np.nanmedian(series)), "p95": float(np.nanpercentile(series, 95)),
            "max": float(np.nanmax(series))}


def build_model(df, features, cst, name, q90):
    """Fit on every battery except the demo battery and export for the browser."""
    X = df[features].to_numpy(dtype=float)
    y = df["soh_pct"].to_numpy()
    keep = (df["battery"] != DEMO_BATTERY).to_numpy()
    final = make_model(cst).fit(X[keep], y[keep])
    exported = export_trees(final)
    diff = max(abs(predict_json(exported, X[i]) - final.predict(X[i:i + 1])[0]) for i in range(len(X)))
    demo_mae = float(mean_absolute_error(y[~keep], final.predict(X[~keep])))
    n_nodes = sum(len(t["f"]) for t in exported["trees"])
    print(f"[{name}] deployed on {keep.sum()} samples / {df.loc[keep, 'battery'].nunique()} batteries; "
          f"{DEMO_BATTERY} MAE={demo_mae:.3f}; {len(exported['trees'])} trees, {n_nodes} nodes; "
          f"max |json - sklearn| = {diff:.2e}")
    return {
        "name": name,
        "features": features,
        "monotonic_cst": dict(zip(features, cst if cst is not None else [0] * len(features))),
        "feature_stats": {f: stats(df[f]) for f in features},
        "target": "soh_pct = reference-discharge capacity / first measured capacity x 100",
        "interval90_halfwidth": round(q90, 3),
        "grade_edges": GRADE_EDGES,
        **exported,
    }, demo_mae


def main():
    df = pd.read_csv(sys.argv[1])
    out = Path(sys.argv[2])
    (out / "figures").mkdir(parents=True, exist_ok=True)
    y = df["soh_pct"].to_numpy()
    groups = df["battery"].to_numpy()
    rng = np.random.default_rng(0)
    rt = (df["temp_group"] == "RT").to_numpy()

    results, oofs, exports = {}, {}, {}
    for key, feats, cst in [("main", MAIN_FEATURES, MAIN_CST), ("curve", CURVE_FEATURES, CURVE_CST)]:
        X = df[feats].to_numpy(dtype=float)
        # constrained vs unconstrained, for the record
        oof_free, _ = lobo_predict(X, y, groups, None)
        oof, perm = lobo_predict(X, y, groups, cst, perm_repeats=5, rng=rng)
        res = summarize(y, oof, groups, df, X, cst)
        res["features"] = feats
        res["MAE_without_physics_constraints"] = float(mean_absolute_error(y, oof_free))
        res["R2_without_physics_constraints"] = float(r2_score(y, oof_free))
        res["permutation_importance_mae_increase"] = {f: float(v) for f, v in zip(feats, perm)}
        res["spearman_with_soh"] = {f: float(df[f].corr(df["soh_pct"], method="spearman")) for f in feats}
        exp, demo_mae = build_model(df, feats, cst, key, res["interval90_halfwidth"])
        res["deployed_model"] = {"excluded_demo_battery": DEMO_BATTERY,
                                 "train_samples": int((groups != DEMO_BATTERY).sum()),
                                 "train_batteries": int(len(set(groups[groups != DEMO_BATTERY]))),
                                 "demo_battery_MAE": demo_mae}
        results[key], oofs[key], exports[key] = res, oof, exp
        print(f"[{key}] LOBO MAE={res['MAE']:.3f} RMSE={res['RMSE']:.3f} R2={res['R2']:.4f} "
              f"grade={res['grade_accuracy']:.3f} within5={res['within_5pt']:.3f} q90={res['interval90_halfwidth']:.2f} "
              f"RT->40C={res['MAE_train_RT_test_40C']:.3f} (no constraints: MAE={res['MAE_without_physics_constraints']:.3f})")

    metrics = {
        "model": "HistGradientBoostingRegressor (scikit-learn 1.9), 150 trees, depth 3, physics monotonic constraints",
        "config": BASE,
        "validation": "leave-one-battery-out cross-validation (28 folds; each test battery unseen in training)",
        "n_samples": int(len(y)),
        "n_batteries": int(df["battery"].nunique()),
        "soh_range": [float(y.min()), float(y.max())],
        **results["main"],
        "curve_only": {k: results["curve"][k] for k in [
            "MAE", "RMSE", "R2", "within_5pt", "interval90_halfwidth", "grade_accuracy", "grade_within_one",
            "MAE_train_RT_test_40C", "MAE_without_physics_constraints", "permutation_importance_mae_increase",
            "spearman_with_soh", "deployed_model"]},
        "ui_stats": {p: stats(df[p]) for p in UI_PARAMS},
    }
    pd.DataFrame({"battery": groups, "temp_group": df["temp_group"], "date": df["date"],
                  "days": df["days_since_first_ref"], "soh_true": y, "soh_pred": oofs["main"],
                  "soh_pred_curve_only": oofs["curve"],
                  **{f: df[f] for f in MAIN_FEATURES}}).to_csv(out / "oof_predictions.csv", index=False,
                                                                 float_format="%.6g")
    (out / "soh_model.json").write_text(json.dumps(exports["main"], separators=(",", ":")), encoding="utf-8")
    (out / "soh_model_curve.json").write_text(json.dumps(exports["curve"], separators=(",", ":")), encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, ensure_ascii=False), encoding="utf-8")
    print("model json sizes:", (out / "soh_model.json").stat().st_size, (out / "soh_model_curve.json").stat().st_size)

    # ---- figures for the report
    oof = oofs["main"]
    plt.rcParams.update({"font.size": 10})
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y, oof, s=12, alpha=0.6, c=np.where(rt, "#2a78d6", "#eb6834"), edgecolors="none")
    ax.plot([45, 105], [45, 105], color="#898781", lw=1)
    ax.set_xlim(45, 105); ax.set_ylim(45, 105)
    ax.set_xlabel("Measured SOH (%)"); ax.set_ylabel("Predicted SOH (%) - battery unseen in training")
    ax.set_title(f"Leave-one-battery-out test  MAE={metrics['MAE']:.2f}  R2={metrics['R2']:.3f}")
    ax.scatter([], [], c="#2a78d6", label="room temp. cells"); ax.scatter([], [], c="#eb6834", label="40 C cells")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout(); fig.savefig(out / "figures" / "pred_vs_true.png", dpi=160); plt.close(fig)

    imp = results["main"]["permutation_importance_mae_increase"]
    names = list(imp)
    vals = np.array([imp[n] for n in names])
    order = np.argsort(vals)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh(np.array(names)[order], vals[order], color="#2a78d6")
    ax.set_xlabel("MAE increase when the feature is shuffled (SOH points)")
    ax.set_title("Permutation importance (held-out batteries)")
    fig.tight_layout(); fig.savefig(out / "figures" / "feature_importance.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for b in ["RW13", "RW18", "RW25", "RW9"]:
        d = (df["battery"] == b).to_numpy()
        ax.plot(df.loc[d, "cycle_efc"], y[d], "-", lw=1.5, label=f"{b} measured")
        ax.plot(df.loc[d, "cycle_efc"], oof[d], "o", ms=4, label=f"{b} predicted")
    ax.set_xlabel("Cycle count (equivalent full cycles)"); ax.set_ylabel("SOH (%)")
    ax.legend(ncol=2, fontsize=8, frameon=False)
    ax.set_title("SOH vs cycle count of held-out batteries")
    fig.tight_layout(); fig.savefig(out / "figures" / "trajectories.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
