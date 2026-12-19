"""
BƯỚC 4 - ĐÁNH GIÁ MÔ HÌNH (mỗi thành viên, trên toàn bộ 1.470 dòng)
====================================================================
Quy trình (yêu cầu 2.3 của đề: chọn mô hình dựa trên đánh giá tin cậy, có căn cứ khoa học):
  4.1  Tinh chỉnh tham số từng mô hình bằng GridSearchCV trên CÁC FOLD DÙNG CHUNG (cùng cho cả nhóm),
       thước đo chính PR-AUC; ghi lại đủ 6 chỉ số của cấu hình tốt nhất.
  4.2  Chọn mô hình TÍCH HỢP tốt nhất của kỹ thuật mình phụ trách. Đo lại nó và mô hình đơn tốt nhất bằng
       CV lặp 5x5 với CÁCH CHIA MỚI (giảm lạc quan do chọn tham số trên chính các fold cũ) và kiểm định t
       có hiệu chỉnh Nadeau-Bengio.
  4.3  Dự đoán ngoài mẫu (OOF) trên các fold dùng chung -> chọn NGƯỠNG quyết định, đánh giá ma trận
       nhầm lẫn, đường ROC/PR.
  4.4  Mức độ quan trọng của đặc trưng: permutation importance trên phần kiểm định của từng fold.
  4.5  Huấn luyện lại trên toàn bộ dữ liệu, lưu mô hình + ngưỡng + schema để bước 5 (ứng dụng) dùng.

Chạy:  python b4_danh_gia.py --phan N
"""
import json
import time
from datetime import datetime

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold, cross_val_predict, cross_val_score

import config
from b2_tien_xu_ly import prepare_data, shared_folds
from b3_mo_hinh_hoa import DON, TICH_HOP, build_pipeline, get_models

OUT = config.OUTPUT_DIR / "b4"  # được gán lại theo thành viên trong main()
SCORING = {"PR-AUC": "average_precision", "ROC-AUC": "roc_auc", "F1": "f1",
           "Recall": "recall", "Precision": "precision", "Accuracy": "accuracy"}
PRIMARY = next(k for k, v in SCORING.items() if v == config.PRIMARY_METRIC)


# ----------------------------------------------------------------------------- 4.1
def tune_models(X, y, models) -> tuple:
    """GridSearchCV cho từng mô hình trên các fold dùng chung. Trả về (bảng kết quả, {tên: mô hình tốt nhất})."""
    rows, best = [], {}
    for name, (group, model, grid) in models.items():
        t0 = time.time()
        gs = GridSearchCV(build_pipeline(model), {f"mo_hinh__{k}": v for k, v in grid.items()} or [{}],
                          scoring=SCORING, refit=PRIMARY, cv=shared_folds(), n_jobs=1)
        gs.fit(X, y)
        i = gs.best_index_
        params = {k.replace("mo_hinh__", ""): v for k, v in gs.best_params_.items()}
        row = {"Mô hình": name, "Nhóm": group, "Số cấu hình": len(gs.cv_results_["params"]),
               "Tham số tốt nhất": ", ".join(f"{k}={v}" for k, v in params.items()) or "mặc định"}
        for k in SCORING:
            row[k] = gs.cv_results_[f"mean_test_{k}"][i]
            row[f"{k}_std"] = gs.cv_results_[f"std_test_{k}"][i]
        row["Thời gian (s)"] = round(time.time() - t0, 1)
        rows.append(row)
        best[name] = clone(gs.best_estimator_)        # pipeline với tham số tốt nhất (chưa huấn luyện)
        print(f"  [{group:8s}] {name:48s} {row['Số cấu hình']:2d} cấu hình | PR-AUC={row['PR-AUC']:.3f}"
              f"±{row['PR-AUC_std']:.3f} ROC-AUC={row['ROC-AUC']:.3f} F1={row['F1']:.3f} | {row['Tham số tốt nhất']}")
    return pd.DataFrame(rows).sort_values(PRIMARY, ascending=False).reset_index(drop=True), best


# ----------------------------------------------------------------------------- 4.2
def significance_test(pipe_a, pipe_b, X, y, repeats=5) -> dict:
    """So sánh hai mô hình bằng CV lặp 5x5 với CÁCH CHIA MỚI (config.REPEAT_SEED), cùng các lần chia cho cả
    hai mô hình => so sánh theo cặp; kiểm định t có hiệu chỉnh Nadeau & Bengio (2003): phương sai được nhân
    thêm n_test/n_train vì các tập train trong CV chồng lên nhau."""
    rcv = RepeatedStratifiedKFold(n_splits=config.CV_FOLDS, n_repeats=repeats, random_state=config.REPEAT_SEED)
    a = cross_val_score(clone(pipe_a), X, y, cv=rcv, scoring=config.PRIMARY_METRIC)
    b = cross_val_score(clone(pipe_b), X, y, cv=rcv, scoring=config.PRIMARY_METRIC)
    d = a - b
    k = len(d)
    ratio = 1 / (config.CV_FOLDS - 1)                       # n_test / n_train trong k-fold
    t = d.mean() / np.sqrt((1 / k + ratio) * d.var(ddof=1))
    p = float(2 * stats.t.sf(abs(t), df=k - 1))
    return {"so_lan_danh_gia": k, "tb_a": float(a.mean()), "std_a": float(a.std()), "tb_b": float(b.mean()),
            "std_b": float(b.std()), "chenh_lech": float(d.mean()), "t": float(t), "p_value": p,
            "a_thang": int((d > 0).sum())}


# ----------------------------------------------------------------------------- 4.3
def find_threshold(y, proba, strategy=config.THRESHOLD_STRATEGY) -> float:
    """Chọn ngưỡng trên dự đoán ngoài mẫu (OOF)."""
    P, R, T = precision_recall_curve(y, proba)
    P, R = P[:-1], R[:-1]                       # P, R dài hơn T một phần tử
    if strategy == "recall":
        ok = np.where(R >= config.TARGET_RECALL)[0]
        i = ok[-1] if len(ok) else int(np.argmax(R))  # ngưỡng LỚN NHẤT vẫn đạt recall mục tiêu
    else:
        f1 = 2 * P * R / np.clip(P + R, 1e-12, None)
        i = int(np.argmax(f1))
    return float(T[i])


def metrics_at(y, proba, thr) -> dict:
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"Ngưỡng": round(float(thr), 4), "Accuracy": accuracy_score(y, pred),
            "Precision": precision_score(y, pred, zero_division=0), "Recall": recall_score(y, pred),
            "F1": f1_score(y, pred), "ROC-AUC": roc_auc_score(y, proba),
            "PR-AUC": average_precision_score(y, proba),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def oof_proba(pipe, X, y) -> pd.Series:
    """Xác suất ngoài mẫu: mỗi dòng được dự đoán bởi mô hình học trên 4 fold còn lại (các fold dùng chung)."""
    p = cross_val_predict(clone(pipe), X, y, cv=shared_folds(), method="predict_proba")[:, 1]
    return pd.Series(p, index=X.index)


# ----------------------------------------------------------------------------- 4.4
def cv_permutation_importance(pipe, X, y, repeats=5) -> pd.DataFrame:
    """Permutation importance NGOÀI MẪU: với mỗi fold, học trên 4 fold, xáo trộn từng cột trên fold kiểm định
    và đo PR-AUC giảm bao nhiêu; lấy trung bình 5 fold."""
    vals = []
    for tr, va in shared_folds().split(X, y):
        m = clone(pipe).fit(X.iloc[tr], y.iloc[tr])
        r = permutation_importance(m, X.iloc[va], y.iloc[va], scoring="average_precision",
                                   n_repeats=repeats, random_state=config.RANDOM_STATE)
        vals.append(r.importances_mean)
    v = np.array(vals)
    return (pd.DataFrame({"Đặc trưng": X.columns, "Mức giảm PR-AUC": v.mean(0), "Độ lệch": v.std(0)})
            .sort_values("Mức giảm PR-AUC", ascending=False).reset_index(drop=True))


# ----------------------------------------------------------------------------- biểu đồ
def plot_comparison(results):
    r = results.iloc[::-1]
    colors = ["#e07a5f" if g == TICH_HOP else "#98c1d9" for g in r["Nhóm"]]
    fig, axes = plt.subplots(1, 2, figsize=(14, 0.55 * len(r) + 1.8), sharey=True)
    for ax, m in zip(axes, ["PR-AUC", "ROC-AUC"]):
        ax.barh(r["Mô hình"], r[m], xerr=r[f"{m}_std"], color=colors, capsize=3)
        ax.set_title(f"{m} ({config.CV_FOLDS}-fold CV, tham số tốt nhất)")
        ax.set_xlim(0, 1)
    axes[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#e07a5f"),
                            plt.Rectangle((0, 0), 1, 1, color="#98c1d9")],
                   labels=["Tích hợp", "Đơn"], loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "01_so_sanh_mo_hinh_cv.png", dpi=120)
    plt.close(fig)


def plot_threshold(y, oof, thr, name):
    P, R, T = precision_recall_curve(y, oof)
    f1 = 2 * P[:-1] * R[:-1] / np.clip(P[:-1] + R[:-1], 1e-12, None)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(T, P[:-1], label="Precision")
    ax.plot(T, R[:-1], label="Recall")
    ax.plot(T, f1, label="F1")
    ax.axvline(thr, color="black", ls="--", label=f"Ngưỡng chọn = {thr:.3f}")
    ax.set_xlabel("Ngưỡng xác suất")
    ax.set_title(f"Chọn ngưỡng trên dự đoán ngoài mẫu (OOF) - {name}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "02_chon_nguong_oof.png", dpi=120)
    plt.close(fig)


def plot_confusion(m, title, path):
    cm = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Ở lại", "Nghỉ"])
    ax.set_yticks([0, 1], ["Ở lại", "Nghỉ"])
    ax.set_xlabel("Dự báo")
    ax.set_ylabel("Thực tế")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_curves(y, probas: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y, p)
        P, R, _ = precision_recall_curve(y, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, p):.3f})")
        axes[1].plot(R, P, label=f"{name} (AP={average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3)
    axes[0].set(title="ROC - dự đoán ngoài mẫu", xlabel="False Positive Rate", ylabel="True Positive Rate")
    axes[1].axhline(y.mean(), color="gray", ls="--", alpha=0.5)
    axes[1].set(title="Precision-Recall - dự đoán ngoài mẫu", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "04_roc_pr_oof.png", dpi=120)
    plt.close(fig)


def plot_importance(imp: pd.DataFrame, top=15):
    t = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([config.label(c) for c in t["Đặc trưng"]], t["Mức giảm PR-AUC"], xerr=t["Độ lệch"],
            color="#3d5a80", capsize=3)
    ax.set_title("Mức độ quan trọng (permutation importance trên fold kiểm định)")
    ax.set_xlabel("PR-AUC giảm khi xáo trộn đặc trưng")
    fig.tight_layout()
    fig.savefig(OUT / "05_muc_do_quan_trong.png", dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------------------- 4.5
def build_schema(X: pd.DataFrame) -> dict:
    """Mô tả các cột đầu vào - ứng dụng dùng để tự sinh form nhập liệu và kiểm tra dữ liệu."""
    num = X.select_dtypes(include="number").columns
    return {
        "features": X.columns.tolist(),
        "numeric": {c: {"min": float(X[c].min()), "max": float(X[c].max()),
                        "median": float(X[c].median()), "is_int": bool((X[c] % 1 == 0).all())}
                    for c in num},
        "categorical": {c: sorted(X[c].astype(str).unique().tolist()) for c in X.columns if c not in num},
        "means": {c: float(X[c].mean()) for c in num},
    }


def main(member=None):
    global OUT
    if member is None:
        raise SystemExit("Chạy cho từng phần việc: python b4_danh_gia.py --phan N "
                         "(tổng hợp cả nhóm: python b4_tong_hop.py)")
    OUT = config.output_dir(member) / "b4"
    OUT.mkdir(parents=True, exist_ok=True)
    config.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print(f"BƯỚC 4 - ĐÁNH GIÁ MÔ HÌNH  [{config.member_label(member)}]")
    X, y = prepare_data()
    print(f"  Dữ liệu: {len(X)} dòng ({int(y.sum())} người nghỉ); "
          f"{config.CV_FOLDS}-fold CV dùng chung (random_state = {config.RANDOM_STATE})")

    print(f"\n4.1 Tinh chỉnh tham số (GridSearchCV, chỉ số chính {PRIMARY})")
    models = get_models(member)
    results, best = tune_models(X, y, models)
    results.round(4).to_csv(OUT / "so_sanh_cv.csv", index=False)
    plot_comparison(results)

    print("\n4.2 Chọn mô hình và kiểm định")
    best_name = results[results["Nhóm"] == TICH_HOP]["Mô hình"].iloc[0]
    single_name = results[results["Nhóm"] == DON]["Mô hình"].iloc[0]
    pipe, single_pipe = best[best_name], best[single_name]
    sig = significance_test(pipe, single_pipe, X, y)
    print(f"  Mô hình chọn: {best_name} | mốc: {single_name}")
    print(f"  CV lặp {config.CV_FOLDS}x5 (cách chia mới): {best_name} = {sig['tb_a']:.3f}±{sig['std_a']:.3f}, "
          f"{single_name} = {sig['tb_b']:.3f}±{sig['std_b']:.3f}; chênh lệch = {sig['chenh_lech']:+.3f}, "
          f"t = {sig['t']:.2f}, p = {sig['p_value']:.3f} => "
          f"{'có ý nghĩa thống kê (p < 0,05)' if sig['p_value'] < 0.05 else 'chưa có ý nghĩa thống kê (p ≥ 0,05)'}")

    print("\n4.3 Dự đoán ngoài mẫu (OOF) và ngưỡng")
    oof = oof_proba(pipe, X, y)
    oof_single = oof_proba(single_pipe, X, y)
    thr = find_threshold(y, oof.values)
    thr_single = find_threshold(y, oof_single.values)
    rows = {f"{best_name} @ {thr:.3f}": metrics_at(y, oof.values, thr),
            f"{best_name} @ 0.5": metrics_at(y, oof.values, 0.5),
            f"[mốc] {single_name} @ {thr_single:.3f}": metrics_at(y, oof_single.values, thr_single)}
    eval_df = pd.DataFrame(rows).T.astype({"TN": int, "FP": int, "FN": int, "TP": int})
    eval_df.to_csv(OUT / "ket_qua_oof.csv")
    print(eval_df[["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "TP", "FN", "FP"]].round(3).to_string())
    final_metrics = rows[f"{best_name} @ {thr:.3f}"]
    plot_threshold(y, oof.values, thr, best_name)
    plot_confusion(final_metrics, f"{best_name}\nngưỡng {thr:.3f} (ngoài mẫu)", OUT / "03_ma_tran_nham_lan.png")
    plot_curves(y, {best_name: oof.values, f"[mốc] {single_name}": oof_single.values})

    print("\n4.4 Mức độ quan trọng của đặc trưng (permutation importance trên fold kiểm định)")
    imp = cv_permutation_importance(pipe, X, y)
    imp.round(4).to_csv(OUT / "muc_do_quan_trong.csv", index=False)
    plot_importance(imp)
    for _, r in imp.head(6).iterrows():
        print(f"  {config.label(r['Đặc trưng']):40s} {r['Mức giảm PR-AUC']:+.4f}")

    print("\n4.5 Huấn luyện lại trên toàn bộ dữ liệu và lưu mô hình")
    pipe.fit(X, y)
    bundle = {
        "member": member,
        "member_label": config.member_label(member),
        "technique": config.TECHNIQUES[member],
        "n_train": len(X),
        "oof": oof,                         # dùng cho b4_tong_hop.py
        "pipeline": pipe,
        "model_name": best_name,
        "best_params": results.set_index("Mô hình").loc[best_name, "Tham số tốt nhất"],
        "group": TICH_HOP,
        "single_name": single_name,
        "significance": sig,
        "threshold": thr,
        "medium_ratio": config.MEDIUM_RISK_RATIO,
        "schema": build_schema(X),
        "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in final_metrics.items()},
        "eval_on": f"dự đoán ngoài mẫu (OOF) - {config.CV_FOLDS}-fold CV trên {len(X)} dòng",
        "cv_results": results.round(4).to_dict("records"),
        "importance": imp.round(4).to_dict("records"),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "versions": {"scikit-learn": sklearn.__version__, "pandas": pd.__version__},
        "config": {"imbalance": config.IMBALANCE, "threshold_strategy": config.THRESHOLD_STRATEGY,
                   "cv_folds": config.CV_FOLDS, "feature_engineering": config.FEATURE_ENGINEERING},
    }
    joblib.dump(bundle, config.model_file(member))
    with open(OUT / "tom_tat.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in bundle.items()
                   if k not in ("pipeline", "cv_results", "importance", "oof", "schema")},
                  f, ensure_ascii=False, indent=2, default=str)
    print(f"  Đã lưu {config.model_file(member).relative_to(config.ROOT)} | "
          f"biểu đồ và bảng: {OUT.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main(config.parse_member())
