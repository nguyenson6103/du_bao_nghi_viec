"""
BƯỚC 4 (CẢ NHÓM) - TỔNG HỢP KẾT QUẢ CỦA 4 KỸ THUẬT
==================================================
Chạy SAU KHI 4 thành viên đã chạy b4_danh_gia.py. Mọi người dùng CHUNG các fold CV nên dự đoán ngoài mẫu
(OOF) của các mô hình so sánh được trực tiếp trên cùng 1.470 dòng.

  1. So sánh mô hình tốt nhất của 4 kỹ thuật (bagging, boosting, voting, stacking) bằng OOF.
  2. MÔ HÌNH KẾT HỢP 4 KỸ THUẬT: trung bình xác suất của 4 mô hình. Vì các thành viên dùng chung fold,
     trung bình OOF của họ cũng là dự đoán ngoài mẫu của mô hình kết hợp.
  3. Độ tin cậy: khoảng tin cậy bootstrap 95% trên 1.470 dự đoán ngoài mẫu và kiểm định bootstrap theo cặp
     giữa mô hình chính thức với từng mô hình còn lại.
  4. Chọn mô hình CHÍNH THỨC = PR-AUC ngoài mẫu cao nhất.
  5. Dữ liệu có đủ lớn không: đường học (learning curve) - PR-AUC theo số dòng huấn luyện.
  6. Lưu models/attrition_model.joblib để ứng dụng (bước 5) dùng.

Chạy:  python b4_tong_hop.py
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import learning_curve

import config
from b2_tien_xu_ly import prepare_data, shared_folds
from b3_mo_hinh_hoa import build_pipeline, make_lr, make_voting
from b4_danh_gia import find_threshold, metrics_at, plot_confusion
from du_doan import KetHopMoHinh

OUT = config.OUTPUT_DIR / "tong_hop"
N = len(config.PARTS)
COMBO = f"Kết hợp {N} kỹ thuật"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("BƯỚC 4 (CẢ NHÓM) - TỔNG HỢP KẾT QUẢ CỦA 4 KỸ THUẬT")
    members = [joblib.load(config.model_file(i)) for i in config.PARTS]
    X, y = prepare_data()

    # ---- 1-2. OOF của từng mô hình và của mô hình kết hợp
    probas, rows = {}, {}
    for b in members:
        label = f"TV{b['member']} – {b['technique']}"
        probas[label] = (b["oof"].loc[X.index].values, b["threshold"])
        s = b["significance"]
        rows[label] = {"Thành viên": config.OWNER[b["member"]], "Kỹ thuật": b["technique"],
                       "Mô hình chọn": b["model_name"], "Tham số": b["best_params"],
                       "PR-AUC CV lặp 5x5": s["tb_a"], "Độ lệch CV lặp": s["std_a"],
                       "p so với mốc": s["p_value"], **metrics_at(y, probas[label][0], b["threshold"])}
    combo_oof = np.mean([p for p, _ in probas.values()], axis=0)
    thr_combo = find_threshold(y, combo_oof)
    probas[COMBO] = (combo_oof, thr_combo)
    rows[COMBO] = {"Thành viên": "Cả nhóm", "Kỹ thuật": "Voting 4 mô hình",
                   "Mô hình chọn": "Trung bình xác suất 4 mô hình", "Tham số": "",
                   "PR-AUC CV lặp 5x5": np.nan, "Độ lệch CV lặp": np.nan, "p so với mốc": np.nan,
                   **metrics_at(y, combo_oof, thr_combo)}
    table = pd.DataFrame(rows).T
    table.to_csv(OUT / "so_sanh_4_ky_thuat.csv")
    show = ["Mô hình chọn", "PR-AUC CV lặp 5x5", "Ngưỡng", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC",
            "TP", "FN", "FP"]
    print(table[show].to_string(float_format=lambda v: f"{v:.3f}"))
    plot_comparison(table)

    # ---- 4. Chọn mô hình chính thức theo PR-AUC ngoài mẫu
    final_name = table["PR-AUC"].astype(float).idxmax()
    print(f"\n  => Mô hình chính thức (PR-AUC ngoài mẫu cao nhất): {final_name}")

    # ---- 3. Độ tin cậy
    ci = bootstrap_ci(y.values, probas, final_name)
    ci.to_csv(OUT / "khoang_tin_cay_bootstrap.csv")
    print("\n  Khoảng tin cậy bootstrap 95% (2000 lần lấy mẫu lại 1.470 dự đoán ngoài mẫu):")
    print(ci.to_string(float_format=lambda v: f"{v:.3f}"))

    # ---- 5. Đường học
    lc = learning_curve_table(X, y)
    lc.to_csv(OUT / "duong_hoc.csv", index=False)
    print("\n  Đường học (PR-AUC 5-fold CV theo số dòng huấn luyện):")
    print(lc.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # ---- 6. Gói mô hình kết hợp + mô hình chính thức
    imp = (pd.concat([pd.DataFrame(b["importance"]) for b in members])
           .groupby("Đặc trưng", as_index=False)[["Mức giảm PR-AUC", "Độ lệch"]].mean()
           .sort_values("Mức giảm PR-AUC", ascending=False))
    cv_all = (pd.concat([pd.DataFrame(b["cv_results"]) for b in members])
              .groupby(["Mô hình", "Nhóm"], as_index=False).mean(numeric_only=True)
              .sort_values("PR-AUC", ascending=False))
    ens = KetHopMoHinh([b["pipeline"] for b in members], [b["member_label"] for b in members]).fit()
    m_combo = metrics_at(y, combo_oof, thr_combo)
    combo_bundle = {
        "member": "ket_hop", "member_label": COMBO, "technique": "Kết hợp", "n_train": len(X),
        "pipeline": ens, "model_name": f"{COMBO} (trung bình xác suất: "
                                      + ", ".join(b["model_name"] for b in members) + ")",
        "group": "Tích hợp", "threshold": thr_combo, "medium_ratio": config.MEDIUM_RISK_RATIO,
        "schema": members[0]["schema"],
        "metrics": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m_combo.items()},
        "eval_on": members[0]["eval_on"],
        "cv_results": cv_all.round(4).to_dict("records"),
        "importance": imp.round(4).to_dict("records"),
        "trained_at": members[0]["trained_at"], "versions": members[0]["versions"],
        "config": members[0]["config"],
    }
    joblib.dump(combo_bundle, config.MODEL_DIR / "ket_hop.joblib")
    final = combo_bundle if final_name == COMBO else members[int(final_name[2]) - 1]
    reason = (f"PR-AUC ngoài mẫu cao nhất ({table.loc[final_name, 'PR-AUC']:.3f}) trong 4 kỹ thuật và mô hình "
              f"kết hợp, trên cùng các fold CV")
    joblib.dump({**final, "official": True, "official_name": final_name, "official_reason": reason},
                config.MODEL_PATH)
    plot_confusion(final["metrics"], f"Mô hình chính thức: {final_name}\nngưỡng {final['threshold']:.3f} "
                                     f"(ngoài mẫu)", OUT / "ma_tran_nham_lan_chinh_thuc.png")
    plot_importance(pd.DataFrame(final["importance"]), final_name)
    with open(OUT / "tom_tat.json", "w", encoding="utf-8") as f:
        json.dump({"mo_hinh_chinh_thuc": final_name, "ly_do": reason,
                   "nguong_ket_hop": round(thr_combo, 4),
                   "pr_auc_oof": {k: round(float(v), 4) for k, v in table["PR-AUC"].items()}},
                  f, ensure_ascii=False, indent=2)
    print(f"  Đã lưu: models/ket_hop.joblib, {config.MODEL_PATH.relative_to(config.ROOT)}, "
          f"{OUT.relative_to(config.ROOT)}/")


def bootstrap_ci(y, probas: dict, ref: str, n=2000) -> pd.DataFrame:
    """Lấy mẫu lại có hoàn lại các dự đoán ngoài mẫu n lần. Với mỗi mô hình: khoảng tin cậy 95% của PR-AUC,
    ROC-AUC, F1; và p-value hai phía của chênh lệch PR-AUC so với mô hình tham chiếu (cùng mẫu => theo cặp)."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    m = len(y)
    stats_ = {k: {"PR-AUC": [], "ROC-AUC": [], "F1": []} for k in probas}
    diffs = {k: [] for k in probas if k != ref}
    done = 0
    while done < n:
        idx = rng.integers(0, m, m)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        done += 1
        pr = {}
        for k, (p, thr) in probas.items():
            pr[k] = average_precision_score(yb, p[idx])
            stats_[k]["PR-AUC"].append(pr[k])
            stats_[k]["ROC-AUC"].append(roc_auc_score(yb, p[idx]))
            stats_[k]["F1"].append(f1_score(yb, (p[idx] >= thr).astype(int), zero_division=0))
        for k in diffs:
            diffs[k].append(pr[ref] - pr[k])
    rows = {}
    for k, d in stats_.items():
        row = {}
        for mt, v in d.items():
            row[f"{mt} thấp"], row[f"{mt} cao"] = np.percentile(v, [2.5, 97.5])
        if k in diffs:
            dd = np.array(diffs[k])
            row["Chênh PR-AUC (chính thức − mô hình)"] = dd.mean()
            row["p (hai phía)"] = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
        rows[k] = row
    return pd.DataFrame(rows).T


def learning_curve_table(X, y) -> pd.DataFrame:
    """PR-AUC (5-fold CV) theo số dòng huấn luyện cho Logistic Regression (đơn) và Voting mềm (tích hợp)."""
    cw = "balanced" if config.IMBALANCE == "class_weight" else None
    models = {"Logistic Regression": make_lr(cw), "Voting mềm (LR + RF + GB)": make_voting(cw)}
    sizes = [94, 188, 294, 470, 705, 940, 1176]
    rows = []
    for name, mdl in models.items():
        n_abs, _, val = learning_curve(build_pipeline(mdl), X, y, train_sizes=sizes, cv=shared_folds(),
                                       scoring="average_precision", shuffle=True,
                                       random_state=config.RANDOM_STATE)
        for n_, v in zip(n_abs, val):
            rows.append({"Mô hình": name, "Số dòng train": int(n_), "PR-AUC TB": v.mean(), "Độ lệch": v.std()})
    lc = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for name, c in zip(models, ["#98c1d9", "#e07a5f"]):
        t = lc[lc["Mô hình"] == name]
        ax.errorbar(t["Số dòng train"], t["PR-AUC TB"], yerr=t["Độ lệch"], marker="o", capsize=3, label=name,
                    color=c)
    ax.set_xlabel("Số dòng dùng để huấn luyện (mỗi fold)")
    ax.set_ylabel("PR-AUC (5-fold CV)")
    ax.set_title("Đường học: hiệu năng theo lượng dữ liệu")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "duong_hoc.png", dpi=120)
    plt.close(fig)
    return lc


def plot_comparison(table: pd.DataFrame):
    labels = [s.replace(" – ", "\n") for s in table.index]
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(11, 5))
    for k, (m, c) in enumerate([("PR-AUC", "#e07a5f"), ("ROC-AUC", "#3d5a80"), ("F1", "#81b29a")]):
        ax.bar(x + (k - 1) * 0.27, table[m].astype(float), 0.27, label=m, color=c)
    ax.set_xticks(x, labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.axhline(0.161, color="gray", ls=":", lw=1)
    ax.set_title("So sánh 4 kỹ thuật và mô hình kết hợp (dự đoán ngoài mẫu trên 1.470 dòng)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "so_sanh_4_ky_thuat.png", dpi=120)
    plt.close(fig)


def plot_importance(imp: pd.DataFrame, name: str, top=12):
    t = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh([config.label(c) for c in t["Đặc trưng"]], t["Mức giảm PR-AUC"], xerr=t["Độ lệch"],
            color="#3d5a80", capsize=3)
    ax.set_title(f"Mức độ quan trọng – {name}\n(permutation importance trên fold kiểm định)")
    ax.set_xlabel("PR-AUC giảm khi xáo trộn đặc trưng")
    fig.tight_layout()
    fig.savefig(OUT / "muc_do_quan_trong_chinh_thuc.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
