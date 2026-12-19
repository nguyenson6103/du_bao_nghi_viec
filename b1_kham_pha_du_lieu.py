"""
BƯỚC 1 - XÁC ĐỊNH VẤN ĐỀ VÀ KHÁM PHÁ DỮ LIỆU
=============================================
Bài toán: phân lớp nhị phân - dự báo nhân viên có nghỉ việc (Attrition = Yes) hay không.

Bước này trả lời: dữ liệu có gì, có sạch không, nhãn có cân bằng không, nhóm nhân viên
nào có tỷ lệ nghỉ việc cao. Kết quả (bảng + biểu đồ) lưu ở outputs/<nhom|tvN>/b1/ để đưa vào báo cáo.

  - Cả nhóm: mô tả tổng quan toàn bộ dữ liệu (chất lượng, phân phối nhãn, tương quan).
  - Mỗi phần việc: phân tích sâu MỘT NHÓM THUỘC TÍNH (config.EDA_GROUPS) trên toàn bộ dữ liệu,
    kèm kiểm định thống kê mức liên quan tới nghỉ việc:
      * thuộc tính rời rạc (≤ 10 giá trị): kiểm định chi-square độc lập + hệ số Cramér's V
      * thuộc tính liên tục: kiểm định Mann-Whitney U (so sánh nhóm nghỉ / ở lại) + hệ số rank-biserial

Chạy:  python b1_kham_pha_du_lieu.py                 (tổng quan của cả nhóm)
       python b1_kham_pha_du_lieu.py --phan 2  (nhóm thuộc tính của phần việc 2)
"""
import matplotlib
matplotlib.use("Agg")  # vẽ ra file, không cần cửa sổ
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import config



def load_raw(path=config.DATA_PATH) -> pd.DataFrame:
    """Đọc dữ liệu gốc. Mọi bước sau đều bắt đầu từ hàm này."""
    return pd.read_csv(path)


def numeric_cols(df: pd.DataFrame) -> list:
    return df.select_dtypes(include="number").columns.tolist()


def categorical_cols(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c not in numeric_cols(df)]


def overview(df: pd.DataFrame) -> dict:
    """Kiểm tra chất lượng dữ liệu: kích thước, giá trị thiếu, dòng trùng, cột hằng số."""
    return {
        "so_dong": len(df),
        "so_cot": df.shape[1],
        "o_thieu": int(df.isna().sum().sum()),
        "dong_trung": int(df.duplicated().sum()),
        "cot_hang_so": [c for c in df.columns if df[c].nunique() == 1],
        "cot_so": len(numeric_cols(df)),
        "cot_phan_loai": len(categorical_cols(df)),
    }


def attrition_rate_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Tỷ lệ nghỉ việc theo từng nhóm của một cột.
    Lưu ý: so sánh TỶ LỆ chứ không so sánh SỐ LƯỢNG (nhóm đông người tất nhiên có nhiều người nghỉ hơn)."""
    left = (df[config.TARGET] == config.POSITIVE_LABEL)
    t = left.groupby(df[col]).agg(so_nv="count", so_nghi="sum")
    t["ty_le_nghi"] = (t["so_nghi"] / t["so_nv"]).round(3)
    return t.sort_values("ty_le_nghi", ascending=False)


def plot_class_distribution(df, out):
    counts = df[config.TARGET].value_counts()
    fig, ax = plt.subplots(figsize=(5, 4))
    bars = ax.bar(counts.index.astype(str), counts.values, color=["#3d5a80", "#e07a5f"])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v} ({v / len(df):.1%})", ha="center", va="bottom")
    ax.set_title("Phân phối nhãn Attrition")
    ax.set_ylabel("Số nhân viên")
    fig.tight_layout()
    fig.savefig(out / "01_phan_phoi_nhan.png", dpi=120)
    plt.close(fig)


def plot_rates(df, cols, out, name="02_ty_le_nghi_theo_nhom.png"):
    """Biểu đồ tỷ lệ nghỉ việc theo các biến phân loại; đường đứt là tỷ lệ chung."""
    overall = (df[config.TARGET] == config.POSITIVE_LABEL).mean()
    n = len(cols)
    ncol = 3
    nrow = (n + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.6 * nrow))
    axes = axes.ravel()
    for ax, col in zip(axes, cols):
        t = attrition_rate_by(df, col)
        ax.barh(t.index.astype(str), t["ty_le_nghi"], color="#e07a5f")
        ax.axvline(overall, ls="--", color="gray")
        ax.set_title(config.label(col))
        ax.invert_yaxis()
        ax.set_xlabel("Tỷ lệ nghỉ việc")
    for ax in axes[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / name, dpi=120)
    plt.close(fig)


def plot_numeric_by_target(df, cols, out, name="03_bien_so_theo_nhan.png"):
    """Boxplot các biến số theo nhóm nghỉ / ở lại."""
    ncol = 3
    nrow = (len(cols) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 3.6 * nrow), squeeze=False)
    axes = axes.ravel()
    for ax, col in zip(axes, cols):
        groups = [df.loc[df[config.TARGET] == v, col] for v in ["No", "Yes"]]
        ax.boxplot(groups, tick_labels=["Ở lại", "Nghỉ"])
        ax.set_title(config.label(col))
    for ax in axes[len(cols):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / name, dpi=120)
    plt.close(fig)


def is_discrete(s: pd.Series) -> bool:
    return (not pd.api.types.is_numeric_dtype(s)) or s.nunique() <= 10


def association_tests(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """Kiểm định mức liên quan giữa từng thuộc tính và nhãn nghỉ việc (mức ý nghĩa 0,05)."""
    left = df[config.TARGET] == config.POSITIVE_LABEL
    rows = []
    for c in cols:
        if is_discrete(df[c]):
            tab = pd.crosstab(df[c], left)
            chi2, p, dof, _ = stats.chi2_contingency(tab)
            effect = float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))))   # Cramér's V
            rows.append({"Thuộc tính": c, "Loại": "rời rạc", "Kiểm định": "Chi-square",
                         "Thống kê": round(chi2, 2), "p-value": p, "Cỡ ảnh hưởng": round(effect, 3),
                         "Thước đo ảnh hưởng": "Cramér's V",
                         "Mô tả": f"tỷ lệ nghỉ cao nhất: {attrition_rate_by(df, c).index[0]} "
                                  f"({attrition_rate_by(df, c)['ty_le_nghi'].iloc[0]:.1%})"})
        else:
            a, b = df.loc[left, c], df.loc[~left, c]
            u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            effect = float(1 - 2 * u / (len(a) * len(b)))   # rank-biserial (âm: nhóm nghỉ có giá trị cao hơn)
            rows.append({"Thuộc tính": c, "Loại": "liên tục", "Kiểm định": "Mann-Whitney U",
                         "Thống kê": round(float(u), 1), "p-value": p, "Cỡ ảnh hưởng": round(abs(effect), 3),
                         "Thước đo ảnh hưởng": "rank-biserial",
                         "Mô tả": f"trung vị nghỉ / ở lại: {a.median():g} / {b.median():g}"})
    t = pd.DataFrame(rows)
    t["Liên quan (p < 0,05)"] = np.where(t["p-value"] < 0.05, "Có", "Không")
    return t.sort_values("p-value").reset_index(drop=True)


def plot_correlation(df, out):
    num = df[numeric_cols(df)]
    num = num.loc[:, num.nunique() > 1]
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Ma trận tương quan các biến số")
    fig.tight_layout()
    fig.savefig(out / "04_tuong_quan.png", dpi=120)
    plt.close(fig)
    # Các cặp tương quan mạnh (|r| >= 0.7) - gợi ý đa cộng tuyến
    pairs = (corr.where(lambda m: ~m.isna()).stack().reset_index())
    pairs.columns = ["bien_1", "bien_2", "r"]
    pairs = pairs[(pairs["bien_1"] < pairs["bien_2"]) & (pairs["r"].abs() >= 0.7)]
    return pairs.sort_values("r", key=abs, ascending=False)


def main(member=None):
    out = config.output_dir(member) / "b1"
    out.mkdir(parents=True, exist_ok=True)
    df = load_raw()
    if member is not None:
        return main_member(member, df, out)

    print("=" * 70)
    print(f"BƯỚC 1 - KHÁM PHÁ DỮ LIỆU  [{config.member_label(member)}]")
    print("Nguồn:", config.DATA_SOURCE)
    info = overview(df)
    for k, v in info.items():
        print(f"  {k:15s}: {v}")

    rate = (df[config.TARGET] == config.POSITIVE_LABEL).mean()
    print(f"  Tỷ lệ nghỉ việc chung: {rate:.1%}  -> dữ liệu MẤT CÂN BẰNG, không dùng Accuracy làm thước đo chính")

    plot_class_distribution(df, out)

    cat_cols = [c for c in categorical_cols(df) if c != config.TARGET and df[c].nunique() > 1]
    key_cats = cat_cols + ["JobLevel", "StockOptionLevel", "JobSatisfaction"]
    key_cats = [c for c in key_cats if c in df.columns]
    plot_rates(df, key_cats, out)

    # Bảng tỷ lệ nghỉ việc theo nhóm (cho báo cáo)
    tables = []
    for col in key_cats:
        t = attrition_rate_by(df, col).reset_index().rename(columns={col: "nhom"})
        t.insert(0, "bien", col)
        tables.append(t)
    rates = pd.concat(tables, ignore_index=True)
    rates.to_csv(out / "ty_le_nghi_theo_nhom.csv", index=False)

    print("\n  Các nhóm có tỷ lệ nghỉ việc cao nhất (>= 50 người):")
    top = rates[rates["so_nv"] >= 50].sort_values("ty_le_nghi", ascending=False).head(8)
    for _, r in top.iterrows():
        print(f"    {config.label(r['bien'])} = {r['nhom']}: {r['ty_le_nghi']:.1%} ({r['so_nghi']}/{r['so_nv']})")

    num_key = ["Age", "MonthlyIncome", "YearsAtCompany", "TotalWorkingYears", "DistanceFromHome", "NumCompaniesWorked"]
    plot_numeric_by_target(df, [c for c in num_key if c in df.columns], out)

    pairs = plot_correlation(df, out)
    print("\n  Các cặp biến tương quan mạnh (|r| >= 0.7):")
    for _, r in pairs.iterrows():
        print(f"    {r['bien_1']} ~ {r['bien_2']}: r = {r['r']:.2f}")

    print(f"\n  Đã lưu biểu đồ và bảng vào: {out.relative_to(config.ROOT)}")


def main_member(member, df, out):
    """Phân tích sâu nhóm thuộc tính của một thành viên (trên toàn bộ dữ liệu)."""
    group, cols = config.EDA_GROUPS[member]
    print("=" * 70)
    print(f"BƯỚC 1 - KHÁM PHÁ DỮ LIỆU  [{config.member_label(member)}] - nhóm thuộc tính: {group}")
    print(f"  Dữ liệu: {len(df)} dòng; thuộc tính phụ trách: {cols}")
    disc = [c for c in cols if is_discrete(df[c])]
    cont = [c for c in cols if c not in disc]
    if disc:
        plot_rates(df, disc, out, "01_ty_le_nghi_theo_thuoc_tinh.png")
    if cont:
        plot_numeric_by_target(df, cont, out, "02_phan_phoi_theo_nhan.png")
    tests = association_tests(df, cols)
    tests.to_csv(out / "kiem_dinh_lien_quan.csv", index=False)
    print("\n  Kiểm định mức liên quan tới nghỉ việc (mức ý nghĩa 0,05):")
    for _, r in tests.iterrows():
        print(f"    {config.label(r['Thuộc tính']):40s} {r['Kiểm định']:15s} p = {r['p-value']:.2e}  "
              f"{r['Thước đo ảnh hưởng']} = {r['Cỡ ảnh hưởng']:.3f}  -> liên quan: {r['Liên quan (p < 0,05)']}"
              f"  ({r['Mô tả']})")
    print(f"\n  Đã lưu biểu đồ và bảng vào: {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main(config.parse_member())
