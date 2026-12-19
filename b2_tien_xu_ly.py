"""
BƯỚC 2 - TIỀN XỬ LÝ DỮ LIỆU
===========================
Mọi thành viên dùng TOÀN BỘ 1.470 dòng và CÙNG một quy trình tiền xử lý (để kết quả so sánh được).

Nguyên tắc chống rò rỉ dữ liệu (data leakage):
  1. Mọi phép biến đổi CÓ HỌC từ dữ liệu (chuẩn hoá, mã hoá, SMOTE) đều nằm trong Pipeline,
     nên khi cross-validation chúng chỉ "học" trên phần train của từng fold.
  2. Đánh giá luôn ngoài mẫu: dự đoán cho một dòng do mô hình CHƯA học dòng đó tạo ra.

Các phép biến đổi KHÔNG học từ dữ liệu (bỏ cột ID/hằng số, tạo đặc trưng theo từng dòng)
làm được ở bất kỳ đâu mà không gây rò rỉ.

Chạy:  python b2_tien_xu_ly.py [--phan N]
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

import config
from b1_kham_pha_du_lieu import load_raw


def clean(df: pd.DataFrame):
    """Làm sạch: bỏ dòng trùng, bỏ cột ID/hằng số, tách X và y (y: 1 = nghỉ việc, 0 = ở lại)."""
    df = df.drop_duplicates()
    y = (df[config.TARGET] == config.POSITIVE_LABEL).astype(int)
    X = df.drop(columns=[config.TARGET] + [c for c in config.DROP_COLS if c in df.columns])
    return X, y


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Tạo đặc trưng mới (tính theo từng dòng, không học từ dữ liệu => không gây rò rỉ).
    Tham khảo ý tưởng từ bài AIO Conquer "Cải thiện dự báo nghỉ việc với SMOTE-NC và XAI".
    Hàm nằm TRONG pipeline nên ứng dụng chỉ cần đưa vào các cột gốc."""
    X = X.copy()
    if not config.FEATURE_ENGINEERING:
        return X
    cols = set(X.columns)
    if {"YearsAtCompany", "TotalWorkingYears"} <= cols:
        # Tỷ lệ thời gian gắn bó với công ty hiện tại trên tổng số năm đi làm
        X["TenureRatio"] = X["YearsAtCompany"] / (X["TotalWorkingYears"] + 1)
    if {"MonthlyIncome", "Age"} <= cols:
        # Thu nhập so với tuổi
        X["IncomePerAge"] = X["MonthlyIncome"] / X["Age"]
    if {"YearsSinceLastPromotion", "YearsInCurrentRole"} <= cols:
        # Số năm "đứng yên" chưa được thăng chức so với thời gian ở vị trí hiện tại
        X["PromotionLag"] = (X["YearsSinceLastPromotion"] - X["YearsInCurrentRole"]).clip(lower=0)
    return X


def build_preprocessor() -> ColumnTransformer:
    """Biến số -> chuẩn hoá (StandardScaler); biến phân loại -> One-Hot.
    Chọn cột theo kiểu dữ liệu nên đổi bộ dữ liệu khác vẫn dùng được.
    handle_unknown='ignore': gặp giá trị phân loại mới (chưa thấy khi train) thì không báo lỗi."""
    return ColumnTransformer([
        ("so", StandardScaler(), make_column_selector(dtype_include=np.number)),
        ("phan_loai", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
         make_column_selector(dtype_exclude=np.number)),
    ])


def feature_step() -> FunctionTransformer:
    """Bước tạo đặc trưng dùng trong Pipeline."""
    return FunctionTransformer(add_features)


def prepare_data():
    """Đọc -> làm sạch. Trả về X, y của TOÀN BỘ dữ liệu (1.470 dòng, cột gốc)."""
    return clean(load_raw())


def shared_folds(seed=config.RANDOM_STATE):
    """CÁC FOLD DÙNG CHUNG cho mọi thành viên: Stratified 5-fold, cùng hạt giống
    => mọi mô hình được đánh giá trên đúng cùng các lần chia, so sánh công bằng."""
    return StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=seed)


def member_info() -> pd.DataFrame:
    """Bảng phân công: mỗi phần việc gồm một kỹ thuật tích hợp và một nhóm thuộc tính."""
    X, y = prepare_data()
    rows = []
    for i in config.PARTS:
        group, cols = config.EDA_GROUPS[i]
        rows.append({"Phần việc": i, "Họ tên": config.OWNER[i], "Kỹ thuật tích hợp": config.TECHNIQUES[i],
                     "Nhóm thuộc tính khám phá": group, "Số thuộc tính": len(cols),
                     "Dữ liệu": f"toàn bộ {len(X)} dòng"})
    return pd.DataFrame(rows)


def main(member=None):
    print("=" * 70)
    print(f"BƯỚC 2 - TIỀN XỬ LÝ  [{config.member_label(member)}]")
    X, y = prepare_data()
    if member is None:
        print("  Phân công:")
        print(member_info().to_string(index=False))
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        member_info().to_csv(config.OUTPUT_DIR / "phan_cong.csv", index=False)
    print(f"  Đã bỏ các cột: {config.DROP_COLS}")
    print(f"  Dữ liệu: {X.shape}  | tỷ lệ nghỉ việc = {y.mean():.3f}")
    print(f"  Đánh giá: Stratified {config.CV_FOLDS}-fold CV dùng chung (random_state = {config.RANDOM_STATE})")
    for k, (_, va) in enumerate(shared_folds().split(X, y), start=1):
        print(f"    Fold {k}: {len(va)} dòng kiểm định, tỷ lệ nghỉ = {y.iloc[va].mean():.3f}")

    Xf = add_features(X)
    num = Xf.select_dtypes(include="number").columns.tolist()
    cat = [c for c in Xf.columns if c not in num]
    print(f"  Biến số ({len(num)}) -> StandardScaler")
    print(f"  Biến phân loại ({len(cat)}) -> One-Hot: {cat}")
    if config.FEATURE_ENGINEERING:
        print("  Đặc trưng mới: TenureRatio, IncomePerAge, PromotionLag")
    pre = build_preprocessor().fit(Xf)
    print(f"  Số đặc trưng sau mã hoá: {pre.transform(Xf).shape[1]}")
    print(f"  Xử lý mất cân bằng: {config.IMBALANCE} (thực hiện trong pipeline ở bước 3)")


if __name__ == "__main__":
    main(config.parse_member())
