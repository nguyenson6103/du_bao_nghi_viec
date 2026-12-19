"""
BƯỚC 3 - MÔ HÌNH HOÁ
====================
Mỗi phần việc là MỘT KỸ THUẬT PHÂN LỚP TÍCH HỢP (config.TECHNIQUES) trên toàn bộ dữ liệu:
  1. Bagging  : Random Forest; Bagging với cây quyết định - nhiều cây học song song trên mẫu bootstrap
  2. Boosting : AdaBoost; Gradient Boosting - các cây học nối tiếp, cây sau sửa lỗi cây trước
  3. Voting   : các tổ hợp mô hình khác loại, lấy trung bình xác suất (có thể đặt trọng số)
  4. Stacking : mô hình meta (Logistic Regression) học cách kết hợp dự đoán của các mô hình con
Ai cũng chạy thêm 2 mô hình ĐƠN làm mốc: Logistic Regression và Decision Tree.

Mỗi mô hình đi kèm một LƯỚI THAM SỐ nhỏ để tinh chỉnh (GridSearchCV ở bước 4).
Mỗi mô hình được bọc trong Pipeline: tạo đặc trưng -> mã hoá/chuẩn hoá -> (SMOTE) -> mô hình.

THÊM MÔ HÌNH MỚI: thêm một dòng (tên: (nhóm, mô hình, lưới tham số)) vào hàm của kỹ thuật tương ứng.

Chạy:  python b3_mo_hinh_hoa.py --phan N   (huấn luyện thử các mô hình của phần việc N)
"""
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

import config
from b2_tien_xu_ly import build_preprocessor, feature_step

DON = "Đơn"
TICH_HOP = "Tích hợp"
RS = config.RANDOM_STATE


def _cw(imbalance):
    return "balanced" if imbalance == "class_weight" else None


# ---- các mô hình con dùng chung (tham số mặc định hợp lý)
def make_lr(cw):
    return LogisticRegression(max_iter=3000, C=0.5, class_weight=cw)


def make_rf(cw, n=300):
    return RandomForestClassifier(n_estimators=n, min_samples_leaf=3, n_jobs=-1, random_state=RS,
                                  class_weight="balanced_subsample" if cw else None)


def make_gb(cw, n=300):
    return HistGradientBoostingClassifier(learning_rate=0.05, max_depth=3, max_iter=n, l2_regularization=1.0,
                                          class_weight=cw, random_state=RS)


def make_ada(n=300):
    # KHÔNG đặt class_weight cho cây gốc: khi chạy thử trên dữ liệu này, cây gốc có class_weight khiến
    # AdaBoost báo lỗi "tệ hơn ngẫu nhiên" (worse than random) và dừng. Bản thân AdaBoost đã tăng trọng số
    # cho MỌI mẫu bị đoán sai sau mỗi vòng (người nghỉ việc bị đoán sai nhiều nên được chú ý dần).
    return AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1), n_estimators=n,
                              learning_rate=0.5, random_state=RS)


def make_voting(cw):
    """Voting mềm LR + RF + GB (dùng cho đường học ở bước tổng hợp)."""
    return VotingClassifier([("lr", make_lr(cw)), ("rf", make_rf(cw)), ("gb", make_gb(cw))], voting="soft")


# ---- mô hình theo từng kỹ thuật: {tên: (nhóm, mô hình, lưới tham số)}
def baselines(cw):
    return {
        "Logistic Regression": (DON, make_lr(cw), {"C": [0.1, 0.5, 1.0]}),
        "Decision Tree": (DON, DecisionTreeClassifier(min_samples_leaf=10, class_weight=cw, random_state=RS),
                          {"max_depth": [3, 5, 8]}),
    }


def bagging_models(cw):
    return {
        "Random Forest": (TICH_HOP, make_rf(cw), {
            "max_depth": [None, 8], "min_samples_leaf": [1, 3, 5], "max_features": ["sqrt", 0.5]}),
        "Bagging (cây quyết định)": (TICH_HOP, BaggingClassifier(
            estimator=DecisionTreeClassifier(min_samples_leaf=3, class_weight=cw), n_estimators=200,
            n_jobs=-1, random_state=RS), {"max_samples": [0.5, 0.8, 1.0], "estimator__max_depth": [None, 6]}),
    }


def boosting_models(cw):
    return {
        "AdaBoost": (TICH_HOP, make_ada(), {
            "n_estimators": [100, 300], "learning_rate": [0.1, 0.5, 1.0], "estimator__max_depth": [1, 2]}),
        "Gradient Boosting": (TICH_HOP, make_gb(cw), {
            "learning_rate": [0.03, 0.1], "max_depth": [2, 3], "max_iter": [200, 400]}),
    }


def voting_models(cw):
    lr, rf, gb, ada = make_lr(cw), make_rf(cw), make_gb(cw), make_ada()
    return {
        "Voting mềm (LR + RF + GB)": (TICH_HOP, VotingClassifier(
            [("lr", lr), ("rf", rf), ("gb", gb)], voting="soft"),
            {"weights": [None, [2, 1, 1], [1, 2, 1], [1, 1, 2]]}),
        "Voting mềm (LR + RF + AdaBoost)": (TICH_HOP, VotingClassifier(
            [("lr", lr), ("rf", rf), ("ada", ada)], voting="soft"), {"weights": [None, [2, 1, 1]]}),
        "Voting mềm (RF + GB + AdaBoost)": (TICH_HOP, VotingClassifier(
            [("rf", rf), ("gb", gb), ("ada", ada)], voting="soft"), {"weights": [None, [1, 2, 1]]}),
    }


def stacking_models(cw):
    rf, gb, ada, lr = make_rf(cw, 200), make_gb(cw, 200), make_ada(150), make_lr(cw)
    meta = LogisticRegression(max_iter=3000, class_weight=cw)
    grid = {"final_estimator__C": [0.1, 1.0]}
    return {
        "Stacking (RF + GB + AdaBoost → LR)": (TICH_HOP, StackingClassifier(
            [("rf", rf), ("gb", gb), ("ada", ada)], final_estimator=meta, cv=3), grid),
        "Stacking (LR + RF + GB → LR)": (TICH_HOP, StackingClassifier(
            [("lr", lr), ("rf", rf), ("gb", gb)], final_estimator=meta, cv=3), grid),
        "Stacking (RF + GB + AdaBoost → LR, passthrough)": (TICH_HOP, StackingClassifier(
            [("rf", rf), ("gb", gb), ("ada", ada)], final_estimator=meta, cv=3, passthrough=True), grid),
    }


FAMILIES = {"Bagging": bagging_models, "Boosting": boosting_models, "Voting": voting_models,
            "Stacking": stacking_models}


def get_models(member, imbalance: str = config.IMBALANCE) -> dict:
    """Mô hình của một thành viên: các mô hình đơn làm mốc + các mô hình thuộc kỹ thuật được giao."""
    cw = _cw(imbalance)
    return {**baselines(cw), **FAMILIES[config.TECHNIQUES[member]](cw)}


def build_pipeline(model, imbalance: str = config.IMBALANCE):
    """Ghép tiền xử lý + mô hình thành một khối duy nhất (cũng là thứ được lưu để ứng dụng dùng).
    Tham số của mô hình trong pipeline có tiền tố 'mo_hinh__' (ví dụ mo_hinh__C)."""
    steps = [("dac_trung", feature_step()), ("tien_xu_ly", build_preprocessor())]
    if imbalance == "smote":
        # imblearn Pipeline: SMOTE chỉ chạy khi fit (trên phần train), tự bỏ qua khi predict
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline
        steps.append(("smote", SMOTE(random_state=RS)))
        steps.append(("mo_hinh", model))
        return ImbPipeline(steps)
    steps.append(("mo_hinh", model))
    return Pipeline(steps)


def main(member=None):
    from b2_tien_xu_ly import prepare_data
    print("=" * 70)
    print(f"BƯỚC 3 - MÔ HÌNH HOÁ  [{config.member_label(member)}]")
    if member is None:
        for i in config.PARTS:
            print(f"  {config.member_label(i)}: {', '.join(get_models(i))}")
        return
    X, y = prepare_data()
    for name, (group, model, grid) in get_models(member).items():
        n_cfg = 1
        for v in grid.values():
            n_cfg *= len(v)
        pipe = build_pipeline(model).fit(X, y)
        print(f"  [{group:8s}] {name:48s} {n_cfg:2d} cấu hình tham số | huấn luyện thử xong "
              f"(accuracy trên dữ liệu học = {pipe.score(X, y):.3f})")
    print("  Lưu ý: accuracy trên dữ liệu học chỉ để kiểm tra chạy được; đánh giá thật ở bước 4.")


if __name__ == "__main__":
    main(config.parse_member())
