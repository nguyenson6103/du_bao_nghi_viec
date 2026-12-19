"""Kiểm thử nhanh:  python -m pytest -q   (chạy từ thư mục dự án)"""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

import config
from b1_kham_pha_du_lieu import association_tests, load_raw
from b2_tien_xu_ly import clean, prepare_data, shared_folds
from b3_mo_hinh_hoa import DON, TICH_HOP, build_pipeline, get_models
from b4_danh_gia import find_threshold


def test_clean_bo_cot_id_va_hang_so():
    X, y = clean(load_raw())
    assert not set(config.DROP_COLS) & set(X.columns)
    assert config.TARGET not in X.columns
    assert set(y.unique()) == {0, 1}


def test_moi_nguoi_dung_toan_bo_du_lieu_va_chung_fold():
    X, y = prepare_data()
    assert len(X) == 1470
    f1 = [va.tolist() for _, va in shared_folds().split(X, y)]
    f2 = [va.tolist() for _, va in shared_folds().split(X, y)]
    assert f1 == f2                                           # cùng hạt giống => cùng các fold
    assert sorted(sum(f1, [])) == list(range(len(X)))         # mỗi dòng nằm trong đúng một fold kiểm định
    rates = [y.iloc[va].mean() for va in f1]
    assert max(rates) - min(rates) < 0.01                     # phân tầng: tỷ lệ nghỉ như nhau ở mọi fold


def test_moi_phan_viec_mot_ky_thuat_khac_nhau():
    seen = set()
    for m in config.PARTS:
        models = get_models(m)
        groups = {g for g, _, _ in models.values()}
        assert groups == {DON, TICH_HOP}                      # có mốc đơn và mô hình tích hợp
        ens = frozenset(k for k, (g, _, _) in models.items() if g == TICH_HOP)
        assert ens and ens not in seen                        # kỹ thuật của mỗi người khác nhau
        seen.add(ens)
    assert len(set(config.TECHNIQUES.values())) == len(config.PARTS)
    # mỗi phần việc có đúng một người phụ trách, là thành viên hiện tại của nhóm; ai cũng có việc
    assert set(config.OWNER) == set(config.PARTS) == set(config.EDA_GROUPS)
    assert set(config.OWNER.values()) == set(config.MEMBERS)


def test_nhom_thuoc_tinh_khong_trung_va_kiem_dinh_chay_duoc():
    allcols = [c for _, cols in config.EDA_GROUPS.values() for c in cols]
    assert len(allcols) == len(set(allcols))
    t = association_tests(load_raw(), config.EDA_GROUPS[2][1])
    assert t["p-value"].between(0, 1).all()


def test_pipeline_chiu_duoc_gia_tri_moi():
    X, y = prepare_data()
    pipe = build_pipeline(LogisticRegression(max_iter=2000)).fit(X, y)
    row = X.iloc[[0]].copy()
    row["JobRole"] = "Vị trí chưa từng có"   # giá trị phân loại chưa thấy khi train
    p = pipe.predict_proba(row)[0, 1]
    assert 0 <= p <= 1


def test_nguong_nam_trong_0_1():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    proba = np.clip(y * 0.3 + rng.random(200) * 0.7, 0, 1)
    for s in ("f1", "recall"):
        assert 0 < find_threshold(y, proba, s) < 1


@pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="chưa chạy run_all.py")
def test_du_doan_tu_mo_hinh_da_luu():
    from du_doan import predict
    df = load_raw().head(20)
    out = predict(df)
    assert out["xac_suat"].between(0, 1).all()
    assert set(out["muc_rui_ro"]) <= {"Thấp", "Trung bình", "Cao"}
    # thiếu cột -> vẫn dự đoán được và báo lại cột thiếu
    out2 = predict(df.drop(columns=["DailyRate"]))
    assert out2.attrs["missing"] == ["DailyRate"]


@pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="chưa chạy run_all.py")
def test_cham_diem_csv_hang_loat():
    import io
    from du_doan import score_csv
    raw = load_raw().head(30)
    buf = io.StringIO()
    raw.drop(columns=["DailyRate"]).to_csv(buf, index=False)   # file CSV thiếu 1 cột
    buf.seek(0)
    out = score_csv(pd.read_csv(buf))
    assert len(out) == 30
    assert out["xac_suat"].is_monotonic_decreasing                    # xếp giảm dần theo xác suất
    assert out.attrs["missing"] == ["DailyRate"]
    assert {"xac_suat", "du_bao", "muc_rui_ro"} <= set(out.columns)


def test_muc_rui_ro_theo_nguong():
    from du_doan import risk_level
    for thr in (0.3, 0.5, 0.73):
        assert risk_level(thr + 0.01, thr) == "Cao"
        assert risk_level(thr * 0.7, thr) == "Trung bình"
        assert risk_level(thr * 0.3, thr) == "Thấp"


@pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="chưa chạy run_all.py")
def test_shap_cong_lai_bang_xac_suat():
    from du_doan import explain, load_bundle, predict
    rec = load_raw().drop(columns=[config.TARGET]).iloc[0].to_dict()
    e = explain(rec, n_perm=4, n_background=10)
    p = predict(pd.DataFrame([rec]))["xac_suat"].iloc[0]
    # tính chất cộng của SHAP: xác suất cơ sở + tổng đóng góp = xác suất của nhân viên
    assert abs(e.attrs["co_so"] + e["dong_gop"].sum() - p) < 1e-6
    assert set(e["thuoc_tinh"]) == set(load_bundle()["schema"]["features"])
    assert e["dong_gop"].abs().is_monotonic_decreasing


@pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="chưa chạy run_all.py")
def test_neu_thay_doi():
    from du_doan import what_if
    rec = load_raw().drop(columns=[config.TARGET]).iloc[0].to_dict()   # nhân viên có làm thêm giờ
    assert rec["OverTime"] == "Yes"
    w = what_if(rec, {"OverTime": "No"})
    assert w["sau"] < w["truoc"]                       # bỏ làm thêm giờ => rủi ro giảm
    assert what_if(rec, {})["sau"] == w["truoc"]       # không đổi gì => giữ nguyên
