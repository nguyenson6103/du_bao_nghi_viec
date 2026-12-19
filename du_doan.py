"""
DỰ ĐOÁN - dùng chung cho ứng dụng (bước 5) và cho mọi chương trình khác muốn gọi mô hình.

    from du_doan import predict
    ket_qua = predict(df_nhan_vien)   # df có các cột gốc như file CSV (thừa cột cũng được)
"""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

import config


class KetHopMoHinh(ClassifierMixin, BaseEstimator):
    """Mô hình kết hợp (soft voting) các mô hình đã huấn luyện sẵn của từng thành viên:
    xác suất = trung bình xác suất của các mô hình. Mỗi mô hình con học trên một phần dữ liệu
    KHÁC NHAU, nên đây cũng là một kỹ thuật phân lớp tích hợp."""

    def __init__(self, models=None, names=None):
        self.models = models
        self.names = names

    def fit(self, X=None, y=None):  # các mô hình con đã được huấn luyện ở b4_danh_gia.py
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


@lru_cache(maxsize=1)
def load_bundle(path: str = str(config.MODEL_PATH)) -> dict:
    """Đọc mô hình đã lưu ở bước 4 (pipeline + ngưỡng + schema)."""
    return joblib.load(path)


def prepare_input(df: pd.DataFrame, schema: dict):
    """Lấy đúng các cột mô hình cần, đúng kiểu dữ liệu. Cột thiếu được điền giá trị điển hình
    (trung vị biến số / giá trị đầu tiên của biến phân loại). Trả về (X, danh_sách_cột_thiếu)."""
    df = df.copy()
    missing = [c for c in schema["features"] if c not in df.columns]
    for c in missing:
        df[c] = schema["numeric"][c]["median"] if c in schema["numeric"] else schema["categorical"][c][0]
    for c in schema["numeric"]:
        df[c] = pd.to_numeric(df[c], errors="raise")
    for c in schema["categorical"]:
        df[c] = df[c].astype(str)
    return df[schema["features"]], missing


def risk_level(p: float, threshold: float, medium_ratio: float = config.MEDIUM_RISK_RATIO) -> str:
    """Cao: xác suất >= ngưỡng (mô hình dự báo sẽ nghỉ); Trung bình: >= ngưỡng x medium_ratio (cần theo dõi);
    Thấp: còn lại. Chia theo ngưỡng của chính mô hình nên mỗi mô hình đều có đủ 3 mức."""
    if p >= threshold:
        return "Cao"
    if p >= threshold * medium_ratio:
        return "Trung bình"
    return "Thấp"


def predict(df: pd.DataFrame, bundle: dict = None) -> pd.DataFrame:
    """Trả về DataFrame: xac_suat (xác suất nghỉ việc), du_bao (1 = nghỉ), muc_rui_ro."""
    b = bundle or load_bundle()
    X, missing = prepare_input(df, b["schema"])
    proba = b["pipeline"].predict_proba(X)[:, 1]
    out = pd.DataFrame(index=df.index)
    out["xac_suat"] = proba
    out["du_bao"] = (proba >= b["threshold"]).astype(int)
    out["muc_rui_ro"] = [risk_level(p, b["threshold"]) for p in proba]
    out.attrs["missing"] = missing  # các cột bị thiếu và đã được điền giá trị điển hình
    return out


@lru_cache(maxsize=4)
def _background(n: int, seed: int) -> pd.DataFrame:
    """Nhóm nhân viên 'tham chiếu' (lấy ngẫu nhiên từ dữ liệu huấn luyện) để so sánh khi giải thích."""
    raw = pd.read_csv(config.DATA_PATH)
    return raw.sample(n=min(n, len(raw)), random_state=seed).reset_index(drop=True)


def explain(record: dict, bundle: dict = None, n_perm: int = 12, n_background: int = 30,
            seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    """Giải thích MỘT dự báo bằng giá trị SHAP (Shapley), ước lượng bằng hoán vị.

    Ý tưởng: xuất phát từ một nhóm nhân viên tham chiếu, lần lượt thay từng thuộc tính bằng giá trị của
    nhân viên cần giải thích (theo một thứ tự ngẫu nhiên) và ghi lại xác suất nghỉ tăng/giảm bao nhiêu.
    Lấy trung bình trên nhiều thứ tự (mỗi thứ tự đi cả chiều xuôi lẫn ngược) => đóng góp của từng thuộc tính.
    Tính chất: tổng các đóng góp = xác suất của nhân viên - xác suất trung bình của nhóm tham chiếu.
    Làm việc trên CỘT GỐC nên dùng được cho mọi mô hình (kể cả mô hình kết hợp 4 kỹ thuật).

    Trả về DataFrame: thuoc_tinh, gia_tri, dong_gop (đơn vị: xác suất), xếp giảm dần theo |dong_gop|;
    attrs: co_so (xác suất TB nhóm tham chiếu), xac_suat (của nhân viên)."""
    b = bundle or load_bundle()
    schema = b["schema"]
    feats = schema["features"]
    x, _ = prepare_input(pd.DataFrame([record]), schema)
    bg, _ = prepare_input(_background(n_background, seed), schema)
    M, B = len(feats), len(bg)
    x_vals, bg_vals = x.iloc[0].to_numpy(object), bg.to_numpy(object)

    rng = np.random.default_rng(seed)
    perms = []
    for _ in range(n_perm):
        p = rng.permutation(M)
        perms += [p, p[::-1]]                       # cặp xuôi/ngược giảm sai số ước lượng
    # mỗi hoán vị: M+1 trạng thái (0, 1, ..., M thuộc tính đã thay), mỗi trạng thái B dòng
    blocks = []
    for p in perms:
        cur = bg_vals.copy()
        blocks.append(cur.copy())
        for j in p:
            cur[:, j] = x_vals[j]
            blocks.append(cur.copy())
    data = pd.DataFrame(np.vstack(blocks), columns=feats)
    data, _ = prepare_input(data, schema)          # trả lại đúng kiểu dữ liệu từng cột
    f = b["pipeline"].predict_proba(data)[:, 1].reshape(len(perms), M + 1, B).mean(axis=2)

    phi = np.zeros(M)
    for k, p in enumerate(perms):
        phi[p] += np.diff(f[k])
    phi /= len(perms)
    out = pd.DataFrame({"thuoc_tinh": feats, "gia_tri": [record.get(c, x_vals[i]) for i, c in enumerate(feats)],
                        "dong_gop": phi})
    out = out.reindex(out["dong_gop"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    out.attrs["co_so"] = float(f[:, 0].mean())
    out.attrs["xac_suat"] = float(f[:, -1].mean())
    return out


def what_if(record: dict, changes: dict, bundle: dict = None) -> dict:
    """Thử 'nếu thay đổi': dự báo lại sau khi đổi một số thuộc tính (ví dụ bỏ làm thêm giờ)."""
    b = bundle or load_bundle()
    before = predict(pd.DataFrame([record]), b).iloc[0]
    after = predict(pd.DataFrame([{**record, **changes}]), b).iloc[0]
    return {"truoc": float(before["xac_suat"]), "sau": float(after["xac_suat"]),
            "muc_truoc": before["muc_rui_ro"], "muc_sau": after["muc_rui_ro"]}


def score_csv(df: pd.DataFrame, bundle: dict = None) -> pd.DataFrame:
    """Chấm điểm một danh sách nhân viên (ví dụ file CSV định dạng như file Kaggle, chưa cần mã hoá/chuẩn hoá).
    Trả về bảng gốc kèm xác suất, dự báo, mức rủi ro; xếp giảm dần theo xác suất.
    attrs["missing"]: các cột mô hình cần nhưng file không có (đã điền giá trị điển hình)."""
    res = predict(df, bundle)
    out = df.join(res).sort_values("xac_suat", ascending=False)
    out.attrs["missing"] = res.attrs.get("missing", [])
    return out
