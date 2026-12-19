"""
BƯỚC 5 - PHÂN PHỐI / SỬ DỤNG MÔ HÌNH
====================================
Hệ thống quản lý nhân sự mini (Streamlit + SQLite), tích hợp chức năng DỰ BÁO NGHỈ VIỆC
(yêu cầu 2.4 của đề). Các chức năng quản lý chỉ ở mức tối thiểu vì không phải mục tiêu học phần.

Chạy (từ thư mục dự án):  streamlit run b5_ung_dung/app.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # để import được config, du_doan

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import config
from b5_ung_dung import hr_db
from du_doan import explain, load_bundle, predict, score_csv, what_if

st.set_page_config(page_title="Quản lý nhân sự - Dự báo nghỉ việc", page_icon="👥", layout="wide")


def available_models() -> dict:
    """Các mô hình đã huấn luyện: chính thức, kết hợp 4 kỹ thuật và mô hình của từng thành viên."""
    opts = {"Mô hình chính thức": config.MODEL_PATH,
            f"Kết hợp {len(config.PARTS)} kỹ thuật": config.MODEL_DIR / "ket_hop.joblib"}
    for i in config.PARTS:
        opts[config.member_label(i)] = config.model_file(i)
    return {k: v for k, v in opts.items() if v.exists()}


MODELS = available_models()
if not MODELS:
    st.error("Chưa có mô hình. Hãy chạy `python run_all.py` trước.")
    st.stop()

st.sidebar.title("👥 Quản lý nhân sự")
model_choice = st.sidebar.selectbox("Mô hình dùng để dự báo", list(MODELS))
bundle = load_bundle(str(MODELS[model_choice]))
schema = bundle["schema"]
hr_db.init_db()

LIST_COLS = [config.ID_COL, "Age", "Department", "JobRole", "JobLevel", "MonthlyIncome",
             "OverTime", "YearsAtCompany"]
RISK_ICON = {"Cao": "🔴", "Trung bình": "🟠", "Thấp": "🟢"}


def vn(df: pd.DataFrame) -> pd.DataFrame:
    """Đổi tên cột sang tiếng Việt để hiển thị."""
    return df.rename(columns=config.COLUMN_LABELS)


@st.cache_data
def history_reference() -> dict:
    """Số liệu lịch sử để giải thích kết quả: TB nhóm nghỉ / ở lại (biến số), tỷ lệ nghỉ theo nhóm (phân loại)."""
    raw = pd.read_csv(config.DATA_PATH)
    left = raw[config.TARGET] == config.POSITIVE_LABEL
    ref = {}
    for c in schema["numeric"]:
        ref[c] = f"TB người nghỉ: {raw.loc[left, c].mean():,.1f} | ở lại: {raw.loc[~left, c].mean():,.1f}"
    for c in schema["categorical"]:
        rate = left.groupby(raw[c]).mean()
        ref[c] = {k: f"Tỷ lệ nghỉ của nhóm này: {v:.0%} (chung: {left.mean():.0%})" for k, v in rate.items()}
    return ref


def employee_form(defaults: dict, key: str) -> dict:
    """Sinh form nhập liệu tự động từ schema của mô hình (đổi dữ liệu -> form tự đổi theo)."""
    values = {}
    cols = st.columns(3)
    for i, c in enumerate(schema["features"]):
        with cols[i % 3]:
            if c in schema["categorical"]:
                opts = schema["categorical"][c]
                cur = str(defaults.get(c, opts[0]))
                values[c] = st.selectbox(config.label(c), opts,
                                         index=opts.index(cur) if cur in opts else 0, key=f"{key}_{c}")
            else:
                s = schema["numeric"][c]
                cur = defaults.get(c, s["median"])
                cur = s["median"] if pd.isna(cur) else cur
                if s["is_int"]:
                    lo, hi, cur = int(min(s["min"], cur)), int(max(s["max"], cur)), int(cur)
                    values[c] = st.number_input(config.label(c), lo, hi, cur, step=1, key=f"{key}_{c}")
                else:
                    lo, hi = float(min(s["min"], cur)), float(max(s["max"], cur))
                    values[c] = st.number_input(config.label(c), lo, hi, float(cur), key=f"{key}_{c}")
    return values


@st.cache_data(show_spinner="Đang tính giải thích SHAP…")
def shap_for(model_key: str, items: tuple) -> pd.DataFrame:
    """Giải thích SHAP (cache theo mô hình + dữ liệu nhân viên để không tính lại khi giao diện vẽ lại)."""
    return explain(dict(items), bundle)


def shap_chart(e: pd.DataFrame, top: int):
    """Biểu đồ đóng góp SHAP: đỏ = đẩy xác suất nghỉ lên, xanh = kéo xuống."""
    d = e.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(d) + 0.8))
    labels = [f"{config.label(c)} = {v}" for c, v in zip(d["thuoc_tinh"], d["gia_tri"])]
    ax.barh(labels, d["dong_gop"] * 100, color=["#c0392b" if v > 0 else "#2e86c1" for v in d["dong_gop"]])
    ax.axvline(0, color="#555", lw=0.8)
    ax.set_xlabel("Đóng góp vào xác suất nghỉ việc (điểm %)")
    ax.tick_params(labelsize=9)
    fig.tight_layout()
    return fig


def show_prediction(record: dict, key: str = "nv"):
    """Kết quả dự báo cho một nhân viên + giải thích SHAP riêng cho người đó + thử 'nếu thay đổi'."""
    res = predict(pd.DataFrame([record]), bundle).iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("Xác suất nghỉ việc", f"{res['xac_suat']:.1%}")
    c2.metric("Mức rủi ro", f"{RISK_ICON[res['muc_rui_ro']]} {res['muc_rui_ro']}")
    c3.metric("Ngưỡng cảnh báo của mô hình", f"{bundle['threshold']:.1%}")

    # --- Giải thích SHAP cho riêng nhân viên này
    e = shap_for(model_choice, tuple(sorted((k, record[k]) for k in schema["features"] if k in record)))
    top = config.SHAP_TOP
    st.markdown("**Vì sao mô hình dự báo như vậy? (giá trị SHAP của nhân viên này)**")
    st.caption(f"Xuất phát từ xác suất trung bình của nhóm tham chiếu ({e.attrs['co_so']:.1%}), mỗi thuộc tính của "
               f"nhân viên đẩy xác suất lên (đỏ) hoặc kéo xuống (xanh). Tổng các đóng góp = "
               f"{res['xac_suat']:.1%} − {e.attrs['co_so']:.1%}.")
    left, right = st.columns([3, 2])
    with left:
        fig = shap_chart(e, top)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        up = e[e["dong_gop"] > 0].head(3)
        down = e[e["dong_gop"] < 0].head(3)
        st.markdown("**Làm tăng rủi ro:**\n" + "".join(
            f"\n- {config.label(c)} = {v} ({d * 100:+.1f} điểm %)" for c, v, d in up.itertuples(index=False)))
        st.markdown("**Làm giảm rủi ro:**\n" + "".join(
            f"\n- {config.label(c)} = {v} ({d * 100:+.1f} điểm %)" for c, v, d in down.itertuples(index=False)))
    ref = history_reference()
    rows = []
    for _, r in e.head(top).iterrows():
        c, v = r["thuoc_tinh"], r["gia_tri"]
        h = ref[c].get(str(v), "") if isinstance(ref[c], dict) else ref[c]
        rows.append({"Yếu tố": config.label(c), "Giá trị của nhân viên": str(v),
                     "Đóng góp SHAP": f"{r['dong_gop'] * 100:+.1f} điểm %", "Tham chiếu dữ liệu lịch sử": h})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    # --- Thử "nếu thay đổi"
    with st.expander("🔧 Thử \"nếu thay đổi\" – HR có thể làm gì để giảm rủi ro?"):
        st.caption("Chỉ gồm các yếu tố bộ phận nhân sự có thể tác động (đổi danh sách trong "
                   "`config.WHAT_IF_COLS`). Kết quả là dự báo của mô hình, không phải quan hệ nhân quả.")
        changes = {}
        cols = st.columns(3)
        for i, c in enumerate([c for c in config.WHAT_IF_COLS if c in schema["features"]]):
            with cols[i % 3]:
                cur = record.get(c)
                if c in schema["categorical"]:
                    opts = schema["categorical"][c]
                    new = st.selectbox(config.label(c), opts,
                                       index=opts.index(str(cur)) if str(cur) in opts else 0, key=f"wi_{key}_{c}")
                else:
                    s_ = schema["numeric"][c]
                    lo, hi = int(min(s_["min"], cur)), int(max(s_["max"], cur))
                    new = st.number_input(config.label(c), lo, hi, int(cur), step=1, key=f"wi_{key}_{c}")
                if str(new) != str(cur):
                    changes[c] = new
        if changes:
            w = what_if(record, changes, bundle)
            d1, d2, d3 = st.columns(3)
            d1.metric("Rủi ro hiện tại", f"{w['truoc']:.1%}")
            d1.caption(f"Mức: {RISK_ICON[w['muc_truoc']]} {w['muc_truoc']}")
            d2.metric("Rủi ro sau khi đổi", f"{w['sau']:.1%}", f"{(w['sau'] - w['truoc']) * 100:+.1f} điểm %",
                      delta_color="inverse")
            d3.metric("Mức rủi ro mới", f"{RISK_ICON[w['muc_sau']]} {w['muc_sau']}")
            st.caption("Đã đổi: " + "; ".join(f"{config.label(c)}: {record.get(c)} → {v}" for c, v in changes.items()))
        else:
            st.info("Chọn giá trị khác cho ít nhất một yếu tố ở trên để xem rủi ro thay đổi thế nào.")


# ============================================================================ GIAO DIỆN
page = st.sidebar.radio("Chức năng", ["Danh sách nhân viên", "Thêm / sửa nhân viên",
                                      "🔮 Dự báo nghỉ việc", "Thông tin mô hình"])
st.sidebar.caption(f"{bundle.get('member_label', '')}\n\nThuật toán: {bundle['model_name']}\n\n"
                   f"Huấn luyện lúc: {bundle['trained_at']}")

# ---------------------------------------------------------------------------- 1. Danh sách
if page == "Danh sách nhân viên":
    st.header("Danh sách nhân viên")
    df = hr_db.get_all()
    depts = st.multiselect("Lọc theo phòng ban", sorted(df["Department"].unique()))
    if depts:
        df = df[df["Department"].isin(depts)]
    st.metric("Số nhân viên", len(df))
    st.dataframe(vn(df[LIST_COLS]), hide_index=True, width="stretch")

    with st.expander("Xoá nhân viên"):
        emp = st.number_input("Mã nhân viên cần xoá", min_value=1, step=1)
        if st.button("Xoá", type="primary"):
            if hr_db.get(emp):
                hr_db.delete(emp)
                st.success(f"Đã xoá nhân viên {emp}.")
                st.rerun()
            else:
                st.warning("Không tìm thấy mã nhân viên này.")

# ---------------------------------------------------------------------------- 2. Thêm / sửa
elif page == "Thêm / sửa nhân viên":
    st.header("Thêm / sửa nhân viên")
    mode = st.radio("Thao tác", ["Thêm mới", "Sửa"], horizontal=True)
    defaults = {}
    emp_id = None
    if mode == "Sửa":
        ids = hr_db.get_all()[config.ID_COL].tolist()
        emp_id = st.selectbox("Chọn mã nhân viên", ids)
        defaults = hr_db.get(emp_id) or {}
    with st.form("form_nv"):
        values = employee_form(defaults, key=f"{mode}_{emp_id}")
        submitted = st.form_submit_button("Lưu và dự báo")
    if submitted:
        if mode == "Thêm mới":
            emp_id = hr_db.insert(values)
            st.success(f"Đã thêm nhân viên mã {emp_id}.")
        else:
            hr_db.update(emp_id, values)
            st.success(f"Đã cập nhật nhân viên mã {emp_id}.")
        st.session_state["vua_luu"] = (emp_id, values)   # giữ kết quả khi giao diện vẽ lại (phần "nếu thay đổi")
    if st.session_state.get("vua_luu"):
        saved_id, saved = st.session_state["vua_luu"]
        st.subheader(f"Kết quả dự báo nghỉ việc – nhân viên mã {saved_id}")
        show_prediction(saved, key="luu")

# ---------------------------------------------------------------------------- 3. Dự báo
elif page == "🔮 Dự báo nghỉ việc":
    st.header("Dự báo nguy cơ nghỉ việc")
    tab1, tab2, tab3 = st.tabs(["Một nhân viên", "Toàn bộ nhân viên", "Tải CSV hàng loạt"])
    df = hr_db.get_all()

    with tab1:
        labels = {r[config.ID_COL]: f"{r[config.ID_COL]} - {r['JobRole']} ({r['Department']})"
                  for _, r in df.iterrows()}
        emp_id = st.selectbox("Chọn nhân viên", list(labels), format_func=labels.get)
        show_prediction(hr_db.get(emp_id), key=f"nv{emp_id}")

    with tab2:
        res = df.join(predict(df, bundle))
        counts = res["muc_rui_ro"].value_counts()
        c1, c2, c3 = st.columns(3)
        for col, lv in zip((c1, c2, c3), ["Cao", "Trung bình", "Thấp"]):
            col.metric(f"{RISK_ICON[lv]} Rủi ro {lv.lower()}", int(counts.get(lv, 0)))
        st.caption("Số nhân viên rủi ro cao theo phòng ban:")
        st.bar_chart(res[res["muc_rui_ro"] == "Cao"]["Department"].value_counts())
        levels = st.multiselect("Lọc mức rủi ro", ["Cao", "Trung bình", "Thấp"], default=["Cao"])
        view = res[res["muc_rui_ro"].isin(levels)].sort_values("xac_suat", ascending=False)
        show = view[LIST_COLS + ["xac_suat", "muc_rui_ro"]].rename(
            columns={"xac_suat": "Xác suất nghỉ", "muc_rui_ro": "Mức rủi ro"})
        st.dataframe(vn(show), hide_index=True, width="stretch",
                     column_config={"Xác suất nghỉ": st.column_config.ProgressColumn(
                         format="percent", min_value=0.0, max_value=1.0)})
        st.download_button("Tải danh sách (CSV)", view.to_csv(index=False).encode("utf-8-sig"),
                           file_name="du_bao_nghi_viec.csv", mime="text/csv")

    with tab3:
        st.write("Tải lên file CSV theo **định dạng gốc** (giống file IBM HR trên Kaggle, không cần mã hoá hay "
                 "chuẩn hoá trước – hệ thống tự xử lý). Dùng để chấm điểm một danh sách nhân viên bất kỳ.")
        up = st.file_uploader("Chọn file CSV", type="csv")
        if up is None:
            st.info(f"Chưa có file nào được tải lên. Có thể dùng thử file mẫu: "
                    f"`{config.DATA_PATH.relative_to(config.ROOT)}`.")
        else:
            try:
                scored = score_csv(pd.read_csv(up), bundle)
            except Exception as e:  # sai định dạng: cột số chứa chữ, file rỗng...
                st.error(f"Không đọc được file: {e}")
            else:
                if scored.attrs["missing"]:
                    st.warning("File thiếu các cột (đã điền giá trị điển hình): "
                               + ", ".join(config.label(c) for c in scored.attrs["missing"]))
                counts = scored["muc_rui_ro"].value_counts()
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Số nhân viên", len(scored))
                for col, lv in zip((c2, c3, c4), ["Cao", "Trung bình", "Thấp"]):
                    col.metric(f"{RISK_ICON[lv]} Rủi ro {lv.lower()}", int(counts.get(lv, 0)))
                # kết quả dự báo đặt ngay sau mã NV để không phải cuộn ngang mới thấy
                info = [c for c in LIST_COLS if c in scored.columns and c != config.ID_COL]
                cols = ([config.ID_COL] if config.ID_COL in scored.columns else []) + ["xac_suat", "muc_rui_ro"] + info
                show = scored[cols].rename(columns={"xac_suat": "Xác suất nghỉ", "muc_rui_ro": "Mức rủi ro"})
                st.dataframe(vn(show), hide_index=True, width="stretch",
                             column_config={"Xác suất nghỉ": st.column_config.ProgressColumn(
                                 format="percent", min_value=0.0, max_value=1.0)})
                st.download_button("Tải kết quả (CSV)", scored.to_csv(index=False).encode("utf-8-sig"),
                                   file_name="ket_qua_du_bao.csv", mime="text/csv")

# ---------------------------------------------------------------------------- 4. Mô hình
else:
    st.header("Thông tin mô hình")
    m = bundle.get("metrics") or bundle.get("test_metrics")
    st.write(f"**{model_choice}** · **Thuật toán:** {bundle['model_name']} · "
             f"**Ngưỡng:** {bundle['threshold']:.3f} · **Số dòng huấn luyện:** {bundle.get('n_train', '')}")
    if bundle.get("official"):
        st.caption(f"Mô hình chính thức là: {bundle['official_name']} – {bundle['official_reason']}")
    st.caption(f"Đánh giá: {bundle.get('eval_on', '')}")
    c = st.columns(5)
    for col, k in zip(c, ["ROC-AUC", "PR-AUC", "Recall", "Precision", "F1"]):
        col.metric(k, f"{m[k]:.3f}")
    st.caption(f"Bắt đúng {m['TP']} / {m['TP'] + m['FN']} người nghỉ việc, báo động nhầm {m['FP']} người "
               "(dự đoán ngoài mẫu).")
    cmp_csv = config.OUTPUT_DIR / "tong_hop" / "so_sanh_4_ky_thuat.csv"
    if cmp_csv.exists():
        st.subheader("So sánh 4 kỹ thuật và mô hình kết hợp")
        cmp = pd.read_csv(cmp_csv, index_col=0)
        st.dataframe(cmp[["Thành viên", "Mô hình chọn", "Ngưỡng", "PR-AUC", "ROC-AUC", "F1", "Recall",
                          "Precision"]], width="stretch")
    st.subheader("So sánh các thuật toán (cross-validation, tham số tốt nhất)")
    cv = pd.DataFrame(bundle["cv_results"])
    cols = [c_ for c_ in ["Mô hình", "Nhóm", "Tham số tốt nhất", "PR-AUC", "ROC-AUC", "F1", "Recall",
                          "Precision"] if c_ in cv.columns]
    st.dataframe(cv[cols], hide_index=True, width="stretch")
    mem = bundle.get("member")
    if mem == "ket_hop":
        img, files = config.OUTPUT_DIR / "tong_hop", ["so_sanh_4_ky_thuat.png", "ma_tran_nham_lan_chinh_thuc.png"]
    else:
        img, files = config.output_dir(mem) / "b4", ["03_ma_tran_nham_lan.png", "05_muc_do_quan_trong.png"]
    c1, c2 = st.columns(2)
    for col, f in zip((c1, c2), files):
        if (img / f).exists():
            col.image(str(img / f))
