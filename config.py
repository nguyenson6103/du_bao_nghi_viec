"""
CẤU HÌNH CHUNG CỦA DỰ ÁN
========================
Mọi tham số có thể thay đổi đều nằm ở đây. Muốn đổi bộ dữ liệu, đổi cách xử lý
mất cân bằng, đổi tiêu chí chọn mô hình... chỉ cần sửa file này, không cần sửa code
ở các bước b1 -> b5.
"""
from pathlib import Path

# ----------------------------------------------------------------------------
# Đường dẫn (tính từ thư mục chứa file này, nên chạy từ đâu cũng được)
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
OUTPUT_DIR = ROOT / "outputs"            # biểu đồ, bảng số liệu cho báo cáo
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "attrition_model.joblib"  # mô hình CHÍNH THỨC dùng trong ứng dụng
DB_PATH = ROOT / "b5_ung_dung" / "hr.db"  # CSDL SQLite của hệ thống quản lý nhân sự

# ----------------------------------------------------------------------------
# Phân công: bài toán chia thành 4 PHẦN VIỆC, mỗi phần = MỘT KỸ THUẬT PHÂN LỚP TÍCH HỢP + MỘT NHÓM THUỘC TÍNH
# cần khám phá. Nhóm có 3 thành viên nên Nguyễn Hùng Phương phụ trách 2 phần (Boosting và Stacking).
# Mọi phần việc dùng TOÀN BỘ 1.470 dòng và đi đủ 5 bước của quy trình.
# Đánh giá công bằng: mọi phần việc dùng CHUNG các fold cross-validation (RANDOM_STATE).
# ----------------------------------------------------------------------------
MEMBERS = ["Nguyễn Minh Phú", "Nguyễn Hùng Phương", "Nguyễn Việt Sơn"]
TECHNIQUES = {1: "Bagging", 2: "Boosting", 3: "Voting", 4: "Stacking"}   # phần việc -> kỹ thuật
OWNER = {1: "Nguyễn Minh Phú", 2: "Nguyễn Hùng Phương", 3: "Nguyễn Việt Sơn", 4: "Nguyễn Hùng Phương"}
PARTS = list(TECHNIQUES)    # [1, 2, 3, 4]
EDA_GROUPS = {
    1: ("Nhân khẩu học", ["Age", "Gender", "MaritalStatus", "Education", "EducationField", "DistanceFromHome"]),
    2: ("Công việc và thu nhập", ["Department", "JobRole", "JobLevel", "BusinessTravel", "OverTime",
                                  "MonthlyIncome", "StockOptionLevel", "PercentSalaryHike"]),
    3: ("Mức độ hài lòng và gắn kết", ["JobSatisfaction", "EnvironmentSatisfaction", "RelationshipSatisfaction",
                                       "WorkLifeBalance", "JobInvolvement", "PerformanceRating"]),
    4: ("Thâm niên và kinh nghiệm", ["TotalWorkingYears", "YearsAtCompany", "YearsInCurrentRole",
                                     "YearsSinceLastPromotion", "YearsWithCurrManager", "NumCompaniesWorked",
                                     "TrainingTimesLastYear"]),
}
REPEAT_SEED = 2026   # CV lặp 5x5 với cách chia MỚI để đo lại mô hình đã chọn (giảm lạc quan khi chọn tham số)


def member_tag(member=None) -> str:
    """'nhom' cho phần chung của cả nhóm, 'tv1'... 'tv4' cho từng phần việc (kỹ thuật)."""
    return "nhom" if member is None else f"tv{member}"


def member_label(member=None) -> str:
    if member is None:
        return "Cả nhóm"
    return f"Phần {member} – {OWNER[member]} ({TECHNIQUES[member]})"


def output_dir(member=None) -> Path:
    return OUTPUT_DIR / member_tag(member)


def model_file(member=None) -> Path:
    return MODEL_DIR / f"{member_tag(member)}.joblib"


def parse_member():
    """Đọc tham số dòng lệnh --phan N (phần việc 1-4; không có => phần chung của cả nhóm)."""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--phan", type=int, choices=PARTS, dest="phan",
                    help="phần việc: " + "; ".join(f"{k} = {TECHNIQUES[k]} ({OWNER[k]})" for k in PARTS)
                    + "; bỏ trống = cả nhóm")
    return ap.parse_args().phan

# Nguồn dữ liệu (ghi vào báo cáo - yêu cầu 2.2 của đề)
DATA_SOURCE = ("IBM HR Analytics Employee Attrition & Performance - Kaggle: "
               "https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset")

# ----------------------------------------------------------------------------
# B1 - Xác định bài toán
# ----------------------------------------------------------------------------
TARGET = "Attrition"        # cột nhãn
POSITIVE_LABEL = "Yes"      # giá trị được coi là "nghỉ việc" (lớp 1)
ID_COL = "EmployeeNumber"   # mã nhân viên: dùng trong hệ thống, KHÔNG dùng để huấn luyện

# ----------------------------------------------------------------------------
# B2 - Tiền xử lý
# ----------------------------------------------------------------------------
# Cột bị loại: hằng số (không mang thông tin) hoặc mã định danh (gây học vẹt).
DROP_COLS = ["EmployeeCount", "StandardHours", "Over18", "EmployeeNumber"]
RANDOM_STATE = 42
FEATURE_ENGINEERING = True  # tạo thêm đặc trưng (xem b2_tien_xu_ly.add_features)

# Cách xử lý mất cân bằng lớp (chỉ 16% nghỉ việc):
#   "class_weight": tăng trọng số lớp thiểu số khi huấn luyện (mặc định, không sinh dữ liệu giả)
#   "smote"       : sinh mẫu tổng hợp - chạy BÊN TRONG pipeline nên chỉ áp dụng trên phần train
#   "none"        : không xử lý (để so sánh)
IMBALANCE = "class_weight"

# ----------------------------------------------------------------------------
# B3, B4 - Mô hình hoá & đánh giá
# ----------------------------------------------------------------------------
CV_FOLDS = 5
# Thước đo chính để chọn mô hình: PR-AUC (average precision) - phù hợp dữ liệu mất cân bằng.
PRIMARY_METRIC = "average_precision"
# Mỗi thành viên chọn mô hình TÍCH HỢP tốt nhất trong kỹ thuật của mình;
# mô hình đơn (Logistic Regression, Decision Tree) được chạy để làm mốc so sánh.

# Ngưỡng quyết định (xác suất >= ngưỡng => dự báo "nghỉ việc"), chọn trên dự đoán OOF (ngoài mẫu):
#   "f1"     : ngưỡng cho F1 cao nhất
#   "recall" : ngưỡng lớn nhất vẫn đạt Recall >= TARGET_RECALL (ưu tiên không bỏ sót)
THRESHOLD_STRATEGY = "f1"
TARGET_RECALL = 0.75
MEDIUM_RISK_RATIO = 0.5     # mức rủi ro: Cao >= ngưỡng; Trung bình >= ngưỡng x 0,5; còn lại Thấp
# Thử "nếu thay đổi" trong ứng dụng: chỉ các thuộc tính bộ phận nhân sự có thể tác động được
# (không thể "đổi tuổi" hay "đổi giới tính"). Thêm/bớt cột ở đây, giao diện tự đổi theo.
WHAT_IF_COLS = ["OverTime", "BusinessTravel", "StockOptionLevel", "MonthlyIncome",
                "EnvironmentSatisfaction", "WorkLifeBalance", "YearsSinceLastPromotion"]
SHAP_TOP = 8                # số yếu tố hiển thị trong phần giải thích SHAP của từng nhân viên

# ----------------------------------------------------------------------------
# B5 - Nhãn tiếng Việt cho các cột (dùng trong ứng dụng). Cột không có ở đây sẽ hiện tên gốc.
# ----------------------------------------------------------------------------
COLUMN_LABELS = {
    "EmployeeNumber": "Mã NV",
    "Age": "Tuổi",
    "BusinessTravel": "Tần suất công tác",
    "DailyRate": "Đơn giá ngày",
    "Department": "Phòng ban",
    "DistanceFromHome": "Khoảng cách nhà - công ty (km)",
    "Education": "Trình độ học vấn (1-5)",
    "EducationField": "Ngành học",
    "EnvironmentSatisfaction": "Hài lòng môi trường (1-4)",
    "Gender": "Giới tính",
    "HourlyRate": "Đơn giá giờ",
    "JobInvolvement": "Mức độ gắn kết (1-4)",
    "JobLevel": "Cấp bậc (1-5)",
    "JobRole": "Vị trí công việc",
    "JobSatisfaction": "Hài lòng công việc (1-4)",
    "MaritalStatus": "Tình trạng hôn nhân",
    "MonthlyIncome": "Thu nhập tháng",
    "MonthlyRate": "Đơn giá tháng",
    "NumCompaniesWorked": "Số công ty đã làm",
    "OverTime": "Làm thêm giờ",
    "PercentSalaryHike": "% tăng lương gần nhất",
    "PerformanceRating": "Đánh giá hiệu suất (1-4)",
    "RelationshipSatisfaction": "Hài lòng quan hệ (1-4)",
    "StockOptionLevel": "Mức cổ phần thưởng (0-3)",
    "TotalWorkingYears": "Tổng số năm đi làm",
    "TrainingTimesLastYear": "Số lần đào tạo năm qua",
    "WorkLifeBalance": "Cân bằng công việc - cuộc sống (1-4)",
    "YearsAtCompany": "Số năm tại công ty",
    "YearsInCurrentRole": "Số năm ở vị trí hiện tại",
    "YearsSinceLastPromotion": "Số năm từ lần thăng chức cuối",
    "YearsWithCurrManager": "Số năm với quản lý hiện tại",
}


def label(col: str) -> str:
    """Tên hiển thị tiếng Việt của một cột."""
    return COLUMN_LABELS.get(col, col)
