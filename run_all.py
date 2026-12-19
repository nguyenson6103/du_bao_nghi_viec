"""Chạy quy trình KPDL (bước 1 -> 4) trên toàn bộ 1.470 dòng.

  python run_all.py            # cả nhóm: tổng quan dữ liệu, 4 phần việc (4 kỹ thuật), tổng hợp
  python run_all.py --phan 2   # chỉ phần việc 2 (Boosting): bước 1 -> 4 với kỹ thuật và nhóm thuộc tính của phần đó

Sau đó mở ứng dụng (bước 5):  streamlit run b5_ung_dung/app.py"""
import time

import b1_kham_pha_du_lieu as b1
import b2_tien_xu_ly as b2
import b3_mo_hinh_hoa as b3
import b4_danh_gia as b4
import config


def run_member(member):
    for step in (b1, b2, b3, b4):
        step.main(member)


if __name__ == "__main__":
    t0 = time.time()
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    member = config.parse_member()
    if member:
        run_member(member)
    else:
        b1.main()          # tổng quan toàn bộ dữ liệu
        b2.main()          # bảng phân công, các fold dùng chung
        b3.main()          # danh sách mô hình của từng kỹ thuật
        for m in config.PARTS:
            run_member(m)
        import b4_tong_hop
        b4_tong_hop.main()  # so sánh 4 kỹ thuật, mô hình kết hợp, chọn mô hình chính thức
    print(f"\nHoàn tất sau {time.time() - t0:.0f} giây. Mở ứng dụng: streamlit run b5_ung_dung/app.py")
