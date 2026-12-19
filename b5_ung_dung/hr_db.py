"""
CSDL nhân viên (SQLite) cho hệ thống quản lý nhân sự mini.
Lần chạy đầu: nạp các nhân viên ĐANG LÀM VIỆC (Attrition = No) từ file dữ liệu.
"""
import sqlite3

import pandas as pd

import config

TABLE = "nhan_vien"


def _connect():
    return sqlite3.connect(config.DB_PATH)


def init_db(force: bool = False):
    if config.DB_PATH.exists() and not force:
        return
    df = pd.read_csv(config.DATA_PATH)
    df = df[df[config.TARGET] != config.POSITIVE_LABEL].drop(columns=[config.TARGET])
    # Bỏ cột hằng số, giữ mã nhân viên làm khoá
    df = df.drop(columns=[c for c in config.DROP_COLS if c != config.ID_COL and c in df.columns])
    with _connect() as con:
        df.to_sql(TABLE, con, index=False, if_exists="replace")


def get_all() -> pd.DataFrame:
    with _connect() as con:
        return pd.read_sql(f'SELECT * FROM {TABLE} ORDER BY "{config.ID_COL}"', con)


def get(emp_id: int):
    with _connect() as con:
        df = pd.read_sql(f'SELECT * FROM {TABLE} WHERE "{config.ID_COL}" = ?', con, params=(int(emp_id),))
    return None if df.empty else df.iloc[0].to_dict()


def next_id() -> int:
    with _connect() as con:
        v = con.execute(f'SELECT MAX("{config.ID_COL}") FROM {TABLE}').fetchone()[0]
    return int(v or 0) + 1


def insert(record: dict) -> int:
    record = {config.ID_COL: next_id(), **record}
    cols = ", ".join(f'"{c}"' for c in record)
    marks = ", ".join("?" for _ in record)
    with _connect() as con:
        con.execute(f"INSERT INTO {TABLE} ({cols}) VALUES ({marks})", list(record.values()))
    return record[config.ID_COL]


def update(emp_id: int, record: dict):
    sets = ", ".join(f'"{c}" = ?' for c in record)
    with _connect() as con:
        con.execute(f'UPDATE {TABLE} SET {sets} WHERE "{config.ID_COL}" = ?', [*record.values(), int(emp_id)])


def delete(emp_id: int):
    with _connect() as con:
        con.execute(f'DELETE FROM {TABLE} WHERE "{config.ID_COL}" = ?', (int(emp_id),))
