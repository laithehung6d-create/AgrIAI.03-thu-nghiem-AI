from __future__ import annotations

import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import stat
import unicodedata
import tempfile
import uuid
import zipfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import PurePosixPath
from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st
from PIL import Image

# -----------------------------------------------------------------------------
# AGRIAI – phiên bản nâng cấp
# Giữ nguyên cơ sở dữ liệu observations và thư mục uploads của bản cũ.
# -----------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
DB_PATH = APP_DIR / "agriai_demo.sqlite3"
UPLOAD_DIR = APP_DIR / "uploads"
WEIGHTS_DIR = APP_DIR / "weights"
APHID_WEIGHTS = WEIGHTS_DIR / "best.pt"          # mô hình YOLO nhận diện rệp
LEAF_WEIGHTS = WEIGHTS_DIR / "leaf_damage.pt"    # mô hình YOLO segmentation cho lá
ROBOFLOW_MODEL_ID = "aphids-svqjl/1"  # mô hình aphid công khai của Jrichi99 trên Roboflow Universe
ROBOFLOW_API_URL = "https://serverless.roboflow.com"
UPLOAD_DIR.mkdir(exist_ok=True)
WEIGHTS_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="AgriAI | Nghiên cứu chế phẩm sinh học",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

REQUIRED_COLUMNS = [
    "record_id", "plant", "formula", "ratio", "group_type", "replicate",
    "time_hours", "aphids_alive", "aphids_dead",
    "leaf_damage_before_pct", "leaf_damage_after_pct",
    "pre_image", "post_image", "note", "source",
]

# CSS chỉ làm đẹp giao diện; không thay đổi phép tính hoặc kết quả nghiên cứu.
CUSTOM_CSS = """
<style>
:root { color-scheme: light; }
[data-testid="stAppViewContainer"] { background: #f5f8f5; color: #243b2a; }
[data-testid="stAppViewContainer"] h1, [data-testid="stAppViewContainer"] h2, [data-testid="stAppViewContainer"] h3, [data-testid="stAppViewContainer"] p, [data-testid="stAppViewContainer"] label { color: #243b2a; }
[data-testid="stHeader"] { background: rgba(245,248,245,.88); }
[data-testid="stAppViewContainer"] input, [data-testid="stAppViewContainer"] textarea { background: #ffffff; color: #243b2a; }
[data-testid="stSidebar"] { background: #edf4ee; border-right: 1px solid #dce8dd; }
[data-testid="stSidebar"] * { color: #243b2a; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1500px; }
.hero { background: linear-gradient(115deg,#174d2d 0%,#2c8050 60%,#6b9c59 100%); padding: 1.35rem 1.6rem; border-radius: 18px; color: white; margin-bottom: 1.1rem; box-shadow: 0 8px 24px rgba(27,83,48,.12); }
.hero h1 { color: white !important; margin: 0 0 .25rem 0; font-size: 2rem; }
.hero p { color: #e7f4e8; margin: 0; font-size: .96rem; }
.section-note { color: #607267; font-size: .88rem; margin-top: -.35rem; }
div[data-testid="stMetric"] { background: white; border: 1px solid #e1eae2; padding: 15px 16px; border-radius: 14px; box-shadow: 0 2px 8px rgba(25,60,35,.035); }
div[data-testid="stMetricLabel"] p { color: #5e7163; }
div[data-testid="stMetricValue"] { color: #205d36; }
.stButton button, .stDownloadButton button { border-radius: 10px; min-height: 2.55rem; font-weight: 600; }
.stButton button[kind="primary"] { background: #287746; border-color: #287746; }
div[data-testid="stForm"] { background: white; padding: 1rem 1.1rem; border: 1px solid #e1eae2; border-radius: 14px; }
div[data-testid="stDataFrame"] { border: 1px solid #e1eae2; border-radius: 12px; overflow: hidden; }
hr { border-color: #e0e9e1; }
.small-muted { color: #687b6d; font-size: .82rem; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@contextmanager
def db_connect():
    """Mở kết nối SQLite và luôn đóng sau mỗi thao tác."""
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Tạo bảng nếu chưa có; tuyệt đối không xóa bảng observations cũ."""
    with db_connect() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS observations (
                record_id TEXT PRIMARY KEY,
                plant TEXT NOT NULL,
                formula TEXT NOT NULL,
                ratio TEXT NOT NULL,
                group_type TEXT NOT NULL,
                replicate INTEGER NOT NULL,
                time_hours INTEGER NOT NULL,
                aphids_alive INTEGER NOT NULL,
                aphids_dead INTEGER NOT NULL,
                leaf_damage_before_pct REAL NOT NULL,
                leaf_damage_after_pct REAL NOT NULL,
                pre_image TEXT,
                post_image TEXT,
                note TEXT,
                source TEXT NOT NULL DEFAULT 'user'
            )
            """
        )
        # Bảng mới để lưu kết quả phân tích ảnh. Không tác động dữ liệu observations cũ.
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS photo_analyses (
                analysis_id TEXT PRIMARY KEY,
                plant TEXT NOT NULL,
                formula TEXT NOT NULL,
                ratio TEXT NOT NULL,
                group_type TEXT NOT NULL,
                replicate INTEGER NOT NULL,
                time_hours INTEGER NOT NULL,
                image_stage TEXT NOT NULL,
                analysis_type TEXT NOT NULL,
                image_path TEXT,
                detected_count INTEGER,
                damage_pct REAL,
                confidence REAL,
                model_file TEXT,
                note TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        # ------------------------------------------------------------------
        # PHASE 1-2: experiment registry, treatment/control groups, timepoints,
        # and image records. These are NEW additive tables. We do not rename,
        # drop, clear, or rewrite the legacy observations/photo_analyses tables.
        # ------------------------------------------------------------------
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                experiment_code TEXT NOT NULL UNIQUE,
                experiment_name TEXT NOT NULL,
                crop TEXT NOT NULL,
                aphid_species TEXT NOT NULL DEFAULT 'Chưa xác nhận',
                start_date TEXT NOT NULL,
                location TEXT,
                time_unit TEXT NOT NULL DEFAULT 'ngày',
                notes TEXT,
                status TEXT NOT NULL DEFAULT 'Đang thực hiện',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_groups (
                group_id TEXT PRIMARY KEY,
                experiment_id TEXT NOT NULL,
                group_code TEXT NOT NULL,
                group_name TEXT NOT NULL,
                group_type TEXT NOT NULL,
                formula TEXT,
                ratio TEXT,
                batch_code TEXT,
                planned_replicates INTEGER NOT NULL DEFAULT 3,
                notes TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(experiment_id, group_code),
                FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id) ON DELETE RESTRICT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_timepoints (
                timepoint_id TEXT PRIMARY KEY,
                experiment_id TEXT NOT NULL,
                timepoint_code TEXT NOT NULL,
                timepoint_label TEXT NOT NULL,
                time_value REAL NOT NULL,
                time_unit TEXT NOT NULL,
                sort_order INTEGER NOT NULL,
                UNIQUE(experiment_id, timepoint_code),
                UNIQUE(experiment_id, time_value, time_unit),
                FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id) ON DELETE RESTRICT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS experiment_photos (
                photo_id TEXT PRIMARY KEY,
                experiment_id TEXT NOT NULL,
                group_id TEXT NOT NULL,
                timepoint_id TEXT NOT NULL,
                replicate_no INTEGER NOT NULL,
                plant_code TEXT NOT NULL,
                leaf_code TEXT NOT NULL,
                capture_date TEXT NOT NULL,
                capture_time TEXT,
                image_purpose TEXT NOT NULL,
                camera_view TEXT NOT NULL,
                original_filename TEXT NOT NULL,
                image_path TEXT NOT NULL,
                file_sha256 TEXT NOT NULL,
                image_width INTEGER,
                image_height INTEGER,
                ai_aphid_count INTEGER,
                manual_aphid_count INTEGER,
                ai_confidence REAL,
                ai_model TEXT,
                leaf_damage_pct REAL,
                analysis_status TEXT NOT NULL DEFAULT 'Chưa phân tích',
                notes TEXT,
                created_at TEXT NOT NULL,
                UNIQUE(experiment_id, file_sha256),
                FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id) ON DELETE RESTRICT,
                FOREIGN KEY(group_id) REFERENCES experiment_groups(group_id) ON DELETE RESTRICT,
                FOREIGN KEY(timepoint_id) REFERENCES experiment_timepoints(timepoint_id) ON DELETE RESTRICT
            )
            """
        )
        # Cột mới lưu ảnh đã khoanh vùng; thêm theo kiểu an toàn cho SQLite cũ.
        existing_photo_columns = {row[1] for row in conn.execute("PRAGMA table_info(photo_analyses)").fetchall()}
        if "annotated_image_path" not in existing_photo_columns:
            conn.execute("ALTER TABLE photo_analyses ADD COLUMN annotated_image_path TEXT")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_obs_time_formula ON observations(time_hours, formula)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_photo_formula ON photo_analyses(formula, time_hours)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_group ON experiment_groups(experiment_id, group_code)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_time ON experiment_timepoints(experiment_id, sort_order)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_exp_photos_scope ON experiment_photos(experiment_id, group_id, timepoint_id)")




def normalize_group_type(value: object) -> str:
    """Chuẩn hóa cả dữ liệu cũ không dấu và dữ liệu mới có dấu."""
    raw = str(value or "").strip().lower()
    normalized = "".join(
        ch for ch in unicodedata.normalize("NFD", raw)
        if unicodedata.category(ch) != "Mn"
    )
    if normalized in {"doi chung", "control", "blank", "khong xu ly"}:
        return "Đối chứng"
    return "Xử lý"


def read_data() -> pd.DataFrame:
    with db_connect() as conn:
        df = pd.read_sql_query(
            "SELECT * FROM observations ORDER BY time_hours, formula, replicate", conn
        )
    return df if not df.empty else pd.DataFrame(columns=REQUIRED_COLUMNS)


def read_photo_analyses() -> pd.DataFrame:
    with db_connect() as conn:
        return pd.read_sql_query(
            "SELECT * FROM photo_analyses ORDER BY created_at DESC", conn
        )


def save_uploaded_file(uploaded_file, prefix: str) -> Optional[str]:
    if uploaded_file is None:
        return None
    suffix = Path(uploaded_file.name).suffix.lower() or ".jpg"
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        suffix = ".jpg"
    filename = f"{prefix}_{uuid.uuid4().hex[:12]}{suffix}"
    target = UPLOAD_DIR / filename
    target.write_bytes(uploaded_file.getvalue())
    return str(target.relative_to(APP_DIR))


def resolve_saved_path(relative_path: Optional[str]) -> Optional[Path]:
    if relative_path is None or pd.isna(relative_path):
        return None
    relative_path = str(relative_path).strip()
    if not relative_path:
        return None
    candidate = (APP_DIR / relative_path).resolve()
    try:
        candidate.relative_to(APP_DIR.resolve())
    except ValueError:
        return None
    return candidate if candidate.exists() and candidate.is_file() else None


def add_observation(values: dict) -> None:
    with db_connect() as conn:
        conn.execute(
            f"INSERT INTO observations ({','.join(REQUIRED_COLUMNS)}) VALUES ({','.join(['?'] * len(REQUIRED_COLUMNS))})",
            tuple(values.get(col) for col in REQUIRED_COLUMNS),
        )


def add_photo_analysis(values: dict) -> None:
    cols = [
        "analysis_id", "plant", "formula", "ratio", "group_type", "replicate",
        "time_hours", "image_stage", "analysis_type", "image_path", "annotated_image_path",
        "detected_count", "damage_pct", "confidence", "model_file", "note", "created_at",
    ]
    with db_connect() as conn:
        conn.execute(
            f"INSERT INTO photo_analyses ({','.join(cols)}) VALUES ({','.join(['?'] * len(cols))})",
            tuple(values.get(col) for col in cols),
        )


def read_experiments() -> pd.DataFrame:
    with db_connect() as conn:
        return pd.read_sql_query(
            "SELECT * FROM experiments ORDER BY created_at DESC", conn
        )


def read_experiment_groups(experiment_id: Optional[str] = None) -> pd.DataFrame:
    query = "SELECT * FROM experiment_groups"
    params = ()
    if experiment_id:
        query += " WHERE experiment_id = ?"
        params = (experiment_id,)
    query += " ORDER BY CASE WHEN group_type = 'Đối chứng' THEN 0 ELSE 1 END, group_code"
    with db_connect() as conn:
        return pd.read_sql_query(query, conn, params=params)


def read_experiment_timepoints(experiment_id: Optional[str] = None) -> pd.DataFrame:
    query = "SELECT * FROM experiment_timepoints"
    params = ()
    if experiment_id:
        query += " WHERE experiment_id = ?"
        params = (experiment_id,)
    query += " ORDER BY sort_order"
    with db_connect() as conn:
        return pd.read_sql_query(query, conn, params=params)


def read_experiment_photos(experiment_id: Optional[str] = None) -> pd.DataFrame:
    query = """
        SELECT p.*, e.experiment_code, e.experiment_name, e.crop,
               e.aphid_species, g.group_code, g.group_name, g.group_type,
               g.formula, g.ratio, tp.timepoint_code, tp.timepoint_label,
               tp.time_value, tp.time_unit
        FROM experiment_photos p
        JOIN experiments e ON e.experiment_id = p.experiment_id
        JOIN experiment_groups g ON g.group_id = p.group_id
        JOIN experiment_timepoints tp ON tp.timepoint_id = p.timepoint_id
    """
    params = ()
    if experiment_id:
        query += " WHERE p.experiment_id = ?"
        params = (experiment_id,)
    query += " ORDER BY e.experiment_code, g.group_code, tp.sort_order, p.replicate_no, p.plant_code, p.leaf_code"
    with db_connect() as conn:
        return pd.read_sql_query(query, conn, params=params)


def create_experiment(
    *, experiment_code: str, experiment_name: str, crop: str,
    aphid_species: str, start_date: str, location: str,
    time_unit: str, followup_values: list[float],
    planned_replicates: int, notes: str,
) -> str:
    """Create an experiment, T0, user-defined follow-up timepoints and a default control group."""
    experiment_id = uuid.uuid4().hex
    created_at = datetime.now().isoformat(timespec="seconds")
    code = experiment_code.strip().upper()
    with db_connect() as conn:
        conn.execute(
            """INSERT INTO experiments
               (experiment_id, experiment_code, experiment_name, crop, aphid_species,
                start_date, location, time_unit, notes, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'Đang thực hiện', ?)""",
            (experiment_id, code, experiment_name.strip(), crop.strip(), aphid_species,
             start_date, location.strip(), time_unit, notes.strip(), created_at),
        )
        conn.execute(
            """INSERT INTO experiment_groups
               (group_id, experiment_id, group_code, group_name, group_type, formula,
                ratio, batch_code, planned_replicates, notes, created_at)
               VALUES (?, ?, 'CTRL', 'Đối chứng không xử lý', 'Đối chứng',
                       'Không xử lý', 'Không áp dụng', '', ?,
                       'Nhóm đối chứng mặc định; theo dõi tại cùng các mốc với nhóm xử lý.', ?)""",
            (uuid.uuid4().hex, experiment_id, int(planned_replicates), created_at),
        )
        timepoints = [("T0", "Trước xử lý (mốc ban đầu)", 0.0, 0)]
        for idx, value in enumerate(followup_values, start=1):
            unit_label = "giờ" if time_unit == "giờ" else "ngày"
            display_value = int(value) if float(value).is_integer() else value
            timepoints.append((f"T{idx}", f"Sau {display_value} {unit_label}", float(value), idx))
        for code_tp, label, value, order in timepoints:
            conn.execute(
                """INSERT INTO experiment_timepoints
                   (timepoint_id, experiment_id, timepoint_code, timepoint_label,
                    time_value, time_unit, sort_order)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (uuid.uuid4().hex, experiment_id, code_tp, label, value, time_unit, order),
            )
    return experiment_id


def create_experiment_group(
    *, experiment_id: str, group_code: str, group_name: str,
    group_type: str, formula: str, ratio: str,
    batch_code: str, planned_replicates: int, notes: str,
) -> None:
    with db_connect() as conn:
        conn.execute(
            """INSERT INTO experiment_groups
               (group_id, experiment_id, group_code, group_name, group_type,
                formula, ratio, batch_code, planned_replicates, notes, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (uuid.uuid4().hex, experiment_id, group_code.strip().upper(),
             group_name.strip(), group_type, formula.strip(), ratio.strip(),
             batch_code.strip(), int(planned_replicates), notes.strip(),
             datetime.now().isoformat(timespec="seconds")),
        )


def save_experiment_photo_file(uploaded_file, experiment_code: str, group_code: str,
                               timepoint_code: str, payload: bytes) -> str:
    """Save image below uploads/experiments using sanitized folder names."""
    def safe_part(value: str) -> str:
        value = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value).strip())
        return value.strip("_")[:48] or "item"

    suffix = Path(uploaded_file.name).suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("Chỉ chấp nhận JPG, JPEG, PNG hoặc WEBP.")
    folder = UPLOAD_DIR / "experiments" / safe_part(experiment_code) / safe_part(group_code) / safe_part(timepoint_code)
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{uuid.uuid4().hex[:12]}{suffix}"
    target.write_bytes(payload)
    return str(target.relative_to(APP_DIR))


def experiment_photo_hash_exists(experiment_id: str, file_sha256: str) -> bool:
    with db_connect() as conn:
        row = conn.execute(
            "SELECT 1 FROM experiment_photos WHERE experiment_id = ? AND file_sha256 = ? LIMIT 1",
            (experiment_id, file_sha256),
        ).fetchone()
    return row is not None


def add_experiment_photo(values: dict) -> None:
    columns = [
        "photo_id", "experiment_id", "group_id", "timepoint_id", "replicate_no",
        "plant_code", "leaf_code", "capture_date", "capture_time", "image_purpose",
        "camera_view", "original_filename", "image_path", "file_sha256", "image_width",
        "image_height", "ai_aphid_count", "manual_aphid_count", "ai_confidence",
        "ai_model", "leaf_damage_pct", "analysis_status", "notes", "created_at",
    ]
    with db_connect() as conn:
        conn.execute(
            f"INSERT INTO experiment_photos ({','.join(columns)}) VALUES ({','.join(['?'] * len(columns))})",
            tuple(values.get(column) for column in columns),
        )


def photo_path_exists(relative_path: Optional[str]) -> Optional[Path]:
    return resolve_saved_path(relative_path)


def add_demo_data() -> None:
    """Dữ liệu giả lập để xem giao diện; không phải kết quả thí nghiệm."""
    times = [0, 6, 12, 24, 48]
    formulas = {
        "CT-A": {"ratio": "Tỷ lệ A", "dead": [0, 5, 12, 22, 32], "damage": [1, 1.4, 1.8, 2.4, 3]},
        "CT-B": {"ratio": "Tỷ lệ B", "dead": [0, 10, 20, 34, 42], "damage": [1, 1.8, 2.4, 3.8, 5]},
        "CT-C": {"ratio": "Tỷ lệ C", "dead": [0, 15, 27, 40, 46], "damage": [1, 3, 7, 14, 22]},
        "CT-D": {"ratio": "Tỷ lệ D", "dead": [0, 7, 16, 29, 38], "damage": [1, 1.2, 1.4, 1.7, 2]},
        "Đối chứng": {"ratio": "Không xử lý", "dead": [0, 2, 4, 6, 8], "damage": [1, 1.1, 1.2, 1.4, 1.5]},
    }
    records = []
    for formula, cfg in formulas.items():
        group_type = "Đối chứng" if formula == "Đối chứng" else "Xử lý"
        for time_idx, hour in enumerate(times):
            for rep in range(1, 4):
                dead = max(0, min(50, cfg["dead"][time_idx] + (rep - 2)))
                damage_after = max(0.0, min(100.0, cfg["damage"][time_idx] + (rep - 2) * 0.15))
                records.append({
                    "record_id": uuid.uuid4().hex,
                    "plant": f"Cây mẫu {rep}", "formula": formula, "ratio": cfg["ratio"],
                    "group_type": group_type, "replicate": rep, "time_hours": hour,
                    "aphids_alive": 50 - dead, "aphids_dead": dead,
                    "leaf_damage_before_pct": 1.0,
                    "leaf_damage_after_pct": round(damage_after, 2),
                    "pre_image": None, "post_image": None,
                    "note": "DỮ LIỆU GIẢ LẬP – chỉ dùng minh họa phần mềm", "source": "demo",
                })
    with db_connect() as conn:
        conn.execute("DELETE FROM observations WHERE source='demo'")
        cols = ",".join(REQUIRED_COLUMNS)
        marks = ",".join(["?"] * len(REQUIRED_COLUMNS))
        conn.executemany(
            f"INSERT INTO observations ({cols}) VALUES ({marks})",
            [tuple(r.get(col) for col in REQUIRED_COLUMNS) for r in records],
        )


def clear_demo_data() -> None:
    with db_connect() as conn:
        conn.execute("DELETE FROM observations WHERE source='demo'")


def calculate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Tính tỷ lệ chết theo số đã xác minh và hiệu chỉnh Abbott nếu có đối chứng."""
    if df.empty:
        return pd.DataFrame()
    data = df.copy()
    data["group_type"] = data["group_type"].apply(normalize_group_type)
    observed = pd.to_numeric(data["aphids_alive"], errors="coerce").fillna(0) + pd.to_numeric(
        data["aphids_dead"], errors="coerce"
    ).fillna(0)
    dead = pd.to_numeric(data["aphids_dead"], errors="coerce").fillna(0)
    data["mortality_pct"] = 0.0
    valid = observed > 0
    data.loc[valid, "mortality_pct"] = dead[valid] / observed[valid] * 100
    data["damage_change_pp"] = (
        pd.to_numeric(data["leaf_damage_after_pct"], errors="coerce").fillna(0)
        - pd.to_numeric(data["leaf_damage_before_pct"], errors="coerce").fillna(0)
    )

    grouped = data.groupby(
        ["formula", "ratio", "group_type", "time_hours"], as_index=False
    ).agg(
        mortality_pct=("mortality_pct", "mean"),
        damage_change_pp=("damage_change_pp", "mean"),
        damage_after_pct=("leaf_damage_after_pct", "mean"),
        n_replicates=("record_id", "nunique"),
    )
    controls = grouped[grouped["group_type"] == "Đối chứng"].groupby("time_hours", as_index=False).agg(
        control_mortality_pct=("mortality_pct", "mean"),
        control_damage_change_pp=("damage_change_pp", "mean"),
    )
    treated = grouped[grouped["group_type"] == "Xử lý"].merge(controls, on="time_hours", how="left")
    denom = 100 - treated["control_mortality_pct"]
    treated["corrected_mortality_pct"] = pd.NA
    ok = denom.notna() & (denom > 0)
    treated.loc[ok, "corrected_mortality_pct"] = (
        (treated.loc[ok, "mortality_pct"] - treated.loc[ok, "control_mortality_pct"])
        / denom[ok] * 100
    )
    treated["corrected_damage_change_pp"] = (
        treated["damage_change_pp"] - treated["control_damage_change_pp"]
    )
    return treated.sort_values(["time_hours", "formula"]).reset_index(drop=True)


@st.cache_resource(show_spinner=False)
def load_yolo_model(weights_path: str, modified_time: float):
    from ultralytics import YOLO
    return YOLO(weights_path)


def run_aphid_model(image: Image.Image, confidence_threshold: float):
    import numpy as np
    model_path = APHID_WEIGHTS if APHID_WEIGHTS.exists() else (WEIGHTS_DIR / "best.pt")
    model = load_yolo_model(str(model_path), model_path.stat().st_mtime)
    result = model.predict(np.array(image.convert("RGB")), conf=confidence_threshold, verbose=False)[0]
    boxes = result.boxes
    names = result.names if isinstance(result.names, dict) else dict(enumerate(result.names))
    count = 0
    mean_conf = None
    note = ""
    if boxes is not None and len(boxes) > 0:
        class_ids = boxes.cls.detach().cpu().numpy().astype(int).tolist()
        confs = boxes.conf.detach().cpu().numpy().tolist()
        aphid_ids = [cid for cid, name in names.items() if any(k in str(name).lower() for k in ["aphid", "rệp", "rep"]) ]
        if aphid_ids:
            selected = [i for i, cid in enumerate(class_ids) if cid in aphid_ids]
            count = len(selected)
            mean_conf = float(sum(confs[i] for i in selected) / len(selected)) if selected else None
        elif len(names) == 1:
            count = len(class_ids)
            mean_conf = float(sum(confs) / len(confs))
        else:
            count = len(class_ids)
            mean_conf = float(sum(confs) / len(confs))
            note = "Mô hình có nhiều lớp nhưng không thấy tên lớp aphid/rệp; đang đếm tất cả khung phát hiện. Cần kiểm tra lại nhãn mô hình."
    annotated = result.plot()[:, :, ::-1]
    return count, mean_conf, Image.fromarray(annotated), note


def run_leaf_segmentation(image: Image.Image, confidence_threshold: float):
    """Đo tỷ lệ vùng tổn thương trên mặt nạ leaf + damage của mô hình YOLO-seg."""
    import numpy as np
    from PIL import Image as PILImage

    if not LEAF_WEIGHTS.exists():
        raise FileNotFoundError("Chưa có weights/leaf_damage.pt")
    model = load_yolo_model(str(LEAF_WEIGHTS), LEAF_WEIGHTS.stat().st_mtime)
    result = model.predict(np.array(image.convert("RGB")), conf=confidence_threshold, verbose=False)[0]
    if result.masks is None or result.boxes is None:
        raise ValueError("Mô hình không trả về mặt nạ. Hãy kiểm tra đây có phải mô hình YOLO Segmentation hay không.")

    names = result.names if isinstance(result.names, dict) else dict(enumerate(result.names))
    cls_ids = result.boxes.cls.detach().cpu().numpy().astype(int).tolist()
    masks = result.masks.data.detach().cpu().numpy()
    width, height = image.size
    leaf_mask = np.zeros((height, width), dtype=bool)
    damage_mask = np.zeros((height, width), dtype=bool)

    damage_keys = ["damage", "injury", "lesion", "necros", "spot", "burn", "tổn", "vàng", "cháy", "đốm", "hoại"]
    leaf_keys = ["leaf", "lá", "la_cay", "healthy_leaf"]

    for idx, class_id in enumerate(cls_ids[:len(masks)]):
        label = str(names.get(class_id, class_id)).lower()
        mask = masks[idx] > 0.5
        if mask.shape != (height, width):
            mask_img = PILImage.fromarray((mask * 255).astype("uint8"))
            mask = np.array(mask_img.resize((width, height), PILImage.Resampling.NEAREST)) > 0
        if any(k in label for k in damage_keys):
            damage_mask |= mask
        elif any(k in label for k in leaf_keys):
            leaf_mask |= mask

    leaf_pixels = int(leaf_mask.sum())
    if leaf_pixels == 0:
        raise ValueError("Không tìm thấy lớp 'leaf/lá'. Mô hình cần có lớp leaf và damage được gán nhãn riêng.")
    damaged_pixels = int((damage_mask & leaf_mask).sum())
    damage_pct = damaged_pixels / leaf_pixels * 100
    annotated = Image.fromarray(result.plot()[:, :, ::-1])
    return damage_pct, annotated


def get_roboflow_api_key() -> Optional[str]:
    """Đọc khóa từ Streamlit Secrets hoặc biến môi trường; không ghi khóa vào mã nguồn."""
    key = None
    try:
        key = st.secrets.get("ROBOFLOW_API_KEY")
    except Exception:
        key = None
    key = key or os.environ.get("ROBOFLOW_API_KEY")
    return str(key).strip() if key else None


@st.cache_resource(show_spinner=False)
def load_roboflow_client(api_key: str, confidence_threshold: float):
    from inference_sdk import InferenceHTTPClient, InferenceConfiguration
    client = InferenceHTTPClient(
        api_url=ROBOFLOW_API_URL,
        api_key=api_key,
    )
    # Gửi ngưỡng tin cậy tới cả máy chủ Roboflow, không chỉ lọc ở giao diện.
    # Giữ API key trong header, không đưa khóa lên query string.
    configuration = InferenceConfiguration(
        api_key_transport="header",
        confidence_threshold=float(confidence_threshold),
    )
    return client.configure(configuration)


def run_roboflow_aphid_model(image: Image.Image, confidence_threshold: float):
    """Gọi mô hình aphid có sẵn trên Roboflow và dựng ảnh có khung đánh dấu."""
    api_key = get_roboflow_api_key()
    if not api_key:
        raise RuntimeError("Chưa cấu hình ROBOFLOW_API_KEY trong Streamlit Secrets.")
    client = load_roboflow_client(api_key, confidence_threshold)
    result = client.infer(image.convert("RGB"), model_id=ROBOFLOW_MODEL_ID)
    predictions = result.get("predictions", []) if isinstance(result, dict) else []
    if not isinstance(predictions, list):
        raise ValueError("Phản hồi từ Roboflow không có danh sách predictions hợp lệ.")

    annotated = image.convert("RGB").copy()
    from PIL import ImageDraw
    draw = ImageDraw.Draw(annotated)
    accepted = []
    unknown_classes = set()
    for prediction in predictions:
        if not isinstance(prediction, dict):
            continue
        label = str(prediction.get("class", prediction.get("class_name", "aphid"))).strip()
        label_norm = label.casefold()
        if not any(token in label_norm for token in ("aphid", "rệp", "rep")):
            unknown_classes.add(label or "(không tên)")
            continue
        try:
            confidence = float(prediction.get("confidence", 0.0))
            x = float(prediction["x"])
            y = float(prediction["y"])
            width = float(prediction["width"])
            height = float(prediction["height"])
        except (KeyError, TypeError, ValueError):
            continue
        if confidence < float(confidence_threshold):
            continue
        x1 = max(0, int(round(x - width / 2)))
        y1 = max(0, int(round(y - height / 2)))
        x2 = min(annotated.width - 1, int(round(x + width / 2)))
        y2 = min(annotated.height - 1, int(round(y + height / 2)))
        if x2 <= x1 or y2 <= y1:
            continue
        accepted.append(confidence)
        draw.rectangle((x1, y1, x2, y2), outline=(255, 50, 50), width=max(2, annotated.width // 500))
        caption = f"{label} {confidence:.2f}"
        text_box = draw.textbbox((x1, max(0, y1 - 18)), caption)
        draw.rectangle(text_box, fill=(255, 50, 50))
        draw.text((x1, max(0, y1 - 18)), caption, fill=(255, 255, 255))

    note = (
        "Mô hình thử nghiệm từ Roboflow Universe; cần kiểm tra khung đánh dấu bằng mắt. "
        f"Dịch vụ trả về {len(predictions)} dự đoán; ứng dụng chấp nhận {len(accepted)} "
        f"dự đoán với ngưỡng {float(confidence_threshold):.0%}."
    )
    if unknown_classes:
        note += " Có nhãn khác 'aphid' nên đã bỏ qua: " + ", ".join(sorted(unknown_classes)) + "."
    if not accepted:
        if not predictions:
            note += " Máy chủ không trả về dự đoán nào ở ngưỡng này. Hãy thử ảnh cận cảnh, rõ nét hoặc kiểm tra trực tiếp cùng ảnh trên trang Roboflow."
        else:
            note += " Các dự đoán trả về không đạt điều kiện nhãn/khung/độ tin cậy của ứng dụng."
    mean_conf = float(sum(accepted) / len(accepted)) if accepted else None
    return len(accepted), mean_conf, annotated, note


def save_pil_image(image: Image.Image, prefix: str) -> str:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    filename = f"{prefix}_{uuid.uuid4().hex[:12]}.png"
    target = UPLOAD_DIR / filename
    image.convert("RGB").save(target, format="PNG", optimize=True)
    return str(target.relative_to(APP_DIR))


def save_analysis_record(
    *, plant: str, formula: str, ratio: str, group_type: str,
    replicate: int, time_hours: int, image_stage: str, analysis_type: str,
    uploaded_file, detected_count: Optional[int] = None, damage_pct: Optional[float] = None,
    confidence: Optional[float] = None, model_file: Optional[str] = None, note: str = "",
):
    image_path = save_uploaded_file(uploaded_file, "analysis") if uploaded_file is not None else None
    add_photo_analysis({
        "analysis_id": uuid.uuid4().hex,
        "plant": plant, "formula": formula, "ratio": ratio,
        "group_type": group_type, "replicate": int(replicate),
        "time_hours": int(time_hours), "image_stage": image_stage,
        "analysis_type": analysis_type, "image_path": image_path, "annotated_image_path": None,
        "detected_count": detected_count, "damage_pct": damage_pct,
        "confidence": confidence, "model_file": model_file,
        "note": note, "created_at": datetime.now().isoformat(timespec="seconds"),
    })


def backup_zip_bytes() -> bytes:
    """Tạo ZIP đầy đủ: snapshot SQLite, ảnh đã tải và trọng số AI hiện có."""
    output = io.BytesIO()
    with tempfile.TemporaryDirectory() as temp_dir:
        snapshot = Path(temp_dir) / "agriai_demo.sqlite3"
        if DB_PATH.exists():
            src = sqlite3.connect(DB_PATH)
            dst = sqlite3.connect(snapshot)
            try:
                src.backup(dst)
            finally:
                dst.close()
                src.close()
        manifest = {
            "format": "AgriAI-backup",
            "backup_version": 2,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "includes": ["agriai_demo.sqlite3", "uploads/", "weights/"],
        }
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            if snapshot.exists():
                zf.write(snapshot, "agriai_demo.sqlite3")
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            for folder in [UPLOAD_DIR, WEIGHTS_DIR]:
                if folder.exists():
                    for file_path in folder.rglob("*"):
                        if file_path.is_file() and not file_path.is_symlink():
                            zf.write(file_path, str(file_path.relative_to(APP_DIR)).replace("\\", "/"))
    return output.getvalue()


def restore_backup_zip(zip_payload: bytes) -> dict:
    """Khôi phục trọn gói ZIP. Chỉ chấp nhận DB, uploads và weights; chặn ZIP path traversal."""
    max_uncompressed = 250 * 1024 * 1024
    max_entries = 5000
    staging = APP_DIR / f".agriai_restore_{uuid.uuid4().hex}"
    rollback = staging / "rollback"
    extracted = staging / "new"
    staging.mkdir(parents=True, exist_ok=False)
    extracted.mkdir()
    rollback.mkdir()
    try:
        with zipfile.ZipFile(io.BytesIO(zip_payload), "r") as zf:
            infos = [info for info in zf.infolist() if not info.is_dir()]
            if not infos or len(infos) > max_entries:
                raise ValueError("Gói ZIP rỗng hoặc chứa quá nhiều tệp.")
            if sum(info.file_size for info in infos) > max_uncompressed:
                raise ValueError("Gói sao lưu vượt giới hạn giải nén 250 MB.")
            for info in infos:
                raw_name = info.filename.replace("\\", "/")
                relative = PurePosixPath(raw_name)
                if relative.is_absolute() or ".." in relative.parts or ":" in raw_name:
                    raise ValueError("Gói ZIP có đường dẫn không an toàn.")
                if raw_name != "agriai_demo.sqlite3" and raw_name != "manifest.json" and not raw_name.startswith(("uploads/", "weights/")):
                    raise ValueError(f"Gói ZIP có tệp ngoài phạm vi cho phép: {raw_name}")
                mode = (info.external_attr >> 16) & 0xFFFF
                if stat.S_ISLNK(mode):
                    raise ValueError("Không chấp nhận liên kết tượng trưng trong gói ZIP.")
                target = (extracted / Path(*relative.parts)).resolve()
                target.relative_to(extracted.resolve())
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)

        staged_db = extracted / "agriai_demo.sqlite3"
        if not staged_db.exists():
            raise ValueError("Không tìm thấy agriai_demo.sqlite3 trong gói sao lưu.")
        check = sqlite3.connect(staged_db)
        try:
            integrity = check.execute("PRAGMA quick_check").fetchone()[0]
            tables = {row[0] for row in check.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        finally:
            check.close()
        if integrity != "ok" or "observations" not in tables:
            raise ValueError("Cơ sở dữ liệu trong ZIP không hợp lệ hoặc không phải bản sao lưu AgriAI.")

        # Sao chép trạng thái hiện tại để có thể quay lui nếu thao tác chép thất bại.
        if DB_PATH.exists():
            shutil.copy2(DB_PATH, rollback / "agriai_demo.sqlite3")
        for folder_name in ("uploads", "weights"):
            live_folder = APP_DIR / folder_name
            if live_folder.exists():
                shutil.copytree(live_folder, rollback / folder_name)

        try:
            temp_db = APP_DIR / f".agriai_db_restore_{uuid.uuid4().hex}.sqlite3"
            shutil.copy2(staged_db, temp_db)
            os.replace(temp_db, DB_PATH)
            for folder_name in ("uploads", "weights"):
                live_folder = APP_DIR / folder_name
                staged_folder = extracted / folder_name
                if live_folder.exists():
                    shutil.rmtree(live_folder)
                if staged_folder.exists():
                    shutil.copytree(staged_folder, live_folder)
                else:
                    live_folder.mkdir(parents=True, exist_ok=True)
        except Exception:
            # Khôi phục dữ liệu cũ nếu không thể thay toàn bộ gói.
            old_db = rollback / "agriai_demo.sqlite3"
            if old_db.exists():
                shutil.copy2(old_db, DB_PATH)
            for folder_name in ("uploads", "weights"):
                live_folder = APP_DIR / folder_name
                old_folder = rollback / folder_name
                if live_folder.exists():
                    shutil.rmtree(live_folder)
                if old_folder.exists():
                    shutil.copytree(old_folder, live_folder)
                else:
                    live_folder.mkdir(parents=True, exist_ok=True)
            raise

        return {"database_tables": len(tables), "restored_files": sum(1 for _ in extracted.rglob("*") if _.is_file())}
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def file_status(path: Path) -> str:
    return "Đã có" if path.exists() else "Chưa có"


init_db()

# -----------------------------------------------------------------------------
# SIDEBAR & HEADER
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🌿 AgriAI")
    st.caption("Nghiên cứu chế phẩm sinh học")
    st.divider()
    page = st.radio(
        "DANH MỤC",
        [
            "Tổng quan",
            "Quản lý thí nghiệm",
            "Tải ảnh theo thời điểm",
            "Thư viện ảnh",
            "Phân tích ảnh rệp",
            "Phân tích tổn thương lá",
            "Nhập số liệu thí nghiệm",
            "So sánh công thức",
            "Dữ liệu & sao lưu",
        ],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**Trạng thái mô hình**")
    aphid_model_ready = APHID_WEIGHTS.exists() or (WEIGHTS_DIR / "best.pt").exists() or bool(get_roboflow_api_key())
    leaf_model_ready = LEAF_WEIGHTS.exists()
    st.caption(f"{'🟢' if bool(get_roboflow_api_key()) else '⚪'} AI thử nghiệm Roboflow: {'Đã cấu hình API' if get_roboflow_api_key() else 'Chưa có API key'}")
    st.caption(f"{'🟢' if (APHID_WEIGHTS.exists() or (WEIGHTS_DIR / 'best.pt').exists()) else '⚪'} AI YOLO riêng: {file_status(APHID_WEIGHTS if APHID_WEIGHTS.exists() else WEIGHTS_DIR / 'best.pt')}")
    st.caption(f"{'🟢' if leaf_model_ready else '⚪'} AI phân tích lá: {file_status(LEAF_WEIGHTS)}")
    st.divider()
    if st.button("Nạp dữ liệu minh họa", use_container_width=True):
        add_demo_data()
        st.success("Đã nạp dữ liệu giả lập.")
        st.rerun()
    if st.button("Xóa dữ liệu minh họa", use_container_width=True):
        clear_demo_data()
        st.success("Đã xóa dữ liệu giả lập; dữ liệu thật được giữ nguyên.")
        st.rerun()

st.markdown(
    '<div class="hero"><h1>🌿 AgriAI</h1>'
    '<p>Phân tích hình ảnh rệp, đánh giá tổn thương lá và so sánh hiệu quả chế phẩm sinh học.</p></div>',
    unsafe_allow_html=True,
)

# Read after the sidebar actions so the screen refreshes from the database.
df = read_data()
metrics = calculate_metrics(df) if not df.empty else pd.DataFrame()
photo_df = read_photo_analyses()
experiments_df = read_experiments()
experiment_photos_df = read_experiment_photos()

# -----------------------------------------------------------------------------
# PAGE 1 – OVERVIEW
# -----------------------------------------------------------------------------
if page == "Tổng quan":
    st.subheader("Tổng quan nghiên cứu")
    st.markdown('<p class="section-note">Theo dõi dữ liệu thực nghiệm và trạng thái hai mô hình AI.</p>', unsafe_allow_html=True)
    total_records = len(df)
    formulas_count = df.loc[df["group_type"].apply(normalize_group_type) == "Xử lý", "formula"].nunique() if not df.empty else 0
    time_count = df["time_hours"].nunique() if not df.empty else 0
    photos_count = int((df["pre_image"].notna() | df["post_image"].notna()).sum()) if not df.empty else 0
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Bản ghi số liệu cũ", total_records)
    c2.metric("Thí nghiệm đã tạo", len(experiments_df))
    c3.metric("Nhóm xử lý/đối chứng", int(len(read_experiment_groups())))
    c4.metric("Ảnh theo thí nghiệm", len(experiment_photos_df))
    c5.metric("Mốc theo dõi cũ", time_count)
    if len(experiments_df) > 0:
        st.caption("Dữ liệu thí nghiệm mới được quản lý riêng theo mã thí nghiệm, nhóm, mốc thời gian, cây/lá và lần lặp. Bảng dữ liệu cũ vẫn được giữ nguyên.")

    m1, m2 = st.columns(2)
    with m1:
        st.markdown("#### Mô hình nhận diện rệp")
        if get_roboflow_api_key():
            st.success("Đã cấu hình AI thử nghiệm Roboflow Universe; có thể chạy nhận diện qua Internet.")
        elif aphid_model_ready:
            st.success("Đã tìm thấy trọng số YOLO riêng. Có thể thử phân tích ảnh.")
        else:
            st.info("Chưa cấu hình API Roboflow và chưa có best.pt. Xem hướng dẫn trong README để bật mô hình thử nghiệm.")
    with m2:
        st.markdown("#### Mô hình phân tích tổn thương lá")
        if leaf_model_ready:
            st.success("Đã tìm thấy leaf_damage.pt. Có thể thử phân tích ảnh.")
        else:
            st.info("Chưa có leaf_damage.pt. Tạm thời nhập tỷ lệ tổn thương đã đo/đánh giá thủ công.")

    if not df.empty:
        if (df["source"] == "demo").any():
            st.warning("Dữ liệu minh họa là dữ liệu giả lập, không được trình bày như kết quả thực nghiệm.")
        st.markdown("#### Các bản ghi gần nhất")
        st.dataframe(df.tail(8).drop(columns=["record_id"]), use_container_width=True, hide_index=True)
        if not metrics.empty:
            st.markdown("#### Tóm tắt tại mốc thời gian cuối")
            final_time = int(metrics["time_hours"].max())
            final_df = metrics[metrics["time_hours"] == final_time]
            cols = ["formula", "ratio", "n_replicates", "mortality_pct", "corrected_mortality_pct", "corrected_damage_change_pp"]
            st.dataframe(final_df[cols].round(2), use_container_width=True, hide_index=True)
    else:
        st.info("Chưa có dữ liệu thí nghiệm. Bạn có thể nạp dữ liệu minh họa hoặc thêm bản ghi thật.")

    if not photo_df.empty:
        st.markdown("#### Kết quả phân tích ảnh gần đây")
        show_cols = [c for c in ["plant", "formula", "image_stage", "analysis_type", "time_hours", "detected_count", "damage_pct", "created_at"] if c in photo_df.columns]
        st.dataframe(photo_df[show_cols].head(8), use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------
# PAGE 2 – EXPERIMENT MANAGEMENT
# -----------------------------------------------------------------------------
elif page == "Quản lý thí nghiệm":
    st.subheader("Quản lý thí nghiệm")
    st.markdown('<p class="section-note">Tạo mã thí nghiệm, nhóm đối chứng/công thức và các mốc chụp. Mỗi thí nghiệm tự có một nhóm đối chứng mặc định.</p>', unsafe_allow_html=True)
    tab_create, tab_groups, tab_progress = st.tabs(["Tạo thí nghiệm", "Nhóm xử lý & đối chứng", "Tiến độ thu thập ảnh"])

    with tab_create:
        st.markdown("#### Thông tin chung")
        with st.form("create_experiment_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                exp_code = st.text_input("Mã thí nghiệm", value="TN-001", help="Ví dụ: TN-001. Mã này không được trùng.")
                exp_name = st.text_input("Tên thí nghiệm", value="Theo dõi biến động rệp theo nhóm xử lý")
                crop = st.text_input("Cây trồng", value="Chưa xác định")
                aphid_species = st.selectbox(
                    "Loài/nhóm rệp",
                    ["Chưa xác nhận", "Aphis gossypii", "Myzus persicae", "Brevicoryne brassicae", "Rệp sáp / nhóm khác – cần xác minh"],
                )
            with c2:
                start_date = st.date_input("Ngày bắt đầu", value=datetime.now().date())
                location = st.text_input("Địa điểm / khu vực mẫu", value="")
                time_unit = st.selectbox("Đơn vị mốc theo dõi", ["ngày", "giờ"], index=0)
                initial_replicates = st.number_input("Số lần lặp dự kiến cho mỗi nhóm", min_value=1, max_value=100, value=3, help="Điều chỉnh theo đề cương đã được giáo viên/người phụ trách phê duyệt.")
            followup_text = st.text_input(
                "Các mốc sau T0, cách nhau bằng dấu phẩy",
                value="1, 3, 5, 7" if time_unit == "ngày" else "6, 24, 48, 72",
                help="Ví dụ nếu chọn ngày: 1, 3, 5, 7. T0 được tạo tự động là mốc trước xử lý. Hãy sửa theo lịch theo dõi thực tế đã được duyệt.",
            )
            exp_notes = st.text_area("Ghi chú / điều kiện nghiên cứu", value="")
            create_submitted = st.form_submit_button("Tạo thí nghiệm và các mốc theo dõi", type="primary", use_container_width=True)
        if create_submitted:
            try:
                if not exp_code.strip() or not exp_name.strip() or not crop.strip():
                    raise ValueError("Cần nhập mã thí nghiệm, tên thí nghiệm và cây trồng.")
                parsed_values = []
                for item in followup_text.split(","):
                    item = item.strip()
                    if not item:
                        continue
                    value = float(item)
                    if value <= 0:
                        raise ValueError("Các mốc sau T0 phải là số dương.")
                    if value in parsed_values:
                        raise ValueError("Mốc thời gian bị lặp. Hãy nhập mỗi mốc một lần.")
                    parsed_values.append(value)
                parsed_values.sort()
                if not parsed_values:
                    raise ValueError("Hãy nhập ít nhất một mốc theo dõi sau T0.")
                new_id = create_experiment(
                    experiment_code=exp_code, experiment_name=exp_name, crop=crop,
                    aphid_species=aphid_species, start_date=start_date.isoformat(),
                    location=location, time_unit=time_unit, followup_values=parsed_values,
                    planned_replicates=int(initial_replicates), notes=exp_notes,
                )
                st.success(f"Đã tạo thí nghiệm {exp_code.upper()} và tự tạo nhóm đối chứng CTRL cùng {len(parsed_values) + 1} mốc thời gian.")
                st.info("Tiếp theo, mở tab 'Nhóm xử lý & đối chứng' để thêm các công thức A, B, C theo đề cương.")
                st.rerun()
            except sqlite3.IntegrityError:
                st.error("Mã thí nghiệm đã tồn tại. Hãy chọn mã khác.")
            except Exception as exc:
                st.error(f"Chưa tạo được thí nghiệm: {exc}")

    with tab_groups:
        current_experiments = read_experiments()
        if current_experiments.empty:
            st.info("Chưa có thí nghiệm. Hãy tạo thí nghiệm ở tab đầu tiên.")
        else:
            exp_ids = current_experiments["experiment_id"].tolist()
            selected_exp = st.selectbox(
                "Chọn thí nghiệm",
                exp_ids,
                format_func=lambda x: f"{current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_code'].iloc[0]} – {current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_name'].iloc[0]}",
                key="group_manage_exp",
            )
            selected_exp_row = current_experiments[current_experiments["experiment_id"] == selected_exp].iloc[0]
            st.caption(f"Cây trồng: {selected_exp_row['crop']} · Loài rệp: {selected_exp_row['aphid_species']} · Bắt đầu: {selected_exp_row['start_date']}")
            existing_groups_for_exp = read_experiment_groups(selected_exp)
            ctrl_rows_for_exp = existing_groups_for_exp[existing_groups_for_exp["group_type"] == "Đối chứng"] if not existing_groups_for_exp.empty else pd.DataFrame()
            default_group_reps = int(ctrl_rows_for_exp.iloc[0]["planned_replicates"]) if not ctrl_rows_for_exp.empty else 3
            with st.form("add_experiment_group_form", clear_on_submit=True):
                st.markdown("**Thêm nhóm xử lý mới**")
                g1, g2 = st.columns(2)
                with g1:
                    group_code = st.text_input("Mã nhóm", value="CT-A", help="Ví dụ: CT-A, CT-B. Nhóm CTRL đã được tạo sẵn.")
                    group_name = st.text_input("Tên nhóm", value="Công thức A")
                    group_type = st.selectbox("Loại nhóm", ["Xử lý", "Đối chứng"])
                    formula = st.text_input("Mã công thức theo đề cương", value="CT-A")
                with g2:
                    ratio = st.text_input("Mô tả tỷ lệ / phiên bản công thức", value="Chờ xác nhận theo đề cương")
                    batch_code = st.text_input("Mã lô chế phẩm (nếu có)", value="")
                    planned_reps = st.number_input("Số lần lặp dự kiến", min_value=1, max_value=100, value=default_group_reps)
                group_notes = st.text_input("Ghi chú nhóm", value="")
                group_submitted = st.form_submit_button("Thêm nhóm", type="primary", use_container_width=True)
            if group_submitted:
                try:
                    if not group_code.strip() or not group_name.strip():
                        raise ValueError("Cần nhập mã nhóm và tên nhóm.")
                    if group_code.strip().upper() == "CTRL":
                        raise ValueError("Mã CTRL đã dành cho nhóm đối chứng mặc định.")
                    create_experiment_group(
                        experiment_id=selected_exp, group_code=group_code,
                        group_name=group_name, group_type=group_type,
                        formula=formula, ratio=ratio, batch_code=batch_code,
                        planned_replicates=int(planned_reps), notes=group_notes,
                    )
                    st.success(f"Đã thêm nhóm {group_code.upper()}.")
                    st.rerun()
                except sqlite3.IntegrityError:
                    st.error("Mã nhóm này đã tồn tại trong thí nghiệm. Hãy nhập mã khác.")
                except Exception as exc:
                    st.error(f"Không thêm được nhóm: {exc}")

            groups_now = read_experiment_groups(selected_exp)
            times_now = read_experiment_timepoints(selected_exp)
            st.markdown("#### Các nhóm của thí nghiệm")
            if not groups_now.empty:
                group_cols = ["group_code", "group_name", "group_type", "formula", "ratio", "batch_code", "planned_replicates"]
                st.dataframe(groups_now[group_cols], use_container_width=True, hide_index=True)
            st.markdown("#### Các mốc theo dõi")
            if not times_now.empty:
                st.dataframe(times_now[["timepoint_code", "timepoint_label", "time_value", "time_unit"]], use_container_width=True, hide_index=True)
            st.caption("Nhóm CTRL là đối chứng không xử lý và được theo dõi tại các mốc giống các nhóm xử lý. Không xóa hoặc bỏ qua đối chứng khi tổng hợp dữ liệu.")

    with tab_progress:
        current_experiments = read_experiments()
        if current_experiments.empty:
            st.info("Chưa có thí nghiệm để thống kê tiến độ.")
        else:
            selected_progress_exp = st.selectbox(
                "Thí nghiệm cần xem tiến độ", current_experiments["experiment_id"].tolist(),
                format_func=lambda x: f"{current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_code'].iloc[0]} – {current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_name'].iloc[0]}",
                key="progress_exp",
            )
            groups_now = read_experiment_groups(selected_progress_exp)
            times_now = read_experiment_timepoints(selected_progress_exp)
            photos_now = read_experiment_photos(selected_progress_exp)
            if groups_now.empty or times_now.empty:
                st.info("Thí nghiệm chưa có đủ nhóm hoặc mốc thời gian.")
            else:
                matrix = pd.DataFrame(0, index=groups_now["group_code"], columns=times_now["timepoint_code"])
                if not photos_now.empty:
                    counts = photos_now.groupby(["group_code", "timepoint_code"]).size()
                    for (gcode, tcode), count in counts.items():
                        if gcode in matrix.index and tcode in matrix.columns:
                            matrix.loc[gcode, tcode] = int(count)
                st.markdown("**Số ảnh đã tải theo từng nhóm và mốc**")
                st.dataframe(matrix, use_container_width=True)
                st.caption("Ô có số 0 nghĩa là chưa có ảnh được lưu tại nhóm/mốc đó. Đây là kiểm tra độ đầy đủ dữ liệu, không phải kết quả hiệu quả chế phẩm.")
                st.metric("Tổng ảnh đã lưu cho thí nghiệm", len(photos_now))

# -----------------------------------------------------------------------------
# PAGE 3 – UPLOAD PHOTOS BY EXPERIMENT / GROUP / TIMEPOINT
# -----------------------------------------------------------------------------
elif page == "Tải ảnh theo thời điểm":
    st.subheader("Tải ảnh theo nhóm và mốc thời gian")
    st.markdown('<p class="section-note">Mỗi lượt tải ảnh được gắn với một thí nghiệm, một nhóm, một mốc, một lần lặp và một mẫu cây/lá cụ thể.</p>', unsafe_allow_html=True)
    st.info("Tải ảnh đối chứng ở T0, T1, T2... giống như các nhóm xử lý. Mỗi lượt tải nên gồm ảnh cùng nhóm, cùng mốc và cùng mã cây/lá; nếu khác mẫu, hãy tạo lượt tải mới.")
    current_experiments = read_experiments()
    if current_experiments.empty:
        st.warning("Bạn chưa tạo thí nghiệm. Hãy vào 'Quản lý thí nghiệm' để tạo thí nghiệm, nhóm CTRL và lịch mốc trước.")
    else:
        exp_ids = current_experiments["experiment_id"].tolist()
        selected_exp = st.selectbox(
            "1. Chọn thí nghiệm", exp_ids,
            format_func=lambda x: f"{current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_code'].iloc[0]} – {current_experiments.loc[current_experiments['experiment_id'] == x, 'experiment_name'].iloc[0]}",
            key="upload_exp",
        )
        groups_now = read_experiment_groups(selected_exp)
        times_now = read_experiment_timepoints(selected_exp)
        if groups_now.empty or times_now.empty:
            st.warning("Thí nghiệm này chưa có nhóm hoặc mốc theo dõi. Hãy hoàn thiện ở trang Quản lý thí nghiệm.")
        else:
            with st.form("experiment_photo_upload_form", clear_on_submit=True):
                c1, c2 = st.columns(2)
                with c1:
                    selected_group_id = st.selectbox(
                        "2. Nhóm xử lý / đối chứng", groups_now["group_id"].tolist(),
                        format_func=lambda x: f"{groups_now.loc[groups_now['group_id'] == x, 'group_code'].iloc[0]} – {groups_now.loc[groups_now['group_id'] == x, 'group_name'].iloc[0]}",
                    )
                    selected_timepoint_id = st.selectbox(
                        "3. Mốc thời gian", times_now["timepoint_id"].tolist(),
                        format_func=lambda x: f"{times_now.loc[times_now['timepoint_id'] == x, 'timepoint_code'].iloc[0]} – {times_now.loc[times_now['timepoint_id'] == x, 'timepoint_label'].iloc[0]}",
                    )
                    replicate_no = st.number_input("4. Lần lặp", min_value=1, max_value=100, value=1, step=1)
                    plant_code = st.text_input("5. Mã cây / mẫu", value="C01")
                    leaf_code = st.text_input("6. Mã lá", value="L01")
                with c2:
                    capture_date = st.date_input("Ngày chụp", value=datetime.now().date())
                    capture_time = st.time_input("Giờ chụp", value=datetime.now().time().replace(second=0, microsecond=0))
                    image_purpose = st.selectbox("Mục đích ảnh", ["Cả hai: đếm rệp và đánh giá lá", "Đếm rệp", "Đánh giá tổn thương lá", "Ảnh toàn cây / tư liệu"])
                    camera_view = st.selectbox("Góc / mặt chụp", ["Mặt dưới lá", "Mặt trên lá", "Toàn bộ lá", "Cận cảnh vùng có rệp", "Toàn cây", "Khác"])
                image_notes = st.text_area("Ghi chú ảnh", value="")
                uploaded_images = st.file_uploader(
                    "7. Chọn một hoặc nhiều ảnh JPG / PNG / WEBP",
                    type=["jpg", "jpeg", "png", "webp"], accept_multiple_files=True,
                    help="Các ảnh trong một lượt tải sẽ dùng chung thông tin nhóm, thời điểm, lần lặp, mã cây và mã lá.",
                )
                upload_submitted = st.form_submit_button("Lưu ảnh vào hồ sơ thí nghiệm", type="primary", use_container_width=True)
            if uploaded_images:
                st.caption(f"Đã chọn {len(uploaded_images)} ảnh. Kiểm tra lại ảnh và thông tin mẫu trước khi lưu.")
                preview_cols = st.columns(min(4, len(uploaded_images)))
                for idx, image_file in enumerate(uploaded_images[:4]):
                    try:
                        preview_cols[idx % len(preview_cols)].image(image_file, caption=image_file.name, use_container_width=True)
                    except Exception:
                        pass
            if upload_submitted:
                if not plant_code.strip() or not leaf_code.strip():
                    st.error("Cần nhập mã cây và mã lá trước khi lưu ảnh.")
                elif not uploaded_images:
                    st.error("Bạn chưa chọn ảnh.")
                else:
                    exp_row = current_experiments[current_experiments["experiment_id"] == selected_exp].iloc[0]
                    group_row = groups_now[groups_now["group_id"] == selected_group_id].iloc[0]
                    time_row = times_now[times_now["timepoint_id"] == selected_timepoint_id].iloc[0]
                    saved_count = 0
                    duplicate_count = 0
                    failed = []
                    for image_file in uploaded_images:
                        payload = image_file.getvalue()
                        if len(payload) > 20 * 1024 * 1024:
                            failed.append(f"{image_file.name}: vượt quá 20 MB.")
                            continue
                        try:
                            image_hash = hashlib.sha256(payload).hexdigest()
                            if experiment_photo_hash_exists(selected_exp, image_hash):
                                duplicate_count += 1
                                continue
                            with Image.open(io.BytesIO(payload)) as check_image:
                                check_image.verify()
                            with Image.open(io.BytesIO(payload)) as check_image:
                                width, height = check_image.size
                                check_image.convert("RGB")
                            saved_path = save_experiment_photo_file(
                                image_file, exp_row["experiment_code"],
                                group_row["group_code"], time_row["timepoint_code"], payload,
                            )
                            try:
                                add_experiment_photo({
                                    "photo_id": uuid.uuid4().hex,
                                    "experiment_id": selected_exp,
                                    "group_id": selected_group_id,
                                    "timepoint_id": selected_timepoint_id,
                                    "replicate_no": int(replicate_no),
                                    "plant_code": plant_code.strip(),
                                    "leaf_code": leaf_code.strip(),
                                    "capture_date": capture_date.isoformat(),
                                    "capture_time": capture_time.strftime("%H:%M:%S"),
                                    "image_purpose": image_purpose,
                                    "camera_view": camera_view,
                                    "original_filename": image_file.name,
                                    "image_path": saved_path,
                                    "file_sha256": image_hash,
                                    "image_width": int(width),
                                    "image_height": int(height),
                                    "ai_aphid_count": None,
                                    "manual_aphid_count": None,
                                    "ai_confidence": None,
                                    "ai_model": None,
                                    "leaf_damage_pct": None,
                                    "analysis_status": "Chưa phân tích",
                                    "notes": image_notes.strip(),
                                    "created_at": datetime.now().isoformat(timespec="seconds"),
                                })
                                saved_count += 1
                            except Exception:
                                saved_file = resolve_saved_path(saved_path)
                                if saved_file:
                                    saved_file.unlink(missing_ok=True)
                                raise
                        except Exception as exc:
                            failed.append(f"{image_file.name}: {exc}")
                    if saved_count:
                        st.success(f"Đã lưu {saved_count} ảnh vào đúng thí nghiệm / nhóm / mốc thời gian.")
                    if duplicate_count:
                        st.warning(f"Bỏ qua {duplicate_count} ảnh trùng đã có trong thí nghiệm này.")
                    if failed:
                        st.error("Một số ảnh chưa lưu được:\n- " + "\n- ".join(failed))

    st.divider()
    st.markdown("#### Ảnh đã lưu gần đây")
    recent_photos = read_experiment_photos()
    if not recent_photos.empty and "created_at" in recent_photos.columns:
        recent_photos = recent_photos.sort_values("created_at", ascending=False)
    if recent_photos.empty:
        st.info("Chưa có ảnh thuộc hồ sơ thí nghiệm.")
    else:
        display_cols = ["experiment_code", "group_code", "timepoint_code", "replicate_no", "plant_code", "leaf_code", "original_filename", "analysis_status"]
        st.dataframe(recent_photos[display_cols].head(20), use_container_width=True, hide_index=True)
        st.markdown("**Xem nhanh ảnh mới lưu**")
        preview_rows = recent_photos.head(6).to_dict("records")
        preview_cols = st.columns(2)
        for idx, photo_row in enumerate(preview_rows):
            with preview_cols[idx % 2]:
                with st.container(border=True):
                    st.caption(f"{photo_row['experiment_code']} · {photo_row['group_code']} · {photo_row['timepoint_code']} · {photo_row['plant_code']}/{photo_row['leaf_code']}")
                    saved_path = photo_path_exists(photo_row.get("image_path"))
                    if saved_path:
                        st.image(str(saved_path), caption=photo_row["original_filename"], use_container_width=True)
                    else:
                        st.warning("Không tìm thấy tệp ảnh trên máy chủ. Có thể cần khôi phục gói sao lưu.")

# -----------------------------------------------------------------------------
# PAGE 4 – SAVED IMAGE GALLERY
# -----------------------------------------------------------------------------
elif page == "Thư viện ảnh":
    st.subheader("Thư viện ảnh đã lưu")
    st.caption("Xem lại ảnh gốc theo thí nghiệm và ảnh đầu vào/kết quả AI đã lưu.")
    gallery_experiment_photos = read_experiment_photos()
    gallery_analysis_photos = read_photo_analyses()
    gallery_kind = st.selectbox(
        "Loại ảnh",
        ["Tất cả", "Ảnh theo thí nghiệm", "Ảnh phân tích AI / thủ công", "Ảnh từ số liệu cũ"],
        key="gallery_kind",
    )
    gallery_search = st.text_input("Tìm theo mã thí nghiệm, nhóm, cây, công thức hoặc tên ảnh", key="gallery_search").strip().casefold()
    gallery_items = []
    if gallery_kind in ("Tất cả", "Ảnh theo thí nghiệm") and not gallery_experiment_photos.empty:
        for _, row in gallery_experiment_photos.iterrows():
            title = f"{row['experiment_code']} · {row['group_code']} · {row['timepoint_code']} · {row['plant_code']}/{row['leaf_code']}"
            details = f"{row['original_filename']} · {row['image_purpose']} · {row['camera_view']} · {row['analysis_status']}"
            gallery_items.append({"kind": "Ảnh theo thí nghiệm", "title": title, "details": details, "date": str(row.get("created_at", "")), "image_path": row.get("image_path"), "annotated_path": None})
    if gallery_kind in ("Tất cả", "Ảnh phân tích AI / thủ công") and not gallery_analysis_photos.empty:
        for _, row in gallery_analysis_photos.iterrows():
            title = f"{row['plant']} · {row['formula']} · {row['image_stage']} · {row['analysis_type']}"
            details = f"Đếm: {row['detected_count']} · Tin cậy: {row['confidence']} · {row['created_at']}"
            gallery_items.append({"kind": "Ảnh phân tích AI / thủ công", "title": title, "details": details, "date": str(row.get("created_at", "")), "image_path": row.get("image_path"), "annotated_path": row.get("annotated_image_path")})
    if gallery_kind in ("Tất cả", "Ảnh từ số liệu cũ") and not df.empty:
        # Các ảnh trước/sau từng được lưu trực tiếp trong bảng observations cũ.
        # Đưa cả hai loại ảnh này vào thư viện để không bỏ sót dữ liệu đời đầu.
        for _, row in df.iterrows():
            for stage_label, column_name in (("Trước xử lý", "pre_image"), ("Sau xử lý", "post_image")):
                saved_image = row.get(column_name)
                if saved_image is None or pd.isna(saved_image) or not str(saved_image).strip():
                    continue
                title = f"{row.get('plant', '')} · {row.get('formula', '')} · {stage_label}"
                details = (
                    f"{row.get('ratio', '')} · {row.get('group_type', '')} · "
                    f"Lặp {row.get('replicate', '')} · {row.get('time_hours', '')} giờ · "
                    f"Nguồn: {row.get('source', 'user')}"
                )
                gallery_items.append({
                    "kind": "Ảnh từ số liệu cũ", "title": title, "details": details,
                    "date": "", "image_path": saved_image, "annotated_path": None,
                })
    gallery_items.sort(key=lambda item: item["date"], reverse=True)
    if gallery_search:
        gallery_items = [item for item in gallery_items if gallery_search in (item["title"] + " " + item["details"]).casefold()]
    st.metric("Số ảnh phù hợp", len(gallery_items))
    if not gallery_items:
        st.info("Chưa có ảnh phù hợp. Ảnh đã lưu sẽ xuất hiện ở đây.")
    else:
        per_page = st.selectbox("Ảnh mỗi trang", [4, 8, 12, 20], index=1, key="gallery_per_page")
        max_page = max(1, (len(gallery_items) + per_page - 1) // per_page)
        if int(st.session_state.get("gallery_page", 1)) > max_page:
            st.session_state["gallery_page"] = 1
        page_no = st.number_input("Trang", min_value=1, max_value=max_page, value=1, step=1, key="gallery_page")
        start_idx = (int(page_no) - 1) * per_page
        visible_items = gallery_items[start_idx:start_idx + per_page]
        gallery_cols = st.columns(2)
        for idx, item in enumerate(visible_items):
            with gallery_cols[idx % 2]:
                with st.container(border=True):
                    st.markdown(f"**{item['title']}**")
                    st.caption(item["kind"] + " · " + item["details"])
                    original_path = resolve_saved_path(item["image_path"])
                    annotated_path = resolve_saved_path(item["annotated_path"])
                    if original_path:
                        st.image(str(original_path), caption="Ảnh gốc", use_container_width=True)
                    else:
                        st.warning("Không tìm thấy ảnh gốc trên máy chủ. Hãy nhập lại bản sao lưu ZIP nếu đã có.")
                    if annotated_path:
                        st.image(str(annotated_path), caption="Ảnh đã đánh dấu bởi AI", use_container_width=True)

# -----------------------------------------------------------------------------
# PAGE 5 – APHID AI
# -----------------------------------------------------------------------------
elif page == "Phân tích ảnh rệp":
    st.subheader("AI nhận diện và đếm rệp")
    st.markdown('<p class="section-note">Giai đoạn này dùng mô hình có sẵn để kiểm tra quy trình hoạt động của web. Kết quả chỉ mang tính thử nghiệm, chưa dùng làm kết luận khoa học.</p>', unsafe_allow_html=True)
    st.info("Mô hình thử nghiệm: Aphids của Jrichi99 trên Roboflow Universe (1 lớp aphid). Mô hình riêng của AgriAI có thể thay vào sau.")
    st.markdown("[Trang mô hình và thông tin giấy phép CC BY 4.0](https://universe.roboflow.com/jrichi99/aphids-svqjl)")
    image_source = st.radio("Nguồn ảnh", ["Chọn ảnh từ thiết bị", "Chụp ảnh bằng camera"], horizontal=True, key="aphid_image_source")
    if image_source == "Chụp ảnh bằng camera":
        upload = st.camera_input("Chụp ảnh lá có rệp", key="aphid_camera")
    else:
        upload = st.file_uploader("Chọn ảnh lá có rệp", type=["jpg", "jpeg", "png", "webp"], key="aphid_upload")
    if upload is not None:
        try:
            image = Image.open(upload).convert("RGB")
            st.image(image, caption="Ảnh đầu vào", use_container_width=True)
            meta1, meta2, meta3 = st.columns(3)
            with meta1:
                plant = st.text_input("Mã cây/mẫu", "C01", key="aphid_plant")
                formula = st.text_input("Mã công thức", "CT-A", key="aphid_formula")
            with meta2:
                ratio = st.text_input("Tỷ lệ phối trộn", "Chưa áp dụng", key="aphid_ratio")
                group_type = st.selectbox("Nhóm", ["Xử lý", "Đối chứng"], key="aphid_group")
            with meta3:
                replicate = st.number_input("Lần lặp", 1, 999, 1, key="aphid_rep")
                time_hours = st.selectbox("Thời điểm", [0, 6, 12, 24, 48, 72], key="aphid_time")
            image_stage = st.selectbox("Ảnh thuộc giai đoạn", ["Trước xử lý", "Sau xử lý"], key="aphid_stage")
            conf = st.slider("Ngưỡng tin cậy (thấp hơn = dễ phát hiện hơn, nhưng có thể tăng nhận nhầm)", 0.05, 0.90, 0.10, 0.05, key="aphid_conf")
            backend = st.radio(
                "Chọn nguồn AI",
                ["Roboflow Universe – mô hình có sẵn", "YOLO riêng – best.pt"],
                horizontal=True,
                key="aphid_backend",
            )
            model_path = APHID_WEIGHTS if APHID_WEIGHTS.exists() else (WEIGHTS_DIR / "best.pt")
            api_key = get_roboflow_api_key()
            backend_ready = bool(api_key) if backend.startswith("Roboflow") else model_path.exists()
            image_hash = hashlib.sha256(upload.getvalue()).hexdigest()
            if backend.startswith("Roboflow"):
                st.caption(f"Mã mô hình: `{ROBOFLOW_MODEL_ID}` · API chạy trên máy chủ Roboflow, cần Internet và có thể tiêu thụ hạn mức dịch vụ.")
                if not api_key:
                    st.warning("Chưa thấy ROBOFLOW_API_KEY. Hãy thêm khóa trong Streamlit Cloud → Manage app → Settings → Secrets. Không dán khóa vào mã nguồn hoặc GitHub. Xem file README đi kèm.")
            elif not model_path.exists():
                st.warning("Chưa có weights/best.pt. Bạn có thể chọn mô hình Roboflow để thử trước.")

            if backend_ready:
                if st.button("Chạy AI nhận diện rệp", type="primary", use_container_width=True):
                    try:
                        with st.spinner("Đang gửi ảnh đến mô hình AI..."):
                            if backend.startswith("Roboflow"):
                                count, mean_conf, annotated, note = run_roboflow_aphid_model(image, conf)
                                model_label = f"Roboflow Universe: {ROBOFLOW_MODEL_ID}"
                                analysis_type = "aphid_roboflow"
                            else:
                                count, mean_conf, annotated, note = run_aphid_model(image, conf)
                                model_label = model_path.name
                                analysis_type = "aphid_yolo"
                        st.session_state["aphid_result"] = {
                            "hash": image_hash, "count": count, "confidence": mean_conf,
                            "annotated": annotated, "note": note, "model": model_label,
                            "analysis_type": analysis_type,
                        }
                    except Exception as exc:
                        st.error(f"Không thể chạy mô hình: {exc}")

                result_state = st.session_state.get("aphid_result")
                if result_state and result_state.get("hash") == image_hash:
                    left, right = st.columns(2)
                    with left:
                        st.image(result_state["annotated"], caption="Ảnh sau khi AI khoanh vùng", use_container_width=True)
                    with right:
                        st.metric("Số đối tượng rệp AI phát hiện", result_state["count"])
                        if result_state["confidence"] is not None:
                            st.metric("Độ tin cậy trung bình", f"{result_state['confidence'] * 100:.1f}%")
                        if result_state["note"]:
                            st.caption(result_state["note"])
                        buffer = io.BytesIO()
                        result_state["annotated"].save(buffer, format="PNG")
                        st.download_button("Tải ảnh đã khoanh vùng", buffer.getvalue(), "aphid_detection.png", "image/png")
                    st.warning("AI có thể bỏ sót hoặc nhận nhầm rệp, đặc biệt khi ảnh khác điều kiện dữ liệu huấn luyện. Hãy đối chiếu thủ công và ghi rõ đây là kết quả thử nghiệm.")
                    if st.button("Lưu ảnh gốc và kết quả AI", type="primary"):
                        original_path = save_uploaded_file(upload, "aphid_original")
                        annotated_path = save_pil_image(result_state["annotated"], "aphid_annotated")
                        add_photo_analysis({
                            "analysis_id": uuid.uuid4().hex, "plant": plant, "formula": formula,
                            "ratio": ratio, "group_type": group_type, "replicate": int(replicate),
                            "time_hours": int(time_hours), "image_stage": image_stage,
                            "analysis_type": result_state["analysis_type"], "image_path": original_path,
                            "annotated_image_path": annotated_path,
                            "detected_count": int(result_state["count"]), "damage_pct": None,
                            "confidence": result_state["confidence"], "model_file": result_state["model"],
                            "note": "Mô hình thử nghiệm; số khung phát hiện cần kiểm tra thủ công, không phải số rệp chết.",
                            "created_at": datetime.now().isoformat(timespec="seconds"),
                        })
                        st.success("Đã lưu ảnh gốc, ảnh khoanh vùng và kết quả AI. Có thể xem lại trong mục Thư viện ảnh.")
                        st.rerun()
            else:
                with st.expander("Tạm thời lưu kết quả đếm thủ công (không phải AI)", expanded=True):
                    manual_count = st.number_input("Số rệp đếm bằng quan sát", min_value=0, max_value=100000, value=0, key="manual_aphid_count")
                    manual_note = st.text_input("Ghi chú kiểm tra", key="manual_aphid_note")
                    if st.button("Lưu số đếm thủ công", type="primary"):
                        photo_path = save_uploaded_file(upload, "aphid_manual")
                        add_photo_analysis({
                            "analysis_id": uuid.uuid4().hex, "plant": plant, "formula": formula,
                            "ratio": ratio, "group_type": group_type, "replicate": int(replicate),
                            "time_hours": int(time_hours), "image_stage": image_stage,
                            "analysis_type": "aphid_manual", "image_path": photo_path,
                            "annotated_image_path": None,
                            "detected_count": int(manual_count), "damage_pct": None,
                            "confidence": None, "model_file": None,
                            "note": "Đếm thủ công. " + manual_note,
                            "created_at": datetime.now().isoformat(timespec="seconds"),
                        })
                        st.success("Đã lưu số đếm thủ công, không ghi nhận là kết quả AI.")
                        st.rerun()
        except Exception as exc:
            st.error(f"Không đọc được ảnh: {exc}")
    else:
        st.info("Chọn hoặc chụp ảnh để bắt đầu thử nghiệm.")

# -----------------------------------------------------------------------------
# PAGE 3 – LEAF DAMAGE
# -----------------------------------------------------------------------------
elif page == "Phân tích tổn thương lá":
    st.subheader("Phân tích tổn thương lá")
    st.markdown('<p class="section-note">Mục tiêu là ước lượng diện tích vùng có dấu hiệu tổn thương so với diện tích lá.</p>', unsafe_allow_html=True)
    upload = st.file_uploader("Chọn ảnh lá", type=["jpg", "jpeg", "png", "webp"], key="leaf_upload")
    if upload is not None:
        try:
            image = Image.open(upload).convert("RGB")
            st.image(image, caption="Ảnh lá đầu vào", use_container_width=True)
            col1, col2, col3 = st.columns(3)
            with col1:
                plant = st.text_input("Mã cây/mẫu", "C01", key="leaf_plant")
                formula = st.text_input("Mã công thức", "CT-A", key="leaf_formula")
            with col2:
                ratio = st.text_input("Tỷ lệ phối trộn", "Tỷ lệ A", key="leaf_ratio")
                group_type = st.selectbox("Nhóm", ["Xử lý", "Đối chứng"], key="leaf_group")
            with col3:
                replicate = st.number_input("Lần lặp", 1, 999, 1, key="leaf_rep")
                time_hours = st.selectbox("Thời điểm", [0, 6, 12, 24, 48, 72], key="leaf_time")
            image_stage = st.selectbox("Ảnh thuộc giai đoạn", ["Trước xử lý", "Sau xử lý"], key="leaf_stage")
            conf = st.slider("Ngưỡng tin cậy phân vùng", 0.10, 0.90, 0.25, 0.05, key="leaf_conf")
            photo_hash = hashlib.sha256(upload.getvalue()).hexdigest()
            if LEAF_WEIGHTS.exists():
                if st.button("Chạy AI phân tích tổn thương lá", type="primary", use_container_width=True):
                    try:
                        with st.spinner("Mô hình segmentation đang phân tích..."):
                            damage_pct, annotated = run_leaf_segmentation(image, conf)
                        st.session_state["leaf_result"] = {"hash": photo_hash, "damage": damage_pct, "annotated": annotated}
                    except Exception as exc:
                        st.error(f"Không thể phân tích bằng mô hình: {exc}")
                leaf_state = st.session_state.get("leaf_result")
                if leaf_state and leaf_state.get("hash") == photo_hash:
                    a, b = st.columns(2)
                    with a:
                        st.image(leaf_state["annotated"], caption="Kết quả phân vùng của mô hình", use_container_width=True)
                    with b:
                        st.metric("Diện tích tổn thương ước lượng", f"{leaf_state['damage']:.2f}%")
                        st.caption("Chỉ có ý nghĩa khi mô hình có lớp leaf và damage được gán nhãn đúng, và đã kiểm chứng bằng phép đo thủ công.")
                        if st.button("Lưu kết quả phân tích lá", type="primary"):
                            photo_path = save_uploaded_file(upload, "leaf")
                            add_photo_analysis({
                                "analysis_id": uuid.uuid4().hex, "plant": plant, "formula": formula,
                                "ratio": ratio, "group_type": group_type, "replicate": int(replicate),
                                "time_hours": int(time_hours), "image_stage": image_stage,
                                "analysis_type": "leaf_yolo_seg", "image_path": photo_path,
                                "detected_count": None, "damage_pct": float(leaf_state["damage"]),
                                "confidence": None, "model_file": LEAF_WEIGHTS.name,
                                "note": "Tỷ lệ vùng damage nằm trong vùng leaf theo mặt nạ mô hình.",
                                "created_at": datetime.now().isoformat(timespec="seconds"),
                            })
                            st.success("Đã lưu kết quả phân tích lá.")
                            st.rerun()
            else:
                st.warning("Chưa có mô hình segmentation leaf_damage.pt. Chưa thể tự động đo diện tích tổn thương bằng AI.")
                with st.expander("Tạm thời nhập tỷ lệ tổn thương đã đo thủ công", expanded=True):
                    manual_pct = st.number_input("Diện tích tổn thương / diện tích lá (%)", min_value=0.0, max_value=100.0, value=0.0, step=0.1, key="manual_damage_pct")
                    manual_note = st.text_input("Ghi chú cách đo hoặc biểu hiện lá", key="manual_damage_note")
                    if st.button("Lưu kết quả đo thủ công", type="primary"):
                        photo_path = save_uploaded_file(upload, "leaf_manual")
                        add_photo_analysis({
                            "analysis_id": uuid.uuid4().hex, "plant": plant, "formula": formula,
                            "ratio": ratio, "group_type": group_type, "replicate": int(replicate),
                            "time_hours": int(time_hours), "image_stage": image_stage,
                            "analysis_type": "leaf_manual", "image_path": photo_path,
                            "detected_count": None, "damage_pct": float(manual_pct),
                            "confidence": None, "model_file": None,
                            "note": "Đo thủ công. " + manual_note,
                            "created_at": datetime.now().isoformat(timespec="seconds"),
                        })
                        st.success("Đã lưu kết quả đo thủ công, không ghi nhận là kết quả AI.")
                        st.rerun()
        except Exception as exc:
            st.error(f"Không đọc được ảnh: {exc}")
    else:
        st.info("Chưa có ảnh được chọn.")

# -----------------------------------------------------------------------------
# PAGE 4 – DATA ENTRY
# -----------------------------------------------------------------------------
elif page == "Nhập số liệu thí nghiệm":
    st.subheader("Nhập số liệu thí nghiệm")
    st.caption("Mỗi bản ghi là một mẫu/cây tại một thời điểm. Số rệp sống/chết phải được xác minh bằng quan sát thực tế.")
    with st.form("observation_form", clear_on_submit=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            plant = st.text_input("Mã cây/mẫu", value="C01")
            formula = st.text_input("Mã công thức", value="CT-A")
            ratio = st.text_input("Tỷ lệ phối trộn theo đề cương", value="Tỷ lệ A")
        with c2:
            group_type = st.selectbox("Nhóm thí nghiệm", ["Xử lý", "Đối chứng"])
            replicate = st.number_input("Lần lặp", min_value=1, max_value=999, value=1)
            time_hours = st.selectbox("Thời điểm", [0, 6, 12, 24, 48, 72], format_func=lambda x: "Trước xử lý / 0 giờ" if x == 0 else f"{x} giờ")
        with c3:
            aphids_alive = st.number_input("Số rệp sống đã xác minh", min_value=0, step=1, value=40)
            aphids_dead = st.number_input("Số rệp chết đã xác minh", min_value=0, step=1, value=10)
            note = st.text_input("Ghi chú", value="")

        st.markdown("**Tình trạng lá**")
        d1, d2 = st.columns(2)
        with d1:
            damage_before = st.number_input("Tổn thương trước xử lý (%)", min_value=0.0, max_value=100.0, value=1.0, step=0.1)
        with d2:
            damage_after = st.number_input("Tổn thương tại thời điểm này (%)", min_value=0.0, max_value=100.0, value=1.0, step=0.1)
        st.markdown("**Ảnh minh chứng**")
        p1, p2 = st.columns(2)
        with p1:
            pre_upload = st.file_uploader("Ảnh trước xử lý", type=["jpg", "jpeg", "png"], key="entry_pre")
        with p2:
            post_upload = st.file_uploader("Ảnh sau xử lý", type=["jpg", "jpeg", "png"], key="entry_post")
        submitted = st.form_submit_button("Lưu bản ghi", type="primary", use_container_width=True)

    if submitted:
        if not plant.strip() or not formula.strip() or not ratio.strip():
            st.error("Vui lòng nhập mã cây, mã công thức và tỷ lệ phối trộn.")
        elif aphids_alive + aphids_dead <= 0:
            st.error("Cần có ít nhất một cá thể rệp đã quan sát.")
        elif time_hours == 0 and aphids_dead > 0:
            st.warning("Ở mốc trước xử lý (0 giờ), hãy kiểm tra lại số rệp chết. Chỉ tiếp tục nếu đây là số liệu thực tế.")
        else:
            pre_path = save_uploaded_file(pre_upload, "pre")
            post_path = save_uploaded_file(post_upload, "post")
            add_observation({
                "record_id": uuid.uuid4().hex,
                "plant": plant.strip(), "formula": formula.strip(), "ratio": ratio.strip(),
                "group_type": group_type, "replicate": int(replicate), "time_hours": int(time_hours),
                "aphids_alive": int(aphids_alive), "aphids_dead": int(aphids_dead),
                "leaf_damage_before_pct": float(damage_before), "leaf_damage_after_pct": float(damage_after),
                "pre_image": pre_path, "post_image": post_path, "note": note, "source": "user",
            })
            st.success("Đã lưu bản ghi vào cơ sở dữ liệu trên máy này.")

# -----------------------------------------------------------------------------
# PAGE 5 – COMPARISON
# -----------------------------------------------------------------------------
elif page == "So sánh công thức":
    st.subheader("So sánh hiệu quả các công thức")
    if metrics.empty:
        st.info("Chưa có dữ liệu. Hãy nạp dữ liệu minh họa hoặc nhập các bản ghi thí nghiệm.")
    else:
        available_times = sorted(metrics["time_hours"].dropna().astype(int).unique().tolist())
        time_choice = st.select_slider(
            "Chọn mốc thời gian", options=available_times, value=available_times[-1],
            format_func=lambda x: "0 giờ (trước xử lý)" if x == 0 else f"{x} giờ sau xử lý",
        )
        view = metrics[metrics["time_hours"] == time_choice].copy()
        st.markdown(f"#### Kết quả tại {time_choice} giờ")
        show_cols = [
            "formula", "ratio", "n_replicates", "mortality_pct", "corrected_mortality_pct",
            "damage_change_pp", "corrected_damage_change_pp",
        ]
        st.dataframe(view[show_cols].round(2), use_container_width=True, hide_index=True)
        if view["corrected_mortality_pct"].isna().all():
            st.warning("Chưa có nhóm đối chứng phù hợp tại cùng thời điểm. Chưa thể tính tỷ lệ chết hiệu chỉnh Abbott.")
        st.caption("Tỷ lệ chết hiệu chỉnh chỉ có ý nghĩa khi trạng thái sống/chết được xác minh và có nhóm đối chứng phù hợp. Mức tăng tổn thương lá đã hiệu chỉnh được tính bằng thay đổi ở nhóm xử lý trừ thay đổi ở nhóm đối chứng.")

        left, right = st.columns(2)
        with left:
            st.markdown("**Tỷ lệ rệp chết hiệu chỉnh (%)**")
            chart = view.set_index("formula")[["corrected_mortality_pct"]].rename(columns={"corrected_mortality_pct": "Rệp chết hiệu chỉnh (%)"})
            st.bar_chart(chart)
        with right:
            st.markdown("**Mức tăng tổn thương lá đã hiệu chỉnh (điểm %)**")
            chart = view.set_index("formula")[["corrected_damage_change_pp"]].rename(columns={"corrected_damage_change_pp": "Tăng tổn thương lá (điểm %)"})
            st.bar_chart(chart)

        st.markdown("#### Diễn biến theo thời gian")
        metric_choice = st.radio("Chỉ số", ["Tỷ lệ chết hiệu chỉnh", "Mức tăng tổn thương lá đã hiệu chỉnh"], horizontal=True)
        metric_col = "corrected_mortality_pct" if metric_choice == "Tỷ lệ chết hiệu chỉnh" else "corrected_damage_change_pp"
        line_data = metrics.pivot_table(index="time_hours", columns="formula", values=metric_col, aggfunc="mean")
        st.line_chart(line_data)

        st.markdown("#### Lọc ứng viên theo tiêu chí nghiên cứu")
        max_damage = st.number_input(
            "Mức tăng tổn thương lá tối đa chấp nhận được (điểm %; do nhóm nghiên cứu xác định)",
            min_value=0.0, max_value=100.0, value=5.0, step=0.5,
        )
        candidates = view.dropna(subset=["corrected_mortality_pct"]).copy()
        candidates = candidates[candidates["corrected_damage_change_pp"] <= max_damage]
        if candidates.empty:
            st.info("Không có công thức nào thỏa ngưỡng tổn thương lá vừa nhập, hoặc dữ liệu đối chứng còn thiếu.")
        else:
            candidates = candidates.sort_values("corrected_mortality_pct", ascending=False)
            st.success("Các công thức thỏa tiêu chí đã nhập (xếp theo tỷ lệ chết hiệu chỉnh). Đây là danh sách ứng viên, không tự động thay thế kết luận thống kê.")
            st.dataframe(candidates[["formula", "ratio", "corrected_mortality_pct", "corrected_damage_change_pp", "n_replicates"]].round(2), use_container_width=True, hide_index=True)
        st.warning("Không chọn công thức chỉ dựa trên một mốc hoặc một lần lặp. Cần kiểm tra dữ liệu gốc, nhóm đối chứng, độ biến thiên và phân tích thống kê trước khi kết luận tỷ lệ tối ưu.")

    # Dữ liệu ảnh được lưu riêng để không nhầm số khung AI phát hiện với số rệp chết.
    if not photo_df.empty:
        aphid_photos = photo_df[photo_df["analysis_type"].isin(["aphid_yolo", "aphid_roboflow", "aphid_manual"])].copy()
        leaf_photos = photo_df[photo_df["analysis_type"].isin(["leaf_yolo_seg", "leaf_manual"])].copy()
        st.markdown("#### Đối chiếu kết quả phân tích trực tiếp từ ảnh")
        if not aphid_photos.empty:
            st.markdown("**Số đối tượng rệp nhìn thấy trên ảnh**")
            st.caption("Chỉ số này là số đối tượng AI/đếm thủ công phát hiện trên ảnh; không tự động được xem là số rệp chết hoặc tỷ lệ chết.")
            aphid_view = aphid_photos.groupby(["formula", "image_stage", "time_hours"], as_index=False).agg(
                mean_detected=("detected_count", "mean"), samples=("analysis_id", "count")
            )
            st.dataframe(aphid_view.round(2), use_container_width=True, hide_index=True)
            stage_values = sorted(aphid_view["image_stage"].dropna().unique().tolist())
            if stage_values:
                stage_choice = st.selectbox("Giai đoạn ảnh rệp cần xem", stage_values, key="aphid_chart_stage")
                aphid_chart = aphid_view[aphid_view["image_stage"] == stage_choice].pivot_table(
                    index="time_hours", columns="formula", values="mean_detected", aggfunc="mean"
                )
                if not aphid_chart.empty:
                    st.line_chart(aphid_chart)
        else:
            st.info("Chưa có kết quả phân tích ảnh rệp được lưu.")
        if not leaf_photos.empty:
            st.markdown("**Tỷ lệ diện tích lá tổn thương đo từ ảnh**")
            st.caption("Bao gồm kết quả segmentation khi có mô hình hoặc số liệu đo thủ công; xem cột analysis_type để phân biệt nguồn.")
            leaf_view = leaf_photos.groupby(["formula", "image_stage", "time_hours", "analysis_type"], as_index=False).agg(
                mean_damage_pct=("damage_pct", "mean"), samples=("analysis_id", "count")
            )
            st.dataframe(leaf_view.round(2), use_container_width=True, hide_index=True)
            leaf_stage_values = sorted(leaf_view["image_stage"].dropna().unique().tolist())
            if leaf_stage_values:
                leaf_stage_choice = st.selectbox("Giai đoạn ảnh lá cần xem", leaf_stage_values, key="leaf_chart_stage")
                leaf_chart = leaf_view[leaf_view["image_stage"] == leaf_stage_choice].pivot_table(
                    index="time_hours", columns="formula", values="mean_damage_pct", aggfunc="mean"
                )
                if not leaf_chart.empty:
                    st.line_chart(leaf_chart)

# -----------------------------------------------------------------------------
# PAGE 6 – DATA, EXPORT & BACKUP
# -----------------------------------------------------------------------------
elif page == "Dữ liệu & sao lưu":
    st.subheader("Dữ liệu, ảnh phân tích và sao lưu")
    tab1, tab2, tab3, tab4 = st.tabs(["Số liệu thí nghiệm cũ", "Ảnh theo nhóm & mốc", "Lịch sử phân tích ảnh", "Sao lưu / nhập dữ liệu"])
    with tab1:
        if df.empty:
            st.info("Chưa có bản ghi thí nghiệm.")
        else:
            st.dataframe(df.drop(columns=["record_id"]), use_container_width=True, hide_index=True)
            csv_bytes = df.drop(columns=["record_id"]).to_csv(index=False).encode("utf-8-sig")
            st.download_button("Tải bản ghi thí nghiệm CSV", csv_bytes, "agriai_observations.csv", "text/csv")
            if not metrics.empty:
                metric_bytes = metrics.to_csv(index=False).encode("utf-8-sig")
                st.download_button("Tải bảng chỉ số phân tích CSV", metric_bytes, "agriai_metrics.csv", "text/csv")
    with tab2:
        new_photos = read_experiment_photos()
        if new_photos.empty:
            st.info("Chưa có ảnh được lưu theo thí nghiệm / nhóm / mốc.")
        else:
            st.dataframe(
                new_photos[["experiment_code", "group_code", "group_type", "timepoint_code", "timepoint_label", "replicate_no", "plant_code", "leaf_code", "capture_date", "image_purpose", "camera_view", "original_filename", "analysis_status", "ai_aphid_count", "manual_aphid_count", "leaf_damage_pct"]],
                use_container_width=True, hide_index=True,
            )
            photo_export_cols = [c for c in new_photos.columns if c not in {"image_path"}]
            st.download_button(
                "Tải danh mục ảnh thí nghiệm CSV",
                new_photos[photo_export_cols].to_csv(index=False).encode("utf-8-sig"),
                "agriai_experiment_photos.csv", "text/csv",
            )
            for _, photo_row in new_photos.head(8).iterrows():
                local_path = photo_path_exists(photo_row.get("image_path"))
                if local_path:
                    title = f"{photo_row['experiment_code']} · {photo_row['group_code']} · {photo_row['timepoint_code']} · {photo_row['plant_code']}/{photo_row['leaf_code']}"
                    with st.expander(title):
                        st.image(str(local_path), caption=photo_row["original_filename"], use_container_width=True)
                        st.caption(f"Mục đích: {photo_row['image_purpose']} · Góc chụp: {photo_row['camera_view']} · Trạng thái: {photo_row['analysis_status']}")
    with tab3:
        if photo_df.empty:
            st.info("Chưa có kết quả phân tích ảnh.")
        else:
            cols = ["plant", "formula", "group_type", "replicate", "time_hours", "image_stage", "analysis_type", "detected_count", "damage_pct", "confidence", "model_file", "note", "created_at"]
            st.dataframe(photo_df[cols], use_container_width=True, hide_index=True)
            for _, row in photo_df.head(10).iterrows():
                path = resolve_saved_path(row.get("image_path"))
                marked_path = resolve_saved_path(row.get("annotated_image_path"))
                with st.expander(f"{row['plant']} · {row['formula']} · {row['image_stage']} · {row['analysis_type']}"):
                    image_cols = st.columns(2)
                    with image_cols[0]:
                        if path:
                            st.image(str(path), caption="Ảnh gốc", use_container_width=True)
                        else:
                            st.warning("Không tìm thấy ảnh gốc trên máy chủ.")
                    with image_cols[1]:
                        if marked_path:
                            st.image(str(marked_path), caption="Ảnh AI đã khoanh vùng", use_container_width=True)
            photo_csv = photo_df.drop(columns=["analysis_id"]).to_csv(index=False).encode("utf-8-sig")
            st.download_button("Tải lịch sử phân tích ảnh CSV", photo_csv, "agriai_photo_analyses.csv", "text/csv")
    with tab4:
        st.markdown("**Tạo bản sao lưu**")
        st.caption("Bản sao lưu gồm cơ sở dữ liệu, ảnh trong uploads và mô hình trong weights. Nên tải ZIP về máy sau mỗi buổi thử nghiệm.")
        st.warning("Lưu ý Streamlit Community Cloud: tệp tạo trong lúc ứng dụng chạy không được đảm bảo tồn tại sau khi máy chủ khởi động lại hoặc triển khai lại. ZIP giúp khôi phục thủ công; để lưu bền vững tự động cần chuyển cơ sở dữ liệu và ảnh sang dịch vụ lưu trữ bên ngoài.")
        if st.button("Tạo gói sao lưu ZIP", type="primary"):
            st.session_state["backup_bytes"] = backup_zip_bytes()
        if "backup_bytes" in st.session_state:
            st.download_button(
                "Tải bản sao lưu AgriAI",
                st.session_state["backup_bytes"],
                f"AgriAI_backup_{datetime.now().strftime('%Y%m%d_%H%M')}.zip",
                "application/zip",
            )
        st.divider()
        st.markdown("**Khôi phục từ gói sao lưu ZIP**")
        st.warning("Khôi phục ZIP sẽ thay thế cơ sở dữ liệu, ảnh và thư mục weights hiện tại bằng bản trong ZIP. Hãy tạo và tải một bản sao lưu mới trước khi khôi phục.")
        restore_upload = st.file_uploader("Chọn file AgriAI_backup.zip đã tải trước đó", type=["zip"], key="restore_zip_upload")
        restore_confirm = st.checkbox("Tôi xác nhận muốn thay dữ liệu hiện tại bằng bản sao lưu đã chọn.", key="restore_confirm")
        if restore_upload is not None:
            st.caption(f"Tệp đã chọn: {restore_upload.name} · {restore_upload.size / (1024 * 1024):.2f} MB")
        if st.button("Khôi phục dữ liệu từ ZIP", type="primary", disabled=(restore_upload is None or not restore_confirm)):
            try:
                result = restore_backup_zip(restore_upload.getvalue())
                init_db()
                st.cache_resource.clear()
                st.session_state.pop("backup_bytes", None)
                st.success(f"Đã khôi phục thành công. Kiểm tra được {result['database_tables']} bảng dữ liệu và {result['restored_files']} tệp trong gói.")
                st.rerun()
            except Exception as exc:
                st.error(f"Không thể khôi phục gói sao lưu: {exc}")
        st.divider()
        st.markdown("**Nhập dữ liệu từ CSV**")
        st.caption("Cần các cột: plant, formula, ratio, group_type, replicate, time_hours, aphids_alive, aphids_dead, leaf_damage_before_pct, leaf_damage_after_pct.")
        csv_upload = st.file_uploader("Chọn file CSV", type=["csv"], key="import_csv")
        if csv_upload is not None and st.button("Nhập CSV vào cơ sở dữ liệu"):
            try:
                incoming = pd.read_csv(csv_upload)
                required = ["plant", "formula", "ratio", "group_type", "replicate", "time_hours", "aphids_alive", "aphids_dead", "leaf_damage_before_pct", "leaf_damage_after_pct"]
                missing = [col for col in required if col not in incoming.columns]
                if missing:
                    st.error("Thiếu cột: " + ", ".join(missing))
                else:
                    inserted = 0
                    for _, row in incoming.iterrows():
                        alive, dead = int(row["aphids_alive"]), int(row["aphids_dead"])
                        before, after = float(row["leaf_damage_before_pct"]), float(row["leaf_damage_after_pct"])
                        if alive < 0 or dead < 0 or not (0 <= before <= 100 and 0 <= after <= 100):
                            raise ValueError("Số lượng rệp hoặc tỷ lệ tổn thương nằm ngoài khoảng hợp lệ.")
                        add_observation({
                            "record_id": uuid.uuid4().hex, "plant": str(row["plant"]),
                            "formula": str(row["formula"]), "ratio": str(row["ratio"]),
                            "group_type": normalize_group_type(row["group_type"]), "replicate": int(row["replicate"]),
                            "time_hours": int(row["time_hours"]), "aphids_alive": alive,
                            "aphids_dead": dead, "leaf_damage_before_pct": before,
                            "leaf_damage_after_pct": after, "pre_image": None, "post_image": None,
                            "note": str(row.get("note", "Nhập từ CSV")), "source": "user",
                        })
                        inserted += 1
                    st.success(f"Đã nhập {inserted} dòng dữ liệu.")
                    st.rerun()
            except Exception as exc:
                st.error(f"Không thể nhập CSV: {exc}")

st.divider()
st.caption("AgriAI là công cụ hỗ trợ nghiên cứu. Ảnh mới được lưu theo mã thí nghiệm, nhóm, thời điểm, lần lặp, cây và lá. Số khung AI phát hiện không tự động đồng nghĩa với số rệp chết; cần đối chiếu với quan sát thực tế. Dữ liệu minh họa không phải kết quả thí nghiệm.")
