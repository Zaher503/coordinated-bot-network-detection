"""
data_loader.py
==============
Loads and normalises all five bot-detection datasets into a
consistent DataFrame format. Supports both zipped and unzipped structures.
"""

from __future__ import annotations
import gzip, os, zipfile, io, logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe_int(val, default: int = 0) -> int:
    try: return int(val)
    except (ValueError, TypeError): return default

def _account_age_days(created_at: str) -> float:
    from datetime import datetime
    try:
        dt = datetime.strptime(str(created_at).strip(), "%a %b %d %H:%M:%S +0000 %Y")
        ref = datetime(2020, 1, 1)
        return max((ref - dt).days, 0)
    except Exception: return np.nan

# ─────────────────────────────────────────────────────────────────────────────
#  cresci-2017
# ─────────────────────────────────────────────────────────────────────────────

_CRESCI_LABEL_MAP: Dict[str, int] = {
    "genuine_accounts": 0, "social_spambots_1": 1, "social_spambots_2": 1,
    "social_spambots_3": 1, "traditional_spambots_1": 1, "traditional_spambots_2": 1,
    "traditional_spambots_3": 1, "traditional_spambots_4": 1, "fake_followers": 1,
}

def _parse_cresci_accounts_csv(fileobj, label: int, dataset_name: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(fileobj, encoding="utf-8", low_memory=False, dtype=str)
    except Exception:
        try:
            fileobj.seek(0)
            df = pd.read_csv(fileobj, encoding="latin-1", low_memory=False, dtype=str)
        except Exception: return pd.DataFrame()
    id_col = next((c for c in df.columns if c.lower() in ("id", "user_id")), None)
    if id_col is None: return pd.DataFrame()

    if id_col.lower() != "user_id":
        if "user_id" in df.columns:
            df = df.drop(columns=["user_id"])
        df = df.rename(columns={id_col: "user_id"})
    
    # Ensure user_id is a Series even if duplicate columns remain
    uid_series = df["user_id"]
    if isinstance(uid_series, pd.DataFrame):
        uid_series = uid_series.iloc[:, 0]
    
    df["user_id"] = uid_series.astype(str).str.strip()
    df["label"] = label
    df["dataset"] = dataset_name
    logger.info(f"    - Found {len(df)} IDs in {dataset_name}")
    for col in ("statuses_count", "followers_count", "friends_count", "favourites_count", "listed_count"):
        if col in df.columns: df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        else: df[col] = 0
    df["account_age_days"] = df["created_at"].apply(_account_age_days) if "created_at" in df.columns else np.nan
    for col in ("default_profile", "default_profile_image", "geo_enabled", "verified", "protected"):
        if col in df.columns: df[col] = (df[col].astype(str).str.lower() == "true").astype(int)
        else: df[col] = 0
    keep = ["user_id", "label", "dataset", "statuses_count", "followers_count", "friends_count",
            "favourites_count", "listed_count", "account_age_days", "default_profile",
            "default_profile_image", "geo_enabled", "verified", "protected"]
    return df[keep].drop_duplicates("user_id")

def _load_cresci_sub(path: Path, label: int, dname: str) -> pd.DataFrame:
    if not path.exists(): return pd.DataFrame()
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            targets = [n for n in zf.namelist() if n.endswith("users.csv") or (dname in n and n.endswith(".csv"))]
            if not targets: return pd.DataFrame()
            with zf.open(targets[0]) as f:
                return _parse_cresci_accounts_csv(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), label, dname)
    elif path.suffix == ".csv":
        with open(path, "rb") as f:
            return _parse_cresci_accounts_csv(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), label, dname)
    return pd.DataFrame()

def load_cresci2017(base_path: Optional[Path] = None) -> pd.DataFrame:
    frames = []
    # Primary zip
    main_zip = RAW_DIR / "cresci-2017.csv.zip"
    if main_zip.exists():
        with zipfile.ZipFile(main_zip) as zf:
            for dn, lb in _CRESCI_LABEL_MAP.items():
                m = [n for n in zf.namelist() if dn in n and n.endswith(".csv")]
                for x in m:
                    with zf.open(x) as f:
                        df = _parse_cresci_accounts_csv(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), lb, dn)
                        if not df.empty: frames.append(df)
    # Directory or nested zips
    cresci_dir = RAW_DIR / "cresci-2017.csv"
    if cresci_dir.exists():
        for dn, lb in _CRESCI_LABEL_MAP.items():
            # Check for direct csv, zip, or nested
            for p in cresci_dir.glob(f"**/{dn}*"):
                if p.is_file() and p.suffix in (".csv", ".zip"):
                    df = _load_cresci_sub(p, lb, dn)
                    if not df.empty:
                        logger.info(f"  Loaded {dn}: {len(df)} users")
                        frames.append(df)
    
    if not frames: return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates("user_id")

# ─────────────────────────────────────────────────────────────────────────────
#  caverlee-2011
# ─────────────────────────────────────────────────────────────────────────────

def _parse_caverlee_user_file(fileobj, label: int) -> pd.DataFrame:
    try:
        df = pd.read_csv(fileobj, sep="\t", header=None, dtype=str,
                         names=["user_id", "created_at", "collected_at", "friends_count", "followers_count", "statuses_count", "len_username"],
                         on_bad_lines="skip")
    except Exception: return pd.DataFrame()
    df["user_id"] = df["user_id"].astype(str).str.strip()
    df["label"] = label
    df["dataset"] = "caverlee-2011"
    for col in ("friends_count", "followers_count", "statuses_count"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df["account_age_days"] = df["created_at"].apply(_account_age_days)
    for col in ("favourites_count", "listed_count", "default_profile", "default_profile_image", "geo_enabled", "verified", "protected"): df[col] = 0
    keep = ["user_id", "label", "dataset", "statuses_count", "followers_count", "friends_count",
            "favourites_count", "listed_count", "account_age_days", "default_profile",
            "default_profile_image", "geo_enabled", "verified", "protected"]
    return df[keep].drop_duplicates("user_id")

def load_caverlee2011(base_path: Optional[Path] = None) -> pd.DataFrame:
    zip_p, dir_p = RAW_DIR / "caverlee-2011.zip", RAW_DIR / "caverlee-2011"
    frames = []
    if zip_p.exists():
        with zipfile.ZipFile(zip_p) as zf:
            for m in zf.namelist():
                if not m.endswith(".txt"): continue
                lb = 1 if "content_polluter" in m.lower() else (0 if "legitimate" in m.lower() else None)
                if lb is not None:
                    with zf.open(m) as f:
                        df = _parse_caverlee_user_file(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), lb)
                        if not df.empty: frames.append(df)
    if dir_p.exists():
        for txt in dir_p.glob("**/*.txt"):
            lb = 1 if "content_polluter" in txt.name.lower() else (0 if "legitimate" in txt.name.lower() else None)
            if lb is not None:
                with open(txt, "rb") as f:
                    df = _parse_caverlee_user_file(io.TextIOWrapper(f, encoding="utf-8", errors="replace"), lb)
                    if not df.empty: frames.append(df)
    if not frames: return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates("user_id")

# ─────────────────────────────────────────────────────────────────────────────
#  varol-2017
# ─────────────────────────────────────────────────────────────────────────────

def load_varol2017(base_path: Optional[Path] = None) -> pd.DataFrame:
    gz_p = RAW_DIR / "varol-2017.dat.gz"
    dat_p = [p for p in RAW_DIR.glob("**/varol-2017.dat") if p.is_file()]
    df = pd.DataFrame()
    if gz_p.exists():
        with gzip.open(gz_p, "rt", encoding="utf-8") as f:
            df = pd.read_csv(f, sep="\t", header=None, names=["user_id", "label"], dtype=str)
    elif dat_p:
        df = pd.read_csv(dat_p[0], sep="\t", header=None, names=["user_id", "label"], dtype=str)
    if df.empty: return df
    df["user_id"] = df["user_id"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    df["dataset"] = "varol-2017"
    for col in ("statuses_count", "followers_count", "friends_count", "favourites_count", "listed_count"): df[col] = np.nan
    df["account_age_days"] = np.nan
    for col in ("default_profile", "default_profile_image", "geo_enabled", "verified", "protected"): df[col] = np.nan
    return df.drop_duplicates("user_id")

# ─────────────────────────────────────────────────────────────────────────────
#  TwiBot-20
# ─────────────────────────────────────────────────────────────────────────────

def _parse_twibot20_file(path: Path, label_required: bool = True) -> pd.DataFrame:
    import json
    try:
        with open(path, "r", encoding="utf-8") as f: data = json.load(f)
    except Exception: return pd.DataFrame()
    rows = []
    for u in data:
        uid = str(u.get("ID", "")).strip()
        if not uid: continue
        lb = u.get("label", None)
        if lb is None:
            if label_required: continue
            lb = -1
        else: lb = 1 if str(lb) == "1" else 0
        prof = u.get("profile") or {}
        if isinstance(prof, str):
            try: prof = json.loads(prof)
            except Exception: prof = {}
        rows.append({
            "user_id": uid, "label": lb, "dataset": "twibot-20",
            "statuses_count": _safe_int(prof.get("statuses_count", 0)),
            "followers_count": _safe_int(prof.get("followers_count", 0)),
            "friends_count": _safe_int(prof.get("friends_count", 0)),
            "account_age_days": _account_age_days(prof.get("created_at", "")),
        })
    return pd.DataFrame(rows)

def load_twibot20(data_dir: Optional[Path] = None) -> pd.DataFrame:
    d_dir = data_dir or (RAW_DIR / "twibot-20")
    if not d_dir.exists(): return pd.DataFrame()
    frames = []
    for t in ["train.json", "dev.json", "test.json", "TwiBot-20_sample.json"]:
        p = d_dir / t
        if p.exists():
            df = _parse_twibot20_file(p, label_required=(t != "support.json"))
            if not df.empty: frames.append(df)
    if not frames: return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates("user_id")

def load_twibot20_edges(data_dir: Optional[Path] = None) -> pd.DataFrame:
    import json
    d_dir = data_dir or (RAW_DIR / "twibot-20")
    if not d_dir.exists(): return pd.DataFrame(columns=["source", "target", "edge_type"])
    edges = []
    for s in ("train.json", "dev.json", "test.json", "support.json", "TwiBot-20_sample.json"):
        p = d_dir / s
        if not p.exists(): continue
        try:
            with open(p, "r", encoding="utf-8") as f: data = json.load(f)
            for u in data:
                uid = str(u.get("ID", "")).strip()
                n = u.get("neighbor") or {}
                if isinstance(n, dict):
                    for nid in n.get("following", []) or []: edges.append((uid, str(nid), "follows"))
                    for nid in n.get("follower", []) or []: edges.append((str(nid), uid, "follows"))
        except Exception: pass
    return pd.DataFrame(edges, columns=["source", "target", "edge_type"]).drop_duplicates()

# ─────────────────────────────────────────────────────────────────────────────
#  TwiBot-22
# ─────────────────────────────────────────────────────────────────────────────

def load_twibot22(data_dir: Optional[Path] = None) -> pd.DataFrame:
    import json
    d_dir = data_dir or (RAW_DIR / "twibot-22")
    u_p, l_p = d_dir / "user.json", d_dir / "label.csv"
    if not u_p.exists() or not l_p.exists(): return pd.DataFrame()
    l_df = pd.read_csv(l_p, dtype=str)
    l_df.columns = [c.strip().lower() for c in l_df.columns]
    l_map = dict(zip(l_df["id"].astype(str), l_df["label"].map(lambda x: 1 if str(x).lower() in ("1", "bot") else 0)))
    with open(u_p, "r", encoding="utf-8") as f: users = json.load(f)
    rows = []
    for u in users:
        uid = str(u.get("id", u.get("ID", ""))).strip()
        if not uid or uid not in l_map: continue
        rows.append({
            "user_id": uid, "label": l_map[uid], "dataset": "twibot-22",
            "statuses_count": _safe_int(u.get("public_metrics", {}).get("tweet_count", u.get("statuses_count", 0))),
            "followers_count": _safe_int(u.get("public_metrics", {}).get("followers_count", u.get("followers_count", 0))),
            "friends_count": _safe_int(u.get("public_metrics", {}).get("following_count", u.get("friends_count", 0))),
            "account_age_days": _account_age_days(u.get("created_at", "")),
        })
    return pd.DataFrame(rows).drop_duplicates("user_id")

def load_twibot22_edges(data_dir: Optional[Path] = None) -> pd.DataFrame:
    d_dir = data_dir or (RAW_DIR / "twibot-22")
    e_p = d_dir / "edge.csv"
    if not e_p.exists(): return pd.DataFrame(columns=["source", "target", "edge_type"])
    df = pd.read_csv(e_p, dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]
    src = next((c for c in df.columns if "source" in c or c == "src"), "source_id")
    tgt = next((c for c in df.columns if "target" in c or c == "dst"), "target_id")
    df = df.rename(columns={src: "source", tgt: "target"})
    df["edge_type"] = "follows"
    return df[["source", "target", "edge_type"]].drop_duplicates()

# ─────────────────────────────────────────────────────────────────────────────
#  Kaggle
# ─────────────────────────────────────────────────────────────────────────────

def load_kaggle_twitter_bot(csv_path: Optional[Path] = None) -> pd.DataFrame:
    cands = [RAW_DIR / "kaggle-twitter-bot" / "twitter_human_bots_dataset.csv", RAW_DIR / "archive" / "twitter_human_bots_dataset.csv"]
    for c in cands:
        if c.exists(): csv_path = c; break
    if csv_path is None or not csv_path.exists(): return pd.DataFrame()
    df = pd.read_csv(csv_path, dtype=str)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    id_col = next((c for c in df.columns if c in ("id", "user_id")), "user_id")
    df = df.rename(columns={id_col: "user_id"})
    label_col = next((c for c in df.columns if c in ("account_type", "label", "bot")), "label")
    df["label"] = df[label_col].apply(lambda x: 1 if str(x).lower() in ("bot", "1", "true") else 0)
    df["dataset"] = "kaggle-twitter-bot"
    return df.drop_duplicates("user_id")

# ─────────────────────────────────────────────────────────────────────────────
#  Unified loader
# ─────────────────────────────────────────────────────────────────────────────

def load_all() -> pd.DataFrame:
    loaders = [load_cresci2017, load_caverlee2011, load_varol2017, load_twibot20, load_twibot22, load_kaggle_twitter_bot]
    fs = [fn() for fn in loaders]
    vs = [f for f in fs if not f.empty]
    if not vs: return pd.DataFrame()
    return pd.concat(vs, ignore_index=True).drop_duplicates("user_id")

def load_cresci_follow_edges() -> pd.DataFrame:
    zip_p, dir_p = RAW_DIR / "cresci-2017.csv.zip", RAW_DIR / "cresci-2017.csv"
    es = []
    def _read_f(f):
        for line in f:
            p = line.strip().split()
            if len(p) >= 2: es.append((p[0], p[1]))
    if zip_p.exists():
        with zipfile.ZipFile(zip_p) as zf:
            for m in zf.namelist():
                if any(kw in m.lower() for kw in ("follower", "friend", "edge")):
                    with zf.open(m) as f: _read_f(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
    if dir_p.exists():
        for p in dir_p.glob("**/*"):
            if p.is_file() and any(kw in p.name.lower() for kw in ("follower", "friend", "edge")):
                if p.suffix == ".zip":
                    with zipfile.ZipFile(p) as zf:
                        for m in zf.namelist():
                            with zf.open(m) as f: _read_f(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
                else:
                    with open(p, "r", encoding="utf-8", errors="replace") as f: _read_f(f)
    return pd.DataFrame(es, columns=["source", "target"]).assign(edge_type="follows").drop_duplicates()

def load_caverlee_follow_edges() -> pd.DataFrame:
    zip_p, dir_p = RAW_DIR / "caverlee-2011.zip", RAW_DIR / "caverlee-2011"
    es = []
    def _read_f(f):
        for line in f:
            p = line.strip().split()
            if len(p) >= 2: es.append((p[0], p[1]))
    if zip_p.exists():
        with zipfile.ZipFile(zip_p) as zf:
            for m in zf.namelist():
                if any(kw in m.lower() for kw in ("follower", "friend", "edge", "network")):
                    with zf.open(m) as f: _read_f(io.TextIOWrapper(f, encoding="utf-8", errors="replace"))
    if dir_p.exists():
        for p in dir_p.glob("**/*"):
            if p.is_file() and any(kw in p.name.lower() for kw in ("follower", "friend", "edge", "network")):
                with open(p, "r", encoding="utf-8", errors="replace") as f: _read_f(f)
    return pd.DataFrame(es, columns=["source", "target"]).assign(edge_type="follows").drop_duplicates()
