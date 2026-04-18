"""
data_loader.py
==============
Loads, unzips, and normalises all five bot-detection datasets into a
consistent DataFrame format:

    user_id (str) | label (int: 1=bot, 0=human) | <feature columns>

Datasets handled
----------------
IU Bot Repository (public direct download):
  * cresci-2017   – multiple sub-folders, each a CSV of accounts + tweets
  * caverlee-2011 – content_polluters/ and legitimate_users/ text files
  * varol-2017    – simple .dat.gz of user_id TAB label (0/1)

Request-access datasets (must be downloaded manually):
  * twibot-20     – train.json / dev.json / test.json, each user has
                    'ID', 'profile', 'tweet', 'neighbor', 'label' fields
  * twibot-22     – user.json + label.csv + edge.csv (+ optional split.csv)

Kaggle (requires Kaggle API token):
  * kaggle-twitter-bot – CSV with account metadata + 'account_type' label
"""

from __future__ import annotations

import gzip
import os
import zipfile
import io
import logging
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
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


def _account_age_days(created_at: str) -> float:
    """Parse Twitter created_at string → days since epoch (rough)."""
    import re
    from datetime import datetime
    # Twitter format: "Fri Jan 01 00:00:00 +0000 2010"
    try:
        dt = datetime.strptime(created_at.strip(), "%a %b %d %H:%M:%S +0000 %Y")
        ref = datetime(2020, 1, 1)
        return max((ref - dt).days, 0)
    except Exception:
        return np.nan


# ─────────────────────────────────────────────────────────────────────────────
#  cresci-2017
# ─────────────────────────────────────────────────────────────────────────────

# Sub-dataset names inside cresci-2017.csv.zip and their bot labels
_CRESCI_LABEL_MAP: Dict[str, int] = {
    "genuine_accounts": 0,
    "social_spambots_1": 1,
    "social_spambots_2": 1,
    "social_spambots_3": 1,
    "traditional_spambots_1": 1,
    "traditional_spambots_2": 1,
    "traditional_spambots_3": 1,
    "traditional_spambots_4": 1,
    "fake_followers": 1,
}

_CRESCI_ACCOUNT_COLS = [
    "id", "name", "screen_name", "statuses_count", "followers_count",
    "friends_count", "favourites_count", "listed_count", "created_at",
    "default_profile", "default_profile_image", "geo_enabled",
    "lang", "location", "profile_use_background_image",
    "profile_image_url", "protected", "verified",
    "average_tweets_per_day", "account_age_days", "account_type",
]


def _parse_cresci_accounts_csv(fileobj, label: int, dataset_name: str) -> pd.DataFrame:
    """Parse a single cresci-2017 users.csv / tweets.csv file."""
    try:
        df = pd.read_csv(fileobj, encoding="utf-8", low_memory=False, dtype=str)
    except Exception:
        try:
            fileobj.seek(0)
            df = pd.read_csv(fileobj, encoding="latin-1", low_memory=False, dtype=str)
        except Exception as e:
            logger.warning(f"  Could not parse {dataset_name}: {e}")
            return pd.DataFrame()

    # Normalise id column
    id_col = next((c for c in df.columns if c.lower() in ("id", "user_id")), None)
    if id_col is None:
        logger.warning(f"  No id column found in {dataset_name}")
        return pd.DataFrame()

    df = df.rename(columns={id_col: "user_id"})
    df["user_id"] = df["user_id"].astype(str).str.strip()
    df["label"] = label
    df["dataset"] = dataset_name

    # Common numeric features
    for col in ("statuses_count", "followers_count", "friends_count",
                "favourites_count", "listed_count"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        else:
            df[col] = 0

    # Account age
    if "created_at" in df.columns:
        df["account_age_days"] = df["created_at"].apply(_account_age_days)
    else:
        df["account_age_days"] = np.nan

    # Binary flags
    for col in ("default_profile", "default_profile_image", "geo_enabled",
                "verified", "protected"):
        if col in df.columns:
            df[col] = (df[col].str.lower() == "true").astype(int)
        else:
            df[col] = 0

    keep = ["user_id", "label", "dataset",
            "statuses_count", "followers_count", "friends_count",
            "favourites_count", "listed_count", "account_age_days",
            "default_profile", "default_profile_image", "geo_enabled",
            "verified", "protected"]
    keep = [c for c in keep if c in df.columns]
    return df[keep].drop_duplicates("user_id")


def load_cresci2017(zip_path: Optional[Path] = None) -> pd.DataFrame:
    """Return normalised DataFrame from cresci-2017.csv.zip."""
    zip_path = zip_path or (RAW_DIR / "cresci-2017.csv.zip")
    if not zip_path.exists():
        logger.warning(f"cresci-2017 not found at {zip_path}")
        return pd.DataFrame()

    logger.info(f"Loading cresci-2017 from {zip_path} …")
    frames: List[pd.DataFrame] = []

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        for dataset_name, label in _CRESCI_LABEL_MAP.items():
            # Look for users.csv inside each sub-folder
            matches = [n for n in names
                       if dataset_name in n and n.endswith("users.csv")]
            if not matches:
                # fall back: any csv with this dataset name
                matches = [n for n in names
                           if dataset_name in n and n.endswith(".csv")]
            if not matches:
                logger.debug(f"  No file found for {dataset_name}")
                continue

            for member in matches:
                logger.info(f"  Parsing {member} (label={label})")
                with zf.open(member) as f:
                    frame = _parse_cresci_accounts_csv(
                        io.TextIOWrapper(f, encoding="utf-8", errors="replace"),
                        label, dataset_name
                    )
                    if not frame.empty:
                        frames.append(frame)

    if not frames:
        logger.warning("cresci-2017: no data parsed.")
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True).drop_duplicates("user_id")
    logger.info(f"cresci-2017 loaded: {len(df)} users "
                f"({df['label'].sum()} bots / {(df['label']==0).sum()} humans)")
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  caverlee-2011
# ─────────────────────────────────────────────────────────────────────────────

def _parse_caverlee_user_file(fileobj, label: int) -> pd.DataFrame:
    """
    caverlee content_polluters/legitimate_users files have no header.

    social_honeypot_dataset file formats (tab-separated):
      content_polluters.txt  : user_id  created_at  collected_at  num_followings  num_followers  num_tweets  len_username
      legitimate_users.txt   : same columns
    """
    try:
        df = pd.read_csv(
            fileobj, sep="\t", header=None, dtype=str,
            names=["user_id", "created_at", "collected_at",
                   "friends_count", "followers_count", "statuses_count",
                   "len_username"],
            on_bad_lines="skip",
        )
    except Exception as e:
        logger.warning(f"  caverlee parse error: {e}")
        return pd.DataFrame()

    df["user_id"] = df["user_id"].astype(str).str.strip()
    df["label"] = label
    df["dataset"] = "caverlee-2011"

    for col in ("friends_count", "followers_count", "statuses_count"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    df["account_age_days"] = df["created_at"].apply(_account_age_days)
    df["favourites_count"] = 0
    df["listed_count"] = 0
    df["default_profile"] = 0
    df["default_profile_image"] = 0
    df["geo_enabled"] = 0
    df["verified"] = 0
    df["protected"] = 0

    keep = ["user_id", "label", "dataset",
            "statuses_count", "followers_count", "friends_count",
            "favourites_count", "listed_count", "account_age_days",
            "default_profile", "default_profile_image", "geo_enabled",
            "verified", "protected"]
    return df[keep].drop_duplicates("user_id")


def load_caverlee2011(zip_path: Optional[Path] = None) -> pd.DataFrame:
    """Return normalised DataFrame from caverlee-2011.zip."""
    zip_path = zip_path or (RAW_DIR / "caverlee-2011.zip")
    if not zip_path.exists():
        logger.warning(f"caverlee-2011 not found at {zip_path}")
        return pd.DataFrame()

    logger.info(f"Loading caverlee-2011 from {zip_path} …")
    frames: List[pd.DataFrame] = []

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        for member in names:
            lower = member.lower()
            if "content_polluter" in lower and lower.endswith(".txt"):
                label = 1
            elif "legitimate" in lower and lower.endswith(".txt"):
                label = 0
            else:
                continue
            logger.info(f"  Parsing {member} (label={label})")
            with zf.open(member) as f:
                frame = _parse_caverlee_user_file(
                    io.TextIOWrapper(f, encoding="utf-8", errors="replace"), label
                )
                if not frame.empty:
                    frames.append(frame)

    if not frames:
        logger.warning("caverlee-2011: no data parsed.")
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True).drop_duplicates("user_id")
    logger.info(f"caverlee-2011 loaded: {len(df)} users "
                f"({df['label'].sum()} bots / {(df['label']==0).sum()} humans)")
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  varol-2017
# ─────────────────────────────────────────────────────────────────────────────

def load_varol2017(gz_path: Optional[Path] = None) -> pd.DataFrame:
    """Return normalised DataFrame from varol-2017.dat.gz.

    File format (tab-separated, no header):
        user_id  label   (label: 1=bot, 0=human)
    """
    gz_path = gz_path or (RAW_DIR / "varol-2017.dat.gz")
    if not gz_path.exists():
        logger.warning(f"varol-2017 not found at {gz_path}")
        return pd.DataFrame()

    logger.info(f"Loading varol-2017 from {gz_path} …")
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        df = pd.read_csv(f, sep="\t", header=None,
                         names=["user_id", "label"],
                         dtype=str, on_bad_lines="skip")

    df["user_id"] = df["user_id"].astype(str).str.strip()
    df["label"] = pd.to_numeric(df["label"], errors="coerce").fillna(0).astype(int)
    df["dataset"] = "varol-2017"

    # Metadata not available — fill with NaN
    for col in ("statuses_count", "followers_count", "friends_count",
                "favourites_count", "listed_count"):
        df[col] = np.nan
    df["account_age_days"] = np.nan
    df["default_profile"] = np.nan
    df["default_profile_image"] = np.nan
    df["geo_enabled"] = np.nan
    df["verified"] = np.nan
    df["protected"] = np.nan

    df = df.drop_duplicates("user_id")
    logger.info(f"varol-2017 loaded: {len(df)} users "
                f"({df['label'].sum()} bots / {(df['label']==0).sum()} humans)")
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  Unified loader
# ─────────────────────────────────────────────────────────────────────────────

# ─────────────────────────────────────────────────────────────────────────────
#  TwiBot-20
# ─────────────────────────────────────────────────────────────────────────────

def _parse_twibot20_file(path: Path, label_required: bool = True) -> pd.DataFrame:
    """Parse one TwiBot-20 JSON split file (train/dev/test/support)."""
    import json
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        logger.warning(f"  Could not read {path}: {e}")
        return pd.DataFrame()

    rows = []
    for user in data:
        uid = str(user.get("ID", "")).strip()
        if not uid:
            continue

        raw_label = user.get("label", None)
        if raw_label is None:
            if label_required:
                continue  # skip unlabelled support-set users
            label = -1
        else:
            label = 1 if str(raw_label) == "1" else 0

        profile = user.get("profile") or {}
        if isinstance(profile, str):
            try:
                import json as _json
                profile = _json.loads(profile)
            except Exception:
                profile = {}

        row = {
            "user_id": uid,
            "label": label,
            "dataset": "twibot-20",
            "statuses_count":   _safe_int(profile.get("statuses_count", 0)),
            "followers_count":  _safe_int(profile.get("followers_count", 0)),
            "friends_count":    _safe_int(profile.get("friends_count", 0)),
            "favourites_count": _safe_int(profile.get("favourites_count", 0)),
            "listed_count":     _safe_int(profile.get("listed_count", 0)),
            "account_age_days": _account_age_days(profile.get("created_at", "")),
            "default_profile":  int(bool(profile.get("default_profile", False))),
            "default_profile_image": int(bool(profile.get("default_profile_image", False))),
            "geo_enabled":  int(bool(profile.get("geo_enabled", False))),
            "verified":     int(bool(profile.get("verified", False))),
            "protected":    int(bool(profile.get("protected", False))),
        }
        rows.append(row)

    return pd.DataFrame(rows) if rows else pd.DataFrame()


def load_twibot20(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Load TwiBot-20 from the directory containing train.json, dev.json, test.json.

    Access: email shangbin@cs.washington.edu — then place files in data/raw/twibot-20/
    """
    data_dir = data_dir or (RAW_DIR / "twibot-20")
    if not data_dir.exists():
        logger.warning(f"TwiBot-20 directory not found at {data_dir}")
        return pd.DataFrame()

    logger.info(f"Loading TwiBot-20 from {data_dir} …")
    frames: List[pd.DataFrame] = []
    for split in ("train.json", "dev.json", "test.json"):
        path = data_dir / split
        if path.exists():
            logger.info(f"  Parsing {split} …")
            df = _parse_twibot20_file(path, label_required=True)
            if not df.empty:
                frames.append(df)
        else:
            logger.debug(f"  {split} not found, skipping.")

    if not frames:
        logger.warning("TwiBot-20: no labelled split files found.")
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True).drop_duplicates("user_id")
    logger.info(f"TwiBot-20 loaded: {len(df)} users "
                f"({df['label'].sum()} bots / {(df['label']==0).sum()} humans)")
    return df


def load_twibot20_edges(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Extract follow edges from TwiBot-20 'neighbor' fields.
    Returns DataFrame: source, target, edge_type
    """
    import json
    data_dir = data_dir or (RAW_DIR / "twibot-20")
    if not data_dir.exists():
        return pd.DataFrame(columns=["source", "target", "edge_type"])

    edges: List[tuple] = []
    for split in ("train.json", "dev.json", "test.json", "support.json"):
        path = data_dir / split
        if not path.exists():
            continue
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            for user in data:
                uid = str(user.get("ID", "")).strip()
                neighbor = user.get("neighbor") or {}
                if isinstance(neighbor, dict):
                    for nid in neighbor.get("following", []) or []:
                        edges.append((uid, str(nid), "follows"))
                    for nid in neighbor.get("follower", []) or []:
                        edges.append((str(nid), uid, "follows"))
        except Exception as e:
            logger.warning(f"  Edge parse error for {split}: {e}")

    if not edges:
        return pd.DataFrame(columns=["source", "target", "edge_type"])

    df = pd.DataFrame(edges, columns=["source", "target", "edge_type"]).drop_duplicates()
    logger.info(f"TwiBot-20 edges: {len(df)} follow relationships extracted.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  TwiBot-22
# ─────────────────────────────────────────────────────────────────────────────

def load_twibot22(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Load TwiBot-22 from the directory containing:
      user.json  — user profiles
      label.csv  — columns: id, label  (bot/human)
      split.csv  — columns: id, split  (train/val/test)

    Access: email shangbin@cs.washington.edu — then place files in data/raw/twibot-22/
    """
    import json
    data_dir = data_dir or (RAW_DIR / "twibot-22")
    if not data_dir.exists():
        logger.warning(f"TwiBot-22 directory not found at {data_dir}")
        return pd.DataFrame()

    user_path  = data_dir / "user.json"
    label_path = data_dir / "label.csv"

    if not user_path.exists() or not label_path.exists():
        logger.warning("TwiBot-22: user.json or label.csv not found.")
        return pd.DataFrame()

    logger.info(f"Loading TwiBot-22 from {data_dir} …")

    # Labels
    label_df = pd.read_csv(label_path, dtype=str)
    label_df.columns = [c.strip().lower() for c in label_df.columns]
    label_df = label_df.rename(columns={"id": "user_id"})
    label_df["label"] = label_df["label"].map(
        lambda x: 1 if str(x).strip().lower() in ("1", "bot") else 0
    )
    label_map = dict(zip(label_df["user_id"].astype(str), label_df["label"]))

    # User profiles
    try:
        with open(user_path, "r", encoding="utf-8") as f:
            users = json.load(f)
    except Exception as e:
        logger.warning(f"  Could not read user.json: {e}")
        return pd.DataFrame()

    rows = []
    for user in users:
        uid = str(user.get("id", user.get("ID", ""))).strip()
        if not uid or uid not in label_map:
            continue

        rows.append({
            "user_id":  uid,
            "label":    label_map[uid],
            "dataset":  "twibot-22",
            "statuses_count":   _safe_int(user.get("public_metrics", {}).get("tweet_count",
                                           user.get("statuses_count", 0))),
            "followers_count":  _safe_int(user.get("public_metrics", {}).get("followers_count",
                                           user.get("followers_count", 0))),
            "friends_count":    _safe_int(user.get("public_metrics", {}).get("following_count",
                                           user.get("friends_count", 0))),
            "favourites_count": _safe_int(user.get("favourites_count", 0)),
            "listed_count":     _safe_int(user.get("public_metrics", {}).get("listed_count",
                                           user.get("listed_count", 0))),
            "account_age_days": _account_age_days(user.get("created_at", "")),
            "default_profile":  int(bool(user.get("default_profile", False))),
            "default_profile_image": int(bool(user.get("default_profile_image", False))),
            "geo_enabled":  int(bool(user.get("geo_enabled", False))),
            "verified":     int(bool(user.get("verified", False))),
            "protected":    int(bool(user.get("protected", False))),
        })

    if not rows:
        logger.warning("TwiBot-22: no labelled users parsed.")
        return pd.DataFrame()

    df = pd.DataFrame(rows).drop_duplicates("user_id")
    logger.info(f"TwiBot-22 loaded: {len(df)} users "
                f"({df['label'].sum()} bots / {(df['label']==0).sum()} humans)")
    return df


def load_twibot22_edges(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Load TwiBot-22 follow edges from edge.csv.
    edge.csv columns: source_id, relation, target_id
    """
    data_dir = data_dir or (RAW_DIR / "twibot-22")
    edge_path = data_dir / "edge.csv"
    if not edge_path.exists():
        logger.warning("TwiBot-22 edge.csv not found.")
        return pd.DataFrame(columns=["source", "target", "edge_type"])

    logger.info("Loading TwiBot-22 edges …")
    df = pd.read_csv(edge_path, dtype=str)
    df.columns = [c.strip().lower() for c in df.columns]

    # Normalise column names (source_id / target_id or src / dst)
    src_col = next((c for c in df.columns if "source" in c or c == "src"), None)
    tgt_col = next((c for c in df.columns if "target" in c or c == "dst"), None)
    rel_col = next((c for c in df.columns if "rel" in c or "type" in c), None)

    if not src_col or not tgt_col:
        logger.warning("TwiBot-22 edge.csv: cannot identify source/target columns.")
        return pd.DataFrame(columns=["source", "target", "edge_type"])

    out = pd.DataFrame({
        "source": df[src_col].astype(str),
        "target": df[tgt_col].astype(str),
        "edge_type": df[rel_col].astype(str) if rel_col else "follows",
    }).drop_duplicates()
    # Keep only 'follow' type edges
    out = out[out["edge_type"].str.lower().str.contains("follow", na=False)]
    logger.info(f"TwiBot-22 edges: {len(out)} follow relationships.")
    return out


# ─────────────────────────────────────────────────────────────────────────────
#  Kaggle Twitter Bot Detection
# ─────────────────────────────────────────────────────────────────────────────

def load_kaggle_twitter_bot(
    csv_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Load the Kaggle Twitter Bot Detection CSV dataset.

    Expected file: data/raw/kaggle-twitter-bot/twitter_human_bots_dataset.csv
    (or any CSV with columns: account_type, followers_count, friends_count, etc.)

    Download via Kaggle CLI:
        kaggle datasets download -d davidmartngutierrez/twitter-bots-accounts
        unzip twitter-bots-accounts.zip -d data/raw/kaggle-twitter-bot/
    """
    if csv_path is None:
        # Try common filenames
        candidates = [
            RAW_DIR / "kaggle-twitter-bot" / "twitter_human_bots_dataset.csv",
            RAW_DIR / "kaggle-twitter-bot" / "twitter_bots_accounts.csv",
            RAW_DIR / "kaggle-twitter-bot" / "bots_data.csv",
        ]
        for candidate in candidates:
            if candidate.exists():
                csv_path = candidate
                break

    if csv_path is None or not csv_path.exists():
        # Also try any CSV inside the directory
        kaggle_dir = RAW_DIR / "kaggle-twitter-bot"
        if kaggle_dir.exists():
            csvs = list(kaggle_dir.glob("*.csv"))
            if csvs:
                csv_path = csvs[0]
                logger.info(f"  Using Kaggle CSV: {csv_path.name}")

    if csv_path is None or not csv_path.exists():
        logger.warning("Kaggle Twitter Bot dataset not found in data/raw/kaggle-twitter-bot/")
        return pd.DataFrame()

    logger.info(f"Loading Kaggle Twitter Bot dataset from {csv_path} …")
    try:
        df = pd.read_csv(csv_path, dtype=str, low_memory=False)
    except Exception as e:
        logger.warning(f"  Could not read Kaggle CSV: {e}")
        return pd.DataFrame()

    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    # Identify user_id column
    id_col = next((c for c in df.columns
                   if c in ("id", "user_id", "userid", "user_id:1", "id_str")), None)
    if id_col:
        df = df.rename(columns={id_col: "user_id"})
    else:
        df["user_id"] = df.index.astype(str)
    df["user_id"] = df["user_id"].astype(str).str.strip()

    # Identify label column
    label_col = next((c for c in df.columns
                      if c in ("account_type", "label", "bot", "is_bot", "class",
                                "target", "type")), None)
    if label_col:
        df["label"] = df[label_col].apply(
            lambda x: 1 if str(x).strip().lower() in ("bot", "1", "true", "yes", "spam")
            else 0
        )
    else:
        logger.warning("  No label column found in Kaggle CSV.")
        df["label"] = -1

    df["dataset"] = "kaggle-twitter-bot"

    # Numeric features
    for col in ("statuses_count", "followers_count", "friends_count",
                "favourites_count", "listed_count"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
        else:
            df[col] = 0

    if "created_at" in df.columns:
        df["account_age_days"] = df["created_at"].apply(_account_age_days)
    elif "account_created_at" in df.columns:
        df["account_age_days"] = df["account_created_at"].apply(_account_age_days)
    else:
        df["account_age_days"] = np.nan

    for col in ("default_profile", "default_profile_image", "geo_enabled",
                "verified", "protected"):
        if col in df.columns:
            df[col] = (df[col].astype(str).str.lower().isin(
                ["true", "1", "yes"]
            )).astype(int)
        else:
            df[col] = 0

    keep = ["user_id", "label", "dataset",
            "statuses_count", "followers_count", "friends_count",
            "favourites_count", "listed_count", "account_age_days",
            "default_profile", "default_profile_image", "geo_enabled",
            "verified", "protected"]

    df = df[keep].drop_duplicates("user_id")
    labeled = df[df["label"] != -1]
    logger.info(f"Kaggle Twitter Bot loaded: {len(df)} users "
                f"({labeled['label'].sum()} bots / "
                f"{(labeled['label']==0).sum()} humans)")
    return df


# ─────────────────────────────────────────────────────────────────────────────
#  Unified loader  (updated to include all five datasets)
# ─────────────────────────────────────────────────────────────────────────────

def load_all(
    cresci_path: Optional[Path] = None,
    caverlee_path: Optional[Path] = None,
    varol_path: Optional[Path] = None,
    twibot20_dir: Optional[Path] = None,
    twibot22_dir: Optional[Path] = None,
    kaggle_path: Optional[Path] = None,
    prefer_dataset: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load all available datasets and return a merged DataFrame.

    Parameters
    ----------
    prefer_dataset : if set, only that dataset is loaded.
                     Choices: 'cresci', 'caverlee', 'varol',
                              'twibot20', 'twibot22', 'kaggle'
    """
    loaders = {
        "cresci":   (load_cresci2017,        cresci_path),
        "caverlee": (load_caverlee2011,      caverlee_path),
        "varol":    (load_varol2017,         varol_path),
        "twibot20": (load_twibot20,          twibot20_dir),
        "twibot22": (load_twibot22,          twibot22_dir),
        "kaggle":   (load_kaggle_twitter_bot, kaggle_path),
    }

    if prefer_dataset:
        fn, path_arg = loaders[prefer_dataset]
        return fn(path_arg) if path_arg else fn()

    frames = []
    for name, (fn, path_arg) in loaders.items():
        df = fn(path_arg) if path_arg else fn()
        if not df.empty:
            frames.append(df)

    if not frames:
        logger.error("No datasets were successfully loaded.")
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates("user_id")
    logger.info(f"All datasets combined: {len(combined)} users "
                f"({combined['label'].sum()} bots / "
                f"{(combined['label']==0).sum()} humans)")
    return combined


def load_cresci_follow_edges(zip_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Extract follower/friend edge lists from cresci-2017.
    Returns DataFrame with columns: source, target, edge_type ('follows')
    """
    zip_path = zip_path or (RAW_DIR / "cresci-2017.csv.zip")
    if not zip_path.exists():
        logger.warning("cresci-2017 not found; no edge data.")
        return pd.DataFrame(columns=["source", "target", "edge_type"])

    logger.info("Extracting edge lists from cresci-2017 …")
    edges: List[Tuple[str, str]] = []
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        # Look for follower/friend list files
        edge_files = [n for n in names
                      if any(kw in n.lower()
                             for kw in ("follower", "friend", "edge", "relation"))]
        for member in edge_files:
            logger.info(f"  Reading edge file {member}")
            try:
                with zf.open(member) as f:
                    for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
                        parts = line.strip().split()
                        if len(parts) >= 2:
                            edges.append((parts[0], parts[1]))
            except Exception as e:
                logger.warning(f"  Edge parse error for {member}: {e}")

    if not edges:
        logger.info("  No explicit edge files found in cresci-2017.")
        return pd.DataFrame(columns=["source", "target", "edge_type"])

    df = pd.DataFrame(edges, columns=["source", "target"])
    df["edge_type"] = "follows"
    df = df.drop_duplicates()
    logger.info(f"  Extracted {len(df)} edges from cresci-2017.")
    return df


def load_caverlee_follow_edges(zip_path: Optional[Path] = None) -> pd.DataFrame:
    """
    Extract social graph edges from caverlee-2011.
    Returns DataFrame: source, target, edge_type
    """
    zip_path = zip_path or (RAW_DIR / "caverlee-2011.zip")
    if not zip_path.exists():
        logger.warning("caverlee-2011 not found; no edge data.")
        return pd.DataFrame(columns=["source", "target", "edge_type"])

    logger.info("Extracting edge lists from caverlee-2011 …")
    edges: List[Tuple[str, str]] = []
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        edge_files = [n for n in names
                      if any(kw in n.lower()
                             for kw in ("follower", "friend", "edge", "relation", "network"))]
        for member in edge_files:
            logger.info(f"  Reading edge file {member}")
            try:
                with zf.open(member) as f:
                    for line in io.TextIOWrapper(f, encoding="utf-8", errors="replace"):
                        parts = line.strip().split()
                        if len(parts) >= 2:
                            edges.append((parts[0], parts[1]))
            except Exception as e:
                logger.warning(f"  Edge parse error for {member}: {e}")

    if not edges:
        logger.info("  No explicit edge files found in caverlee-2011.")
        return pd.DataFrame(columns=["source", "target", "edge_type"])

    df = pd.DataFrame(edges, columns=["source", "target"])
    df["edge_type"] = "follows"
    df = df.drop_duplicates()
    logger.info(f"  Extracted {len(df)} edges from caverlee-2011.")
    return df


if __name__ == "__main__":
    df = load_all()
    print(df.info())
    print(df.head())
