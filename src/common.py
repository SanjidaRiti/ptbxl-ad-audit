"""Shared paths and metadata helpers for the PTB-XL anomaly-detection audit."""
import ast, os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Locations of downloaded inputs (see README). Override with environment variables if stored elsewhere.
PTBXL = Path(os.environ.get("PTBXL_DIR", ROOT / "data" / "ptb-xl-1.0.3"))
EXTERNAL = Path(os.environ.get("EXTERNAL_DIR", ROOT / "external"))
SPLITS = ROOT / "splits"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
RAW = RESULTS / "raw"
FIGS = ROOT / "figures"
for _d in (TABLES, RAW, FIGS, RESULTS / "scores"):
    _d.mkdir(parents=True, exist_ok=True)

# SCP rhythm statements other than sinus rhythm, plus ectopy/beat-level form statements.
RHYTHM_NONSINUS = ["SBRAD", "STACH", "SARRH", "AFIB", "AFLT", "SVTAC", "PSVT", "SVARR",
                   "PACE", "BIGU", "TRIGU"]
ECTOPY = ["PVC", "PAC", "BIGU", "TRIGU"]


def load_meta():
    df = pd.read_csv(PTBXL / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
    scp = pd.read_csv(PTBXL / "scp_statements.csv", index_col=0)
    return df, scp


def superclasses(codes, scp):
    diag = scp[scp.diagnostic == 1]
    return sorted({diag.loc[k, "diagnostic_class"] for k in codes if k in diag.index})


def device_group(dev):
    """Collapse the 11 device strings into manufacturer families (CS = Schiller CS, AT = Schiller AT)."""
    d = dev.replace(" ", "")
    if d.startswith("CS100"):
        return "CS100"
    if d.startswith("CS-12"):
        return "CS-12"
    if d.startswith("AT-60"):
        return "AT-60"
    if d.startswith("AT-6C"):
        return "AT-6C"
    if d.startswith("AT-6"):
        return "AT-6"
    return d
