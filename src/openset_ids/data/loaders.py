"""Read each raw dataset into (features, string labels). No balancing or scaling here."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# NSL-KDD attack name -> category (standard grouping, including the test-only attacks).
_NSL_GROUPS = {
    "Normal": "normal",
    "DoS": "apache2 back land mailbomb neptune pod processtable smurf teardrop udpstorm",
    "Probe": "ipsweep mscan nmap portsweep saint satan",
    "R2L": "ftp_write guess_passwd imap multihop named phf sendmail snmpgetattack snmpguess spy "
    "warezclient warezmaster worm xlock xsnoop",
    "U2R": "buffer_overflow httptunnel loadmodule perl ps rootkit sqlattack xterm",
}
NSL_CATEGORY = {name: cat for cat, names in _NSL_GROUPS.items() for name in names.split()}
NSL_CATEGORICAL = ["f1", "f2", "f3"]  # protocol_type, service, flag

ICS_CLASSES = ["Normal", "NMRI", "CMRI", "MSCI", "MPCI", "MFCI", "DoS", "Recon"]


def _load_nsl_kdd(folder: Path) -> tuple[pd.DataFrame, pd.Series]:
    parts = [pd.read_csv(folder / f, header=None) for f in ("KDDTrain+.txt", "KDDTest+.txt")]
    frame = pd.concat(parts, ignore_index=True)
    labels = frame[41].map(NSL_CATEGORY)
    if labels.isna().any():
        raise ValueError(f"Unmapped NSL-KDD labels: {frame[41][labels.isna()].unique()}")
    features = frame.iloc[:, :41]  # column 42 is the difficulty score, not a feature
    features.columns = [f"f{i}" for i in range(41)]
    return features, labels


def _load_cicids2017(folder: Path) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(folder / "CICIDS2017_sample.csv")
    labels = frame.pop("Label").str.strip().replace({"BENIGN": "Normal"})
    # Flow rates of zero-duration flows are inf/NaN.
    return frame.replace([np.inf, -np.inf], np.nan).fillna(0.0), labels


def _load_ics(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    names, header_lines = [], 0
    with path.open(encoding="utf-8") as handle:
        for header_lines, line in enumerate(handle, start=1):  # noqa: B007
            lowered = line.strip().lower()
            if lowered.startswith("@attribute"):
                names.append(line.split("'")[1])
            elif lowered == "@data":
                break
    frame = pd.read_csv(path, skiprows=header_lines, header=None, names=names)
    codes = frame.pop("result").astype(str).str.strip().astype(int)
    return frame, codes.map(dict(enumerate(ICS_CLASSES)))


DATASETS = {
    "nsl_kdd": _load_nsl_kdd,
    "gas_pipeline": lambda d: _load_ics(d / "gas_final.arff"),
    "cicids2017": _load_cicids2017,
    "water_storage_tank": lambda d: _load_ics(d / "water_final.arff"),
}


def load_raw(name: str, root: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    folder = Path(root) / name
    if not folder.exists():
        raise FileNotFoundError(f"{folder} not found. Run `openset-ids download` first.")
    return DATASETS[name](folder)
