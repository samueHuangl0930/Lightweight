"""Download the public datasets and verify them by SHA-256."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

_NSL = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
_CIC = (
    "https://raw.githubusercontent.com/Western-OC2-Lab/"
    "Intrusion-Detection-System-Using-Machine-Learning/main/data/"
)
_ICS = "http://www.ece.uah.edu/~thm0009/icsdatasets/"

# (dataset, filename, url, sha256)
FILES = [
    ("nsl_kdd", "KDDTrain+.txt", _NSL + "KDDTrain%2B.txt",
     "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95"),
    ("nsl_kdd", "KDDTest+.txt", _NSL + "KDDTest%2B.txt",
     "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84"),
    ("cicids2017", "CICIDS2017_sample.csv", _CIC + "CICIDS2017_sample.csv",
     "03ba3626a0f9bb73b90c56772893e68b0577285130891cd7d811542c17b032dd"),
    ("gas_pipeline", "gas_final.arff", _ICS + "gas_final.arff",
     "bfe14cf8656f58e7840a2d8b366febb0da7593d2af262ab936ec8029e505695a"),
    ("water_storage_tank", "water_final.arff", _ICS + "water_final.arff",
     "723fcdedc27f8ba2b3cf52ccbc6e9f6b5a0edb58564f748758a474cf699543a3"),
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(root: str | Path = "data/raw", datasets=None) -> None:
    for name, filename, url, digest in FILES:
        if datasets and name not in datasets:
            continue
        target = Path(root) / name / filename
        if target.exists() and _sha256(target) == digest:
            print(f"ok        {target}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + ".part")
        print(f"download  {target}")
        with urllib.request.urlopen(url, timeout=60) as response:
            partial.write_bytes(response.read())
        if _sha256(partial) != digest:
            raise RuntimeError(f"Checksum mismatch for {url}; kept the download at {partial}")
        partial.replace(target)
