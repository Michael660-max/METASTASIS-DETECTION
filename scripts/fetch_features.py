"""Fetch the pinned torchmil UNI release into an ignored local directory."""

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1] / "data/torchmil"
REV = "df4ecd131c3649115799ecc1b7927af5aafbd6df"
BASE = f"https://huggingface.co/datasets/torchmil/Camelyon16_MIL/resolve/{REV}/dataset/"
REFERENCE = "https://camelyon-dataset.s3.amazonaws.com/CAMELYON16/evaluation/reference.csv"
ASSETS = [
    ("reference.csv", REFERENCE, "12c526868219a5c54931ac052057c6e9ad05df3b67d2b5dadf22ec8aa764601c"),
    ("splits.csv", BASE + "splits.csv", "34496befa7e883e75230e9d39a5b85efda32637c9d87f9381043c94ecdbe611f"),
    ("labels", BASE + "patches_512/labels.tar.gz", "8bbaa80fdf69e422d7ae3e46edd39939308f16f3d7c048a6b6bbf11a986cf490"),
    ("coords", BASE + "patches_512/coords.tar.gz", "78e5949d46c7e7861850f556fc24b2c23c273d88cf6af6c40cef7069b9577e13"),
    ("features", BASE + "patches_512/features/features_UNI.tar.gz", "59ee5d410f8e40b43a2f82088bfa25f405bf891eeca59aa31ea792db7223fa71"),
]


class DigestStream:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.digest.update(data)
        return data


def fetch(root, name, url, expected):
    destination = root / name
    if destination.exists():
        print(f"Keeping existing {destination}", flush=True)
        return
    print(f"Fetching {name}", flush=True)
    with tempfile.TemporaryDirectory(dir=root) as temp:
        staged = Path(temp) / name
        with subprocess.Popen(["curl", "-fsSL", url + "?download=true"], stdout=subprocess.PIPE) as proc:
            with proc.stdout as pipe:
                stream = DigestStream(pipe)
                if name.endswith(".csv"):
                    with staged.open("wb") as out:
                        shutil.copyfileobj(stream, out)
                else:
                    staged.mkdir()
                    with tarfile.open(fileobj=stream, mode="r|gz", bufsize=1024*1024) as archive:
                        for member in archive:
                            if member.isdir():
                                continue
                            filename = Path(member.name).name
                            if not member.isfile() or not re.fullmatch(r"(normal|tumor|test)_\d{3}\.npy", filename):
                                raise ValueError(f"Unexpected archive entry {member.name}")
                            with (staged / filename).open("xb") as out:
                                shutil.copyfileobj(archive.extractfile(member), out)
                while stream.read(1024 * 1024):
                    pass
            if proc.wait() or stream.digest.hexdigest() != expected:
                raise ValueError(f"Incomplete download or SHA-256 mismatch for {name}")
        staged.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for asset in ASSETS:
        if asset[0] != "features" or not args.metadata_only:
            fetch(args.root, *asset)
