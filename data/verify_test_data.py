"""Check the portable CSV fixture without importing the training stack."""
import csv
import hashlib
from pathlib import Path

TEST = Path(__file__).resolve().parent / "test"


def verify():
    expected, name = (TEST / "SHA256SUMS").read_text("ascii").split()
    if name != "toy.csv":
        raise ValueError("Unexpected fixture name")
    data = (TEST / name).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Test data checksum mismatch. Restore data/test/toy.csv from Git.")
    rows = list(csv.DictReader(data.decode("ascii").splitlines()))
    if len(rows) != 32 or len({r["cell_id"] for r in rows}) != 32:
        raise ValueError("Expected 32 distinct cell IDs")
    return expected


if __name__ == "__main__":
    print("Verified toy.csv", verify())
