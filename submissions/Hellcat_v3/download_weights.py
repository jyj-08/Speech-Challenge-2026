"""Download the Hellcat v3 Whisper checkpoint (Transformers format, fp32, 2 shards, 3.2 GB) and check its sha256.

    python submissions/Hellcat_v3/download_weights.py weights/hellcat-whisper-turbo-ko-tactical-v3
"""
import hashlib
import os
import sys
import urllib.request

BASE = "https://github.com/p030610/Speech-Challenge-2026/releases/download/hellcat-whisper-turbo-ko-tactical-v3/"
HERE = os.path.dirname(os.path.abspath(__file__))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(out):
    os.makedirs(out, exist_ok=True)
    sums = {}
    with open(os.path.join(HERE, "SHA256SUMS"), encoding="utf-8") as f:
        for line in f:
            if line.strip():
                digest, name = line.split()
                sums[name.lstrip("*")] = digest
    for name, digest in sums.items():
        dst = os.path.join(out, name)
        if not (os.path.exists(dst) and sha256(dst) == digest):
            print("download", name, flush=True)
            urllib.request.urlretrieve(BASE + name, dst)
        if sha256(dst) != digest:
            sys.exit("sha256 mismatch: " + name)
    print("ok:", out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "weights/hellcat-whisper-turbo-ko-tactical-v3")
