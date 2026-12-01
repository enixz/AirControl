"""Install the checksum-pinned X-ASR 480 ms model used by AirControl releases."""

import hashlib
import os
import shutil
import tarfile
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MODEL = "sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05"
URL = f"https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/{MODEL}.tar.bz2"
HASHES = {
    "encoder.int8.onnx": "908596dcc137a73b95be908ca55e88caa1b3dbbe8027c171615f4b0609c5eb1e",
    "decoder.onnx": "a1cbc9eac2d5e3fb6617a218c67ad6daaa7f4e0fd225f08b2c22ab0413c8c257",
    "joiner.int8.onnx": "aedb7fa697b2ab43f20499826fff7c997eea7d67db77be97769aeeeb726e63b3",
    "tokens.txt": "b818a60878b9aae978cbb8ad594acbd403d76d1af2e31ef4197c84e2dbdba27c",
}


def valid(directory):
    for name, expected in HASHES.items():
        path = directory / name
        if not path.is_file():
            return False
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            return False
    return True


def main():
    dest = ROOT / "models" / "x-asr"
    if valid(dest):
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp)
        with urlopen(URL, timeout=120) as source, tarfile.open(fileobj=source, mode="r|bz2") as archive:
            for member in archive:
                name = Path(member.name).name
                if member.isfile() and name in HASHES:
                    with (stage / name).open("wb") as out:
                        shutil.copyfileobj(archive.extractfile(member), out)
        if not valid(stage):
            raise RuntimeError("Incomplete X-ASR download or SHA-256 mismatch")
        dest.mkdir(exist_ok=True)
        for name in HASHES:
            os.replace(stage / name, dest / name)


if __name__ == "__main__":
    main()
