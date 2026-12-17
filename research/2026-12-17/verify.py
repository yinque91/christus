"""核验历史研究档案与 CIRP10 的配对均值。仅使用 Python 3.10+ 标准库，不解压到磁盘。"""
import hashlib
import json
import lzma
from pathlib import Path, PurePosixPath
from statistics import mean
import tarfile

root = Path(__file__).resolve().parent
packages = root / "bundles"

def require(value, message):
    if not value:
        raise ValueError(message)

def main():
    hashes = (packages / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    require(len(hashes) == 8, "Missing checksum entries")
    for line in hashes:
        digest, name = line.split("  ", 1)
        require(Path(name).name == name, name)
        require(hashlib.sha256((packages / name).read_bytes()).hexdigest() == digest, name)
    files = {}
    with lzma.open(packages / "FILES.sha256.xz", "rt", encoding="utf8") as f:
        for line in f:
            digest, name = line.rstrip("\n").split("  ", 1)
            require(name not in files, name)
            files[name] = digest
    count = len(files)
    unique = len(set(files.values()))
    paired = None
    for archive in sorted(packages.glob("*.tar.xz")):
        with tarfile.open(archive, "r|xz") as tar:
            for member in tar:
                name = member.name
                p = PurePosixPath(name)
                require(member.isfile() and not p.is_absolute() and ".." not in p.parts, name)
                data = tar.extractfile(member).read()
                require(hashlib.sha256(data).hexdigest() == files.pop(name, None), name)
                if name == "05-VM/CIRP10/data/paired.json":
                    paired = json.loads(data)
                if (root / "browse" / name).is_file():
                    require((root / "browse" / name).read_bytes().replace(b"\r\n", b"\n") == data, name)
        print("OK", archive.name)
    require(not files and paired and count == 24732 and unique == 3490, "Unexpected file inventory")
    print(count, "paths,", unique, "unique contents")
    records = paired["E06"]["pairs"]
    require(len(records) == 4, "E06 paired seeds")
    for key, expected in (("active", 0.16471), ("passive", 0.15917), ("random", 0.16084)):
        result = mean(row[key] for row in records)
        require(round(result, 5) == expected, key)
        print(key, format(result, ".5f"))
    print("E09", paired["E09"])

if __name__ == "__main__":
    main()

