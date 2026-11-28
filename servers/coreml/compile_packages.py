"""Compile local ML Programs and reuse identical package weights via APFS cloning."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile


def identical(left, right):
    if not left.is_file() or left.stat().st_size != right.stat().st_size:
        return False
    with left.open("rb") as a, right.open("rb") as b:
        return hashlib.file_digest(a, "sha256").digest() == hashlib.file_digest(b, "sha256").digest()


def compile_package(source, scratch):
    target = source.with_suffix(".mlmodelc")
    if target.exists():
        raise FileExistsError(f"{target} already exists")
    with tempfile.TemporaryDirectory(dir=scratch, prefix="zonos-compile-") as work:
        subprocess.run(["xcrun", "coremlcompiler", "compile", str(source), work], check=True)
        compiled = Path(work) / target.name
        original_weights = source / "Data" / "com.apple.CoreML"

        def copy_file(path, destination):
            relative = Path(path).relative_to(compiled)
            existing = original_weights / relative
            if relative.parts[0] == "weights" and identical(existing, Path(path)):
                subprocess.run(["cp", "-c", str(existing), destination], check=True)
            else:
                shutil.copy2(path, destination)

        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".zonos-compiled-") as staging:
            pending = Path(staging) / target.name
            shutil.copytree(compiled, pending, copy_function=copy_file)
            pending.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("packages", nargs="+", type=Path)
    args = parser.parse_args()
    for package in args.packages:
        if package.suffix != ".mlpackage" or not package.is_dir():
            parser.error(f"Expected a Core ML package: {package}")
        compile_package(package.resolve(), args.scratch)
