#!/usr/bin/env python3
"""Minimal brotli CLI wrapper backed by the hash-pinned Python Brotli wheel."""

import argparse
import sys
from pathlib import Path

import brotli


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Parse the subset of brotli CLI flags used by OxidizeMath scripts."""
    parser = argparse.ArgumentParser(prog="brotli", add_help=True)
    parser.add_argument("-V", "--version", action="store_true", help="Print version")
    parser.add_argument("-d", "--decompress", action="store_true", help="Decompress input")
    parser.add_argument("-c", "--stdout", action="store_true", help="Write to stdout")
    parser.add_argument("-k", "--keep", action="store_true", help="Keep input files")
    parser.add_argument("-f", "--force", action="store_true", help="Overwrite existing output")
    parser.add_argument("-q", "--quality", type=int, default=11, help="Compression quality (0-11)")
    for level in range(12):
        parser.add_argument(
            f"-{level}",
            dest="quality",
            action="store_const",
            const=level,
            help=argparse.SUPPRESS,
        )
    parser.add_argument("files", nargs="*", help="Input files (stdin if omitted)")
    return parser.parse_args(argv)


def transform(data: bytes, decompress: bool, quality: int) -> bytes:
    """Compress or decompress raw bytes using python-brotli."""
    if decompress:
        return brotli.decompress(data)
    return brotli.compress(data, quality=quality)


def output_path_for(src: Path, decompress: bool) -> Path:
    """Compute default destination path for file-to-file mode."""
    if decompress:
        if src.suffix != ".br":
            raise ValueError(f"Expected .br extension for decompression: {src}")
        return src.with_suffix("")
    return src.with_name(f"{src.name}.br")


def process_file(src: Path, args: argparse.Namespace) -> None:
    """Process a single file in either stdout or sidecar output mode."""
    result = transform(src.read_bytes(), args.decompress, args.quality)
    if args.stdout:
        sys.stdout.buffer.write(result)
        return
    dest = output_path_for(src, args.decompress)
    if dest.exists() and not args.force:
        raise FileExistsError(f"Output file already exists: {dest}")
    dest.write_bytes(result)
    if not args.keep:
        src.unlink()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.version:
        print(f"brotli {brotli.__version__} (python-brotli)")
        return 0
    if not args.files:
        payload = sys.stdin.buffer.read()
        sys.stdout.buffer.write(transform(payload, args.decompress, args.quality))
        return 0
    for file_arg in args.files:
        process_file(Path(file_arg), args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
