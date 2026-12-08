#!/usr/bin/env python3
"""Extract selected files from the QAIRT SDK zip using HTTP range requests.

The full SDK is ~2.3 GB; the phone service only needs the QNN headers (to
compile) and four runtime libraries (to run on the phone).  This script reads
the zip central directory remotely and downloads only the members asked for.

Usage:
  fetch_qairt.py --dest DIR --headers            # include/QNN/** only
  fetch_qairt.py --dest DIR --runtime-libs v75   # aarch64-android + hexagon libs
  fetch_qairt.py --list | grep QnnHtp            # inspect layout

Only the Python standard library is used.
"""
from __future__ import annotations

import argparse
import fnmatch
import io
import os
import sys
import urllib.request
import zipfile

DEFAULT_VERSION = "2.47.0.260601"
URL_TEMPLATE = (
    "https://softwarecenter.qualcomm.com/api/download/software/sdks/"
    "Qualcomm_AI_Runtime_Community/All/{v}/v{v}.zip"
)

RUNTIME_LIBS = [
    "lib/aarch64-android/libQnnHtp.so",
    "lib/aarch64-android/libQnnSystem.so",
    "lib/aarch64-android/libQnnHtpV{arch}Stub.so",
    "lib/hexagon-v{arch}/unsigned/libQnnHtpV{arch}Skel.so",
]


class RangeFile(io.RawIOBase):
    """Seekable read-only file object backed by HTTP range requests."""

    def __init__(self, url: str, block: int = 1 << 20):
        self.url = self._resolve(url)
        self.pos = 0
        self.block = block
        self.cache: dict[int, bytes] = {}
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            cr = r.headers.get("Content-Range", "")
        if "/" not in cr:
            raise RuntimeError(f"server does not support range requests: {cr!r}")
        self.size = int(cr.rsplit("/", 1)[1])

    @staticmethod
    def _resolve(url: str) -> str:
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.geturl()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            self.pos = self.size + off
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        for attempt in range(5):
            try:
                req = urllib.request.Request(
                    self.url, headers={"Range": f"bytes={start}-{end - 1}"}
                )
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read()
            except Exception as exc:  # noqa: BLE001
                if attempt == 4:
                    raise
                print(f"retry range {start}-{end}: {exc}", file=sys.stderr)
        raise AssertionError("unreachable")

    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if n > 4 * self.block:
            data = self._fetch(self.pos, self.pos + n)
            self.pos += n
            return data
        out = bytearray()
        while n > 0:
            idx = self.pos // self.block
            if idx not in self.cache:
                start = idx * self.block
                self.cache = {idx: self._fetch(start, min(start + self.block, self.size))}
            chunk = self.cache[idx]
            off = self.pos - idx * self.block
            take = min(n, len(chunk) - off)
            out += chunk[off : off + take]
            self.pos += take
            n -= take
        return bytes(out)

    def readinto(self, b) -> int:  # type: ignore[override]
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def strip_root(name: str) -> str:
    # Members look like "qairt/2.47.0.260601/include/QNN/QnnTypes.h".
    parts = name.split("/")
    return "/".join(parts[2:]) if len(parts) > 2 else name


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default=DEFAULT_VERSION)
    ap.add_argument("--url", default=None)
    ap.add_argument("--dest", default="qairt")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--headers", action="store_true", help="extract include/QNN/**")
    ap.add_argument("--runtime-libs", metavar="ARCH", help="e.g. 75 for HTP v75")
    ap.add_argument("--pattern", action="append", default=[], help="extra glob on stripped path")
    args = ap.parse_args()

    url = args.url or URL_TEMPLATE.format(v=args.version)
    zf = zipfile.ZipFile(RangeFile(url))
    infos = [i for i in zf.infolist() if not i.is_dir()]

    if args.list:
        for i in infos:
            print(f"{i.file_size:>12} {strip_root(i.filename)}")
        return 0

    wanted: list[str] = list(args.pattern)
    if args.headers:
        wanted.append("include/QNN/*")
    if args.runtime_libs:
        arch = args.runtime_libs.lstrip("vV")
        wanted += [p.format(arch=arch) for p in RUNTIME_LIBS]
    if not wanted:
        ap.error("nothing to extract")

    got = 0
    for i in infos:
        rel = strip_root(i.filename)
        if not any(fnmatch.fnmatch(rel, w) for w in wanted):
            continue
        out = os.path.join(args.dest, rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with zf.open(i) as src, open(out, "wb") as dst:
            while True:
                buf = src.read(1 << 20)
                if not buf:
                    break
                dst.write(buf)
        got += 1
        print(f"extracted {rel} ({i.file_size} bytes)")

    if args.runtime_libs:
        for p in RUNTIME_LIBS:
            rel = p.format(arch=args.runtime_libs.lstrip("vV"))
            if not os.path.exists(os.path.join(args.dest, rel)):
                print(f"missing runtime lib: {rel}", file=sys.stderr)
                return 1
    if got == 0:
        print("no member matched", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
