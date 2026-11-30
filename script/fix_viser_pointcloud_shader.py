"""Repair the installed Viser point shader's uniform precision for strict WebGL drivers.

Run with the same Python as the viewer. This patches only the generated browser
bundle, preserving an exact backup; no camera, geometry, or control data changes.
"""

import base64
import hashlib
from pathlib import Path
import re

import viser
import zstandard


def main() -> None:
    """Make the known two shader declarations agree, or reject an unknown bundle."""
    path = Path(viser.__file__).resolve().parent / "client/build/index.html"
    original = path.read_bytes()
    html = original.decode()
    bundle = re.search(r'data-c="([^"]+)"', html)
    size = re.search(r'data-cs="([0-9]+)"', html)
    if bundle is None or size is None:
        raise ValueError(f"Unsupported Viser client bundle: {path}")
    javascript = zstandard.ZstdDecompressor().decompress(base64.b64decode(bundle[1])).decode()
    old = "uniform float point_shading_enabled;"
    new = "uniform mediump float point_shading_enabled;"
    if old not in javascript and javascript.count(new) == 2:
        print(f"Already repaired: {path}")
        return
    if javascript.count(old) != 2 or new in javascript:
        raise ValueError("Expected exactly two affected point shader declarations; bundle was not modified")
    patched = javascript.replace(old, new).encode()
    encoded = base64.b64encode(zstandard.ZstdCompressor().compress(patched)).decode()
    html = html[: bundle.start(1)] + encoded + html[bundle.end(1) :]
    html = re.sub(r'data-cs="[0-9]+"', f'data-cs="{len(patched)}"', html, count=1)
    digest = hashlib.sha256(original).hexdigest()
    backup = path.with_name(f"index.before-point-precision-{digest[:12]}.html")
    if backup.exists() and backup.read_bytes() != original:
        raise ValueError(f"Backup differs: {backup}")
    backup.write_bytes(original)
    temporary = path.with_suffix(".html.tmp")
    temporary.write_text(html)
    temporary.replace(path)
    print(f"Repaired: {path}\nBackup: {backup}\nRestart the viewer and reload its browser page.")


if __name__ == "__main__":
    main()
