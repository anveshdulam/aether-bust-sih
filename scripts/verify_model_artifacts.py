"""Verify AETHER-BUST release artifacts (existence, byte size, and SHA-256)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.ml.artifacts_manifest import compute_sha256, load_release_manifest  # noqa: E402


def main() -> int:
    manifest = load_release_manifest(ROOT / "remediation" / "model_release" / "artifact_manifest.json")
    print(f"Release: {manifest['release_id']} ({manifest['status']})")
    ok_all = True
    for name, spec in manifest["artifacts"].items():
        path = ROOT / spec["relative_path"]
        if not path.is_file():
            print(f"  [MISSING]  {name} -> {spec['relative_path']}")
            ok_all = False
            continue
        actual_size = path.stat().st_size
        actual_sha = compute_sha256(path)
        size_ok = actual_size == spec["size_bytes"]
        sha_ok = actual_sha == spec["sha256"]
        if size_ok and sha_ok:
            print(f"  [VERIFIED] {name} ({actual_size:,} B, sha256={actual_sha[:16]}...)")
        else:
            print(
                f"  [MISMATCH] {name} size={actual_size}/{spec['size_bytes']} "
                f"sha256={actual_sha[:16]}.../{spec['sha256'][:16]}..."
            )
            ok_all = False

    if not ok_all:
        print("\nMissing/mismatched binary weights can be placed in backend/app/ml/weights/")
        print("See remediation/model_release/artifact_manifest.json for exact expected hashes.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
