#!/usr/bin/env python3
"""
qa_scene_audit.py — Automated Forensic Release Gate for Pixel Barista Isometric Scenes & Asset Packs.

Checks:
1. Master SHA-256 Read-Only integrity (optional --sha-json)
2. Pure #000000 black pixel count == 0
3. Localized straight-line tile seam scan (V5.2 anti-horizon check)
4. Optional BaseClean WaterUnderbed dry-land bit-for-bit identity (dry_diff == 0)
5. Optional Sprite/Layer directory check: strict {0, 255} binary alpha, 0 chroma fringe, 0 pure black
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from asset_extractor_v2 import audit_png, verify_tile_seamless
from domino_v52 import scan_straight_line_seams, sha256_file


def main() -> None:
    ap = argparse.ArgumentParser(description="Pixel Barista Automated Forensic QA Release Gate")
    ap.add_argument("--master", default=None, help="Scene master PNG to audit")
    ap.add_argument("--sha-json", default=None, help="Expected master_sha256.json lockfile")
    ap.add_argument("--underbed", default=None, help="Water underbed PNG to verify 0 dry diff")
    ap.add_argument("--water-map", default=None, help="06_water_map.png paired with --underbed")
    ap.add_argument("--sprites-dir", default=None, help="Directory of binary-alpha sprite PNGs")
    ap.add_argument("--tiles-dir", default=None, help="Directory of seamless 64x64 tile PNGs")
    ap.add_argument("--seam-threshold", type=float, default=1.75)
    args = ap.parse_args()

    report = {"pass": True, "checks": {}}

    if args.master:
        mp = Path(args.master).resolve()
        arr = np.array(Image.open(mp).convert("RGB"))
        pb = int(np.sum((arr[:, :, 0] == 0) & (arr[:, :, 1] == 0) & (arr[:, :, 2] == 0)))
        digest = sha256_file(mp)
        sha_ok = True
        if args.sha_json:
            exp = json.loads(Path(args.sha_json).read_text()).get("sha256")
            sha_ok = (digest == exp)
        seams = scan_straight_line_seams(mp, segment_len=32, threshold=args.seam_threshold)
        master_ok = (pb == 0) and sha_ok and (len(seams["global_rows_gt_threshold"]) == 0)
        report["checks"]["master"] = {
            "file": mp.name,
            "size": [int(arr.shape[1]), int(arr.shape[0])],
            "sha256": digest,
            "sha_match": sha_ok,
            "pure_black_px": pb,
            "global_seam_rows": seams["global_rows_gt_threshold"],
            "pass": master_ok,
        }
        if not master_ok:
            report["pass"] = False

        if args.underbed and args.water_map:
            ub = np.array(Image.open(args.underbed).convert("RGB"))
            wm = np.array(Image.open(args.water_map).convert("RGB"))
            dry = wm[:, :, 0] == 0
            dry_diff = int(np.sum(np.any(ub[dry] != arr[dry], axis=1)))
            report["checks"]["underbed"] = {"dry_diff_px": dry_diff, "pass": dry_diff == 0}
            if dry_diff != 0:
                report["pass"] = False

    if args.sprites_dir:
        d = Path(args.sprites_dir).resolve()
        rows = [audit_png(p, key="green") for p in sorted(d.glob("*.png")) if not p.name.startswith("_")]
        fails = [r for r in rows if not r["pass"]]
        report["checks"]["sprites"] = {
            "total": len(rows),
            "passed": len(rows) - len(fails),
            "failed": fails,
            "pass": len(fails) == 0,
        }
        if fails:
            report["pass"] = False

    if args.tiles_dir:
        d = Path(args.tiles_dir).resolve()
        rows = [verify_tile_seamless(p) for p in sorted(d.glob("*.png"))]
        fails = [r for r in rows if not r["pass"]]
        report["checks"]["tiles"] = {
            "total": len(rows),
            "passed": len(rows) - len(fails),
            "failed": fails,
            "pass": len(fails) == 0,
        }
        if fails:
            report["pass"] = False

    print(json.dumps(report, indent=2))
    if not report["pass"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
