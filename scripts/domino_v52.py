#!/usr/bin/env python3
"""
domino_v52.py — Pixel Barista / Isometric Scene V6.0 Domino, V5.1 DP Restitch,
V5.2 Eroded-Margin Anti-Horizon & Forensic Straight-Line Seam-Bridge CLI.

Zero hardcoded paths. Requires Python 3.9+ with Pillow and NumPy:
  uv run --with pillow --with numpy python3 tools/domino_v52.py --help
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageFilter


TILE_W = 256
TILE_H = 144
SCALE_W = 1344
SCALE_H = 756


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_tile_plan(canvas_w: int, canvas_h: int) -> List[Dict]:
    """Build outward spiral overlapping 256x144 tile grid (min 36px overlap)."""
    def axis_starts(total: int, span: int, min_overlap: int) -> List[int]:
        if total <= span:
            return [0]
        step = span - min_overlap
        n = int(np.ceil((total - span) / step)) + 1
        return [int(round(i * (total - span) / (n - 1))) for i in range(n)]

    xs = axis_starts(canvas_w, TILE_W, 48)
    ys = axis_starts(canvas_h, TILE_H, 36)
    cx, cy = (canvas_w - TILE_W) / 2.0, (canvas_h - TILE_H) / 2.0

    # Place center seed C0 first, then sort remaining outward by distance from center
    raw = []
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            d = (x - cx) ** 2 + (y - cy) ** 2
            raw.append((d, r, c, x, y))
    raw.sort(key=lambda t: (t[0], t[1], t[2]))

    tiles = []
    for idx, (_, r, c, x, y) in enumerate(raw):
        name = "C0" if idx == 0 else f"T{idx}"
        tiles.append({"name": name, "ox": int(x), "oy": int(y), "row": r, "col": c, "committed": False})
    return tiles


def make_double_key_guide(color_im: Image.Image, hard_mask: np.ndarray | None, blur_radius: float = 2.2) -> Image.Image:
    """
    Double-Key Broken-3D Preprocessor for Painterly/Natural Exteriors:
    Softly blurs organic foliage/rock/grass zones (breaking sharp 3D CAD edges so NB3
    invents 3x Chucklefish micro-texture) while keeping hard architectural props razor-sharp.
    """
    rgb = np.array(color_im.convert("RGB"), dtype=np.float32)
    blurred = np.array(color_im.convert("RGB").filter(ImageFilter.GaussianBlur(radius=blur_radius)), dtype=np.float32)
    # Subtle hue-shifted cool plum-indigo lift in deep shadows to prevent grey 3D murk
    lum = 0.299 * blurred[:, :, 0] + 0.587 * blurred[:, :, 1] + 0.114 * blurred[:, :, 2]
    shadow_w = np.clip((110.0 - lum) / 110.0, 0.0, 1.0)[..., None]
    plum_tint = np.array([6.0, -4.0, 14.0], dtype=np.float32)
    blurred = np.clip(blurred + shadow_w * plum_tint, 0, 255)

    if hard_mask is not None:
        m = (hard_mask > 127)[..., None]
        out = np.where(m, rgb, blurred)
    else:
        out = blurred
    return Image.fromarray(out.astype(np.uint8), "RGB")


def extract_tile_256x144(raw_path: Path, method: str = "box") -> Tuple[Image.Image, float | None]:
    """Extract logical 256x144 tile from 16:9 NB3 output via Box downsample or phase-locked 3x3 median."""
    if method == "median":
        from asset_extractor_v2 import extract_virtual_grid

        raw_rgb = np.array(Image.open(raw_path).convert("RGB"))
        snapped, mad = extract_virtual_grid(raw_rgb, TILE_W, TILE_H)
        return Image.fromarray(snapped, "RGB"), mad
    return box_extract_256x144(raw_path), None


def apply_shift_edge_pad(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Shift an HxWxC tile by (dx, dy) using edge-pixel replication instead of #000000 zero padding."""
    if dx == 0 and dy == 0:
        return arr.copy()
    h, w = arr.shape[:2]
    ys = np.clip(np.arange(h) - dy, 0, h - 1)
    xs = np.clip(np.arange(w) - dx, 0, w - 1)
    return arr[np.ix_(ys, xs)]


def box_extract_256x144(raw_path: Path) -> Image.Image:
    """Exact Box downsample any 16:9 NB3 output (1344x756 or 2K) to logical 256x144."""
    im = Image.open(raw_path).convert("RGB")
    if im.size != (SCALE_W, SCALE_H):
        im = im.resize((SCALE_W, SCALE_H), Image.Resampling.BOX)
    return im.resize((TILE_W, TILE_H), Image.Resampling.BOX)


def find_best_shift(
    cand: np.ndarray,
    canvas: np.ndarray,
    locked_mask: np.ndarray,
    ox: int,
    oy: int,
    max_shift: int = 12,
) -> Tuple[int, int, float]:
    """Search integer shifts (dx, dy) maximizing overlap agreement with locked canvas."""
    h, w = cand.shape[:2]
    ref_crop = canvas[oy : oy + h, ox : ox + w].astype(np.float32)
    m_crop = locked_mask[oy : oy + h, ox : ox + w]
    if not np.any(m_crop):
        return 0, 0, 0.0

    cand_f = cand.astype(np.float32)
    best = (0, 0, 1e9)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            y0_c = max(0, -dy)
            y1_c = min(h, h - dy)
            x0_c = max(0, -dx)
            x1_c = min(w, w - dx)
            y0_r = max(0, dy)
            y1_r = min(h, h + dy)
            x0_r = max(0, dx)
            x1_r = min(w, w + dx)

            sub_m = m_crop[y0_r:y1_r, x0_r:x1_r]
            if int(sub_m.sum()) < 64:
                continue
            diff = np.abs(cand_f[y0_c:y1_c, x0_c:x1_c][sub_m] - ref_crop[y0_r:y1_r, x0_r:x1_r][sub_m])
            mae = float(diff.mean())
            if mae < best[2]:
                best = (dx, dy, mae)
    return best


def dp_seam_vertical(err: np.ndarray, margin: int = 10) -> np.ndarray:
    """Minimum-cost vertical seam strictly inside [margin, W-1-margin] (V5.1/V5.2)."""
    h, w = err.shape
    lo = min(margin, max(0, w // 3))
    hi = max(lo + 1, w - lo)
    sub = err[:, lo:hi].copy()
    sw = sub.shape[1]
    dp = np.zeros_like(sub, dtype=np.float64)
    ptr = np.zeros_like(sub, dtype=np.int32)
    dp[0] = sub[0]
    for y in range(1, h):
        for x in range(sw):
            c_lo = max(0, x - 1)
            c_hi = min(sw, x + 2)
            idx = c_lo + int(np.argmin(dp[y - 1, c_lo:c_hi]))
            dp[y, x] = sub[y, x] + dp[y - 1, idx]
            ptr[y, x] = idx
    seam = np.zeros(h, dtype=np.int32)
    cur = int(np.argmin(dp[-1]))
    seam[-1] = cur + lo
    for y in range(h - 2, -1, -1):
        cur = int(ptr[y + 1, cur])
        seam[y] = cur + lo
    return seam


def dp_seam_horizontal(err: np.ndarray, margin: int = 10) -> np.ndarray:
    """Minimum-cost horizontal seam strictly inside [margin, H-1-margin]."""
    return dp_seam_vertical(err.T, margin=margin)


def scan_straight_line_seams(im_path: Path, segment_len: int = 32, threshold: float = 1.50) -> Dict:
    """
    Forensic Straight-Line Seam Detector (V5.2):
    Computes localized row/col gradient ratio against +/-8px neighbor median baseline
    to catch subtle Seed-Tile Edge Horizon cuts that pass low global MAE!
    """
    arr = np.array(Image.open(im_path).convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]

    row_grad = np.mean(np.abs(arr[1:, :, :] - arr[:-1, :, :]), axis=2)  # (H-1, W)
    col_grad = np.mean(np.abs(arr[:, 1:, :] - arr[:, :-1, :]), axis=2)  # (H, W-1)

    global_row = np.mean(row_grad, axis=1)
    global_col = np.mean(col_grad, axis=0)

    def local_ratio_1d(vals: np.ndarray, win: int = 8) -> np.ndarray:
        out = np.ones_like(vals)
        n = len(vals)
        for i in range(n):
            nb = np.concatenate([vals[max(0, i - win) : i], vals[i + 1 : min(n, i + win + 1)]])
            med = float(np.median(nb)) if len(nb) else 1.0
            out[i] = vals[i] / max(med, 1.5)
        return out

    g_row_ratio = local_ratio_1d(global_row)
    g_col_ratio = local_ratio_1d(global_col)

    flagged_segments = []
    # Check localized horizontal segments
    for y in range(4, h - 5):
        for x0 in range(0, w - segment_len + 1, segment_len // 2):
            seg = float(np.mean(row_grad[y, x0 : x0 + segment_len]))
            nb_rows = [row_grad[yy, x0 : x0 + segment_len] for yy in range(max(0, y - 6), min(h - 1, y + 7)) if yy != y]
            base = float(np.median([np.mean(r) for r in nb_rows]))
            ratio = seg / max(base, 2.0)
            if ratio >= threshold and seg >= 10.0:
                flagged_segments.append({
                    "axis": "horizontal",
                    "pos": int(y + 1),
                    "span": [int(x0), int(x0 + segment_len)],
                    "grad": round(seg, 2),
                    "ratio": round(ratio, 3),
                })

    # Check localized vertical segments
    for x in range(4, w - 5):
        for y0 in range(0, h - segment_len + 1, segment_len // 2):
            seg = float(np.mean(col_grad[y0 : y0 + segment_len, x]))
            nb_cols = [col_grad[y0 : y0 + segment_len, xx] for xx in range(max(0, x - 6), min(w - 1, x + 7)) if xx != x]
            base = float(np.median([np.mean(c) for c in nb_cols]))
            ratio = seg / max(base, 2.0)
            if ratio >= threshold and seg >= 10.0:
                flagged_segments.append({
                    "axis": "vertical",
                    "pos": int(x + 1),
                    "span": [int(y0), int(y0 + segment_len)],
                    "grad": round(seg, 2),
                    "ratio": round(ratio, 3),
                })

    flagged_segments.sort(key=lambda d: -d["ratio"])
    return {
        "image": str(im_path),
        "size": [w, h],
        "global_rows_gt_threshold": [
            {"y": int(i + 1), "ratio": round(float(g_row_ratio[i]), 3)}
            for i in range(len(g_row_ratio))
            if g_row_ratio[i] >= threshold
        ],
        "global_cols_gt_threshold": [
            {"x": int(i + 1), "ratio": round(float(g_col_ratio[i]), 3)}
            for i in range(len(g_col_ratio))
            if g_col_ratio[i] >= threshold
        ],
        "top_localized_segments": flagged_segments[:25],
    }


def cmd_init(args: argparse.Namespace) -> None:
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    guide_im = Image.open(args.guide).convert("RGB")
    w, h = guide_im.size
    hard_mask = np.array(Image.open(args.hard_mask).convert("L")) if args.hard_mask else None

    if args.double_key:
        base_im = make_double_key_guide(guide_im, hard_mask, blur_radius=args.blur)
    else:
        base_im = guide_im

    base_path = out_dir / "base_guide.png"
    base_im.save(base_path)

    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    canvas.save(out_dir / "working_canvas.png")
    Image.new("L", (w, h), 0).save(out_dir / "locked_mask.png")

    plan = {
        "version": "5.2",
        "canvas_size": [w, h],
        "double_key": bool(args.double_key),
        "erode_margin_px": int(args.erode_margin),
        "tiles": build_tile_plan(w, h),
    }
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2))
    print(f"[INIT] Created V5.2 Domino workspace at {out_dir} ({w}x{h}, {len(plan['tiles'])} tiles, erode_margin={args.erode_margin}px)")


def cmd_guide(args: argparse.Namespace) -> None:
    out_dir = Path(args.work).resolve()
    plan = json.loads((out_dir / "plan.json").read_text())
    tile = next((t for t in plan["tiles"] if t["name"] == args.tile), None)
    if not tile:
        sys.exit(f"Unknown tile: {args.tile}")

    base = np.array(Image.open(out_dir / "base_guide.png").convert("RGB"))
    canvas = np.array(Image.open(out_dir / "working_canvas.png").convert("RGB"))
    locked = np.array(Image.open(out_dir / "locked_mask.png").convert("L")) > 127

    ox, oy = tile["ox"], tile["oy"]
    # V5.2 ERODED-MARGIN RULE: erode outer rim of locked_mask before locking into next guide
    # so NB3 never freezes a prior tile's frame-edge cutoff!
    erode_px = args.erode_margin if args.erode_margin is not None else plan.get("erode_margin_px", 12)
    eff_locked = locked.copy()
    if erode_px > 0 and np.any(locked):
        # Fast square erosion via PIL MinFilter
        k = erode_px * 2 + 1
        eff_locked = np.array(
            Image.fromarray((locked.astype(np.uint8) * 255), "L").filter(ImageFilter.MinFilter(size=k))
        ) > 127

    g_crop = base[oy : oy + TILE_H, ox : ox + TILE_W].copy()
    c_crop = canvas[oy : oy + TILE_H, ox : ox + TILE_W]
    m_crop = eff_locked[oy : oy + TILE_H, ox : ox + TILE_W]
    g_crop[m_crop] = c_crop[m_crop]

    tdir = out_dir / tile["name"]
    tdir.mkdir(parents=True, exist_ok=True)
    im256 = Image.fromarray(g_crop, "RGB")
    im256.save(tdir / "guide_256x144.png")
    im256.resize((SCALE_W, SCALE_H), Image.Resampling.NEAREST).save(tdir / "guide_1344x756.png")
    cov = 100.0 * float(m_crop.mean())
    print(f"[GUIDE] {tile['name']} @ ({ox},{oy}) saved -> {tdir / 'guide_1344x756.png'} (locked_anchor={cov:.1f}%, erode={erode_px}px)")


def cmd_commit(args: argparse.Namespace) -> None:
    out_dir = Path(args.work).resolve()
    plan = json.loads((out_dir / "plan.json").read_text())
    tile = next((t for t in plan["tiles"] if t["name"] == args.tile), None)
    if not tile:
        sys.exit(f"Unknown tile: {args.tile}")

    tdir = out_dir / tile["name"]
    tdir.mkdir(parents=True, exist_ok=True)
    extract_method = getattr(args, "extract", "box")
    ext, phase_mad = extract_tile_256x144(Path(args.raw), method=extract_method)
    ext_arr = np.array(ext)

    canvas = np.array(Image.open(out_dir / "working_canvas.png").convert("RGB"))
    locked = np.array(Image.open(out_dir / "locked_mask.png").convert("L")) > 127
    ox, oy = tile["ox"], tile["oy"]

    dx, dy, mae = find_best_shift(ext_arr, canvas, locked, ox, oy, max_shift=args.max_shift)
    # Apply integer shift using edge replication (never zero-fill #000000 black strips)
    aligned = apply_shift_edge_pad(ext_arr, dx, dy)

    # Guard against pure #000000 black
    pb = int(np.sum((aligned[:, :, 0] == 0) & (aligned[:, :, 1] == 0) & (aligned[:, :, 2] == 0)))
    Image.fromarray(ext_arr, "RGB").save(tdir / "extracted_256x144.png")
    Image.fromarray(aligned, "RGB").save(tdir / "aligned_256x144.png")

    # Write non-locked pixels onto working_canvas (DP restitch refines all seams after all tiles commit)
    sub_lock = locked[oy : oy + TILE_H, ox : ox + TILE_W]
    sub_can = canvas[oy : oy + TILE_H, ox : ox + TILE_W]
    new_px = ~sub_lock
    sub_can[new_px] = aligned[new_px]
    canvas[oy : oy + TILE_H, ox : ox + TILE_W] = sub_can
    locked[oy : oy + TILE_H, ox : ox + TILE_W] = True

    Image.fromarray(canvas, "RGB").save(out_dir / "working_canvas.png")
    Image.fromarray((locked.astype(np.uint8) * 255), "L").save(out_dir / "locked_mask.png")

    tile["committed"] = True
    tile["shift"] = [int(dx), int(dy)]
    tile["overlap_mae"] = round(mae, 3)
    tile["pure_black_px"] = pb
    tile["extract"] = extract_method
    if phase_mad is not None:
        tile["phase_mad"] = round(phase_mad, 3)
    (out_dir / "plan.json").write_text(json.dumps(plan, indent=2))
    done_n = sum(1 for t in plan["tiles"] if t["committed"])
    mad_str = f", phase_MAD={phase_mad:.2f}" if phase_mad is not None else ""
    print(f"[COMMIT] {tile['name']} ({done_n}/{len(plan['tiles'])}): shift=({dx:+d},{dy:+d})px, overlap_MAE={mae:.2f}, pure_black={pb}{mad_str}")


def cmd_restitch(args: argparse.Namespace) -> None:
    """V5.1/V5.2 Interior-Constrained Dynamic Programming Seam Restitch across all committed tiles."""
    out_dir = Path(args.work).resolve()
    plan = json.loads((out_dir / "plan.json").read_text())
    w, h = plan["canvas_size"]
    margin = int(args.margin)

    # Group committed tiles by grid (row, col)
    grid: Dict[Tuple[int, int], Dict] = {}
    for t in plan["tiles"]:
        if t.get("committed"):
            grid[(t["row"], t["col"])] = t

    rows = sorted({r for r, _ in grid})
    cols = sorted({c for _, c in grid})

    # 1) Stitch each horizontal row strip left -> right using vertical DP seams
    row_strips: Dict[int, Tuple[int, np.ndarray]] = {}
    v_maes = []
    for r in rows:
        row_tiles = [grid[(r, c)] for c in cols if (r, c) in grid]
        if not row_tiles:
            continue
        oy = row_tiles[0]["oy"]
        strip = np.zeros((TILE_H, w, 3), dtype=np.uint8)
        cur_right = 0
        for idx, t in enumerate(row_tiles):
            ox = t["ox"]
            arr = np.array(Image.open(out_dir / t["name"] / "aligned_256x144.png").convert("RGB"))
            if idx == 0:
                strip[:, ox : ox + TILE_W] = arr
                cur_right = ox + TILE_W
            else:
                ov_w = cur_right - ox
                if ov_w > 4:
                    left_ov = strip[:, ox:cur_right].astype(np.float32)
                    right_ov = arr[:, :ov_w].astype(np.float32)
                    err = np.mean(np.abs(left_ov - right_ov), axis=2)
                    seam = dp_seam_vertical(err, margin=min(margin, max(2, ov_w // 4)))
                    seam_err = float(np.mean([err[y, seam[y]] for y in range(TILE_H)]))
                    v_maes.append(round(seam_err, 2))
                    for y in range(TILE_H):
                        s = seam[y]
                        strip[y, ox + s : ox + TILE_W] = arr[y, s:]
                else:
                    strip[:, ox : ox + TILE_W] = arr
                cur_right = ox + TILE_W
        row_strips[r] = (oy, strip)

    # 2) Stitch horizontal row strips top -> bottom using horizontal DP seams
    final = np.zeros((h, w, 3), dtype=np.uint8)
    h_maes = []
    cur_bot = 0
    for idx, r in enumerate(sorted(row_strips)):
        oy, strip = row_strips[r]
        if idx == 0:
            final[oy : oy + TILE_H, :] = strip
            cur_bot = oy + TILE_H
        else:
            ov_h = cur_bot - oy
            if ov_h > 4:
                top_ov = final[oy:cur_bot, :].astype(np.float32)
                bot_ov = strip[:ov_h, :].astype(np.float32)
                err = np.mean(np.abs(top_ov - bot_ov), axis=2)
                seam = dp_seam_horizontal(err, margin=min(margin, max(2, ov_h // 4)))
                seam_err = float(np.mean([err[seam[x], x] for x in range(w)]))
                h_maes.append(round(seam_err, 2))
                for x in range(w):
                    s = seam[x]
                    final[oy + s : oy + TILE_H, x] = strip[s:, x]
            else:
                final[oy : oy + TILE_H, :] = strip
            cur_bot = oy + TILE_H

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(final, "RGB").save(out_path)
    max_mae = max(v_maes + h_maes) if (v_maes or h_maes) else 0.0
    print(f"[RESTITCH-V52] Saved {out_path} ({w}x{h}) | v_seams={v_maes} | h_seams={h_maes} | max_seam_mae={max_mae:.2f}")


def cmd_scan_seams(args: argparse.Namespace) -> None:
    res = scan_straight_line_seams(Path(args.image), segment_len=args.segment, threshold=args.threshold)
    print(json.dumps(res, indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2))


def cmd_bridge_guide(args: argparse.Namespace) -> None:
    """Build a V5.2 Seam-Bridge guide straddling a detected seam with locked outer frame + 3D core band."""
    master = np.array(Image.open(args.master).convert("RGB"))
    base = np.array(Image.open(args.base_guide).convert("RGB"))
    ox, oy = args.ox, args.oy
    gx0, gy0, gx1, gy1 = [int(v) for v in args.patch_roi.split(",")]

    crop = master[oy : oy + TILE_H, ox : ox + TILE_W].copy()
    base_crop = base[oy : oy + TILE_H, ox : ox + TILE_W]
    crop[gy0:gy1, gx0:gx1] = base_crop[gy0:gy1, gx0:gx1]

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    im256 = Image.fromarray(crop, "RGB")
    im256.save(out_dir / "guide_256x144.png")
    im256.resize((SCALE_W, SCALE_H), Image.Resampling.NEAREST).save(out_dir / "guide_1344x756.png")
    meta = {"ox": ox, "oy": oy, "patch_roi": [gx0, gy0, gx1, gy1]}
    (out_dir / "bridge_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[BRIDGE-GUIDE] Saved {out_dir / 'guide_1344x756.png'} | ox={ox}, oy={oy}, patch_roi={[gx0, gy0, gx1, gy1]}")


def cmd_bridge_apply(args: argparse.Namespace) -> None:
    """Apply a painted V5.2 Seam-Bridge strictly inside its DP-cut interior (zero drift on anchors!)."""
    master = np.array(Image.open(args.master).convert("RGB"))
    meta = json.loads((Path(args.bridge_dir) / "bridge_meta.json").read_text())
    ox, oy = meta["ox"], meta["oy"]
    gx0, gy0, gx1, gy1 = meta["patch_roi"]

    extract_method = getattr(args, "extract", "box")
    cand_im, _ = extract_tile_256x144(Path(args.raw), method=extract_method)
    cand = np.array(cand_im)
    anchor_mask = np.ones((TILE_H, TILE_W), dtype=bool)
    anchor_mask[gy0:gy1, gx0:gx1] = False

    # Check alignment on locked surrounding anchor frame
    full_mask = np.zeros(master.shape[:2], dtype=bool)
    full_mask[oy : oy + TILE_H, ox : ox + TILE_W] = anchor_mask
    dx, dy, mae = find_best_shift(cand, master, full_mask, ox, oy, max_shift=8)

    aligned = apply_shift_edge_pad(cand, dx, dy)

    # Interior-constrained DP splice inside expanded band around patch_roi (pad=8px)
    pad = int(args.dp_pad)
    rx0, ry0 = max(2, gx0 - pad), max(2, gy0 - pad)
    rx1, ry1 = min(TILE_W - 2, gx1 + pad), min(TILE_H - 2, gy1 + pad)
    err = np.mean(np.abs(aligned.astype(np.float32) - master[oy : oy + TILE_H, ox : ox + TILE_W].astype(np.float32)), axis=2)

    top_seam = ry0 + dp_seam_horizontal(err[ry0:gy0, rx0:rx1], margin=1) if gy0 > ry0 + 2 else np.full(rx1 - rx0, gy0)
    bot_seam = gy1 + dp_seam_horizontal(err[gy1:ry1, rx0:rx1], margin=1) if ry1 > gy1 + 2 else np.full(rx1 - rx0, gy1)

    out = master.copy()
    patched_px = 0
    for ix, x in enumerate(range(rx0, rx1)):
        y_top = int(top_seam[ix])
        y_bot = int(bot_seam[ix])
        out[oy + y_top : oy + y_bot, ox + x] = aligned[y_top:y_bot, x]
        patched_px += max(0, y_bot - y_top)

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(out, "RGB").save(out_path)
    print(f"[BRIDGE-APPLY] Saved {out_path} | shift=({dx:+d},{dy:+d})px | anchor_MAE={mae:.2f} | patched_px={patched_px}")


def cmd_lock_master(args: argparse.Namespace) -> None:
    p = Path(args.master).resolve()
    digest = sha256_file(p)
    if args.chmod_readonly:
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    meta = {"file": p.name, "sha256": digest, "readonly": bool(args.chmod_readonly)}
    Path(args.out_json).write_text(json.dumps(meta, indent=2))
    print(f"[LOCK-MASTER] {p.name} SHA-256={digest} (readonly={args.chmod_readonly})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Pixel Barista V5.2/V6.0 Isometric Domino & Seam-Bridge CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize V5.2 Domino workspace from logical 2:1 color guide")
    p_init.add_argument("--guide", required=True)
    p_init.add_argument("--out", required=True)
    p_init.add_argument("--hard-mask", default=None, help="Optional binary mask keeping hard structures sharp")
    p_init.add_argument("--double-key", action="store_true", help="Enable Double-Key soft broken-3D preprocessing")
    p_init.add_argument("--blur", type=float, default=2.2)
    p_init.add_argument("--erode-margin", type=int, default=12, help="V5.2 outer border erosion px (default 12)")

    p_g = sub.add_parser("guide", help="Generate 5.25x Point guide for a tile")
    p_g.add_argument("--work", required=True)
    p_g.add_argument("--tile", required=True)
    p_g.add_argument("--erode-margin", type=int, default=None)

    p_c = sub.add_parser("commit", help="Extract, +0,+0 align, and commit a painted 16:9 tile")
    p_c.add_argument("--work", required=True)
    p_c.add_argument("--tile", required=True)
    p_c.add_argument("--raw", required=True)
    p_c.add_argument("--max-shift", type=int, default=3, help="Max integer alignment shift px (default 3 per V6.2)")
    p_c.add_argument("--extract", choices=["box", "median"], default="median", help="Extraction filter: phase-locked 3x3 median (default, safe for JPEG & PNG) or box")

    p_r = sub.add_parser("restitch", help="Run V5.1/V5.2 interior-constrained DP seam restitch")
    p_r.add_argument("--work", required=True)
    p_r.add_argument("--out", required=True)
    p_r.add_argument("--margin", type=int, default=12)

    p_s = sub.add_parser("scan-seams", help="Forensic localized straight-line tile seam scanner")
    p_s.add_argument("--image", required=True)
    p_s.add_argument("--segment", type=int, default=32)
    p_s.add_argument("--threshold", type=float, default=1.50)
    p_s.add_argument("--out-json", default=None)

    p_bg = sub.add_parser("bridge-guide", help="Create V5.2 Seam-Bridge guide straddling a seam")
    p_bg.add_argument("--master", required=True)
    p_bg.add_argument("--base-guide", required=True)
    p_bg.add_argument("--ox", type=int, required=True)
    p_bg.add_argument("--oy", type=int, required=True)
    p_bg.add_argument("--patch-roi", required=True, help="x0,y0,x1,y1 inside 256x144 tile")
    p_bg.add_argument("--out-dir", required=True)

    p_ba = sub.add_parser("bridge-apply", help="Splice painted Seam-Bridge cleanly into master")
    p_ba.add_argument("--master", required=True)
    p_ba.add_argument("--bridge-dir", required=True)
    p_ba.add_argument("--raw", required=True)
    p_ba.add_argument("--out", required=True)
    p_ba.add_argument("--dp-pad", type=int, default=8)
    p_ba.add_argument("--extract", choices=["box", "median"], default="median", help="Extraction filter: phase-locked 3x3 median (default, safe for JPEG & PNG) or box")

    p_lm = sub.add_parser("lock-master", help="Record SHA-256 and optionally chmod 444 read-only master")
    p_lm.add_argument("--master", required=True)
    p_lm.add_argument("--out-json", required=True)
    p_lm.add_argument("--chmod-readonly", action="store_true")

    args = ap.parse_args()
    {
        "init": cmd_init,
        "guide": cmd_guide,
        "commit": cmd_commit,
        "restitch": cmd_restitch,
        "scan-seams": cmd_scan_seams,
        "bridge-guide": cmd_bridge_guide,
        "bridge-apply": cmd_bridge_apply,
        "lock-master": cmd_lock_master,
    }[args.cmd](args)


if __name__ == "__main__":
    main()
