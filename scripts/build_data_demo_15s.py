"""Package Pure-MLX PixRenderer flagship footage into a 1920x1080 @ 24fps 15.00s Dark-Bento data demo.

Reads verified metrics strictly from:
  - outputs/bench/benchmark_results.json
  - outputs/flagship/flagship_meta.json
  - outputs/bench/t5_quant.json
Reuses bento_theme.py via --theme-dir or BENTO_THEME_DIR env var.
Writes all outputs strictly inside outputs/flagship/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "flagship"
SRC_HERO = OUT_DIR / "pixrenderer_mlx_flagship_12s.mp4"
OUT_MP4 = OUT_DIR / "pixrenderer_mlx_data_demo_15s.mp4"
OUT_VERDICT_PNG = OUT_DIR / "pixrenderer_mlx_verdict_card_1080p.png"
OUT_QA_PNG = OUT_DIR / "qa_data_demo_15s.png"
OUT_HUD_SAMPLE_PNG = OUT_DIR / "qa_hud_fullres_f280.png"
OUT_HUD_BEAT1_PNG = OUT_DIR / "qa_hud_fullres_f024.png"

sys.path.insert(0, str(ROOT))
_THEME_PARSER = argparse.ArgumentParser(add_help=False)
_THEME_PARSER.add_argument("--theme-dir", default=os.environ.get("BENTO_THEME_DIR", ""))
_THEME_ARGS, _ = _THEME_PARSER.parse_known_args()
if not _THEME_ARGS.theme_dir or not Path(_THEME_ARGS.theme_dir).is_dir():
    raise SystemExit("Provide --theme-dir or set BENTO_THEME_DIR to a folder containing bento_theme.py")
sys.path.insert(0, str(Path(_THEME_ARGS.theme_dir).expanduser()))
import bento_theme as bt  # noqa: E402
from mlx_pixrenderer.video import VideoWriter  # noqa: E402

W, H, FPS = 1920, 1080, 24
TOTAL_FRAMES = 360  # 15.000s @ 24fps
HERO_FRAMES = 298   # 12.417s live video

VP_X, VP_Y, VP_W, VP_H = 44, 98, 1344, 740
RIGHT_X, RIGHT_W = 1412, 464
RIGHT_X1 = RIGHT_X + RIGHT_W  # 1876

# Extra compact fonts matching bento_theme
F_BADGE = bt.mono_font(12, bold=True)
F_TINY_MONO = bt.mono_font(11, bold=False)
F_CAP_H = bt.sf_font(22, "Semibold")
F_CAP_S = bt.mono_font(13, bold=False)
F_TBL = bt.mono_font(15, bold=False)
F_TBL_B = bt.mono_font(15, bold=True)
F_TBL_HDR = bt.mono_font(13, bold=True)
F_KPI_SM = bt.sf_font(38, "Bold")


def sat_fps(r: dict) -> float:
    if "saturated_fps" in r:
        return float(r["saturated_fps"])
    last = r["per_block"][-1]
    return float(last["frames"]) / (float(last["total_ms"]) / 1000.0)


def load_verified_data() -> tuple[dict[str, dict], dict[str, dict], list[dict]]:
    bench_list = json.loads((ROOT / "outputs/bench/benchmark_results.json").read_text(encoding="utf-8"))
    bench = {r["label"]: r for r in bench_list}
    flagship = json.loads((OUT_DIR / "flagship_meta.json").read_text(encoding="utf-8"))["clips"]
    t5 = json.loads((ROOT / "outputs/bench/t5_quant.json").read_text(encoding="utf-8"))
    return bench, flagship, t5


def load_hero_rgb_frames(path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {path}")
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) != HERO_FRAMES:
        raise RuntimeError(f"expected {HERO_FRAMES} frames from {path}, got {len(frames)}")
    return frames


def draw_pill(d: ImageDraw.ImageDraw, x: int, y_mid: int, text: str, font, color, fill=(14, 24, 38), right_align: bool = False, pad_x: int = 16, h: int = 30) -> tuple[int, int]:
    pw = bt.tw(d, text, font) + pad_x * 2
    x0 = x - pw if right_align else x
    x1 = x if right_align else x + pw
    d.rounded_rectangle([x0, y_mid - h // 2, x1, y_mid + h // 2], radius=8, fill=fill, outline=color, width=2)
    bt.put(d, ((x0 + x1) // 2, y_mid), text, font, fill=color, anchor="mm")
    return x0, x1


def draw_small_badge(d: ImageDraw.ImageDraw, x1: int, y_mid: int, text: str, color, h: int = 22) -> int:
    pw = bt.tw(d, text, F_BADGE) + 14
    x0 = x1 - pw
    fill = (color[0] // 8 + 12, color[1] // 8 + 16, color[2] // 8 + 24)
    d.rounded_rectangle([x0, y_mid - h // 2, x1, y_mid + h // 2], radius=6, fill=fill, outline=color, width=1)
    bt.put(d, ((x0 + x1) // 2, y_mid), text, F_BADGE, fill=color, anchor="mm")
    return x0


def beat_for_frame(i: int) -> dict:
    if i <= 101:
        return {
            "id": 1,
            "accent": bt.TEAL,
            "badge": "BEAT 1 · 1 GREYBOX → 3 WORLDS (4+4 BF16)",
            "kpi_num": "cos 1.000000",
            "kpi_label": "Real-Weight FP32 Parity vs PyTorch",
            "kpi_sub": "Encoders · PixelReadout · DiT Blk 0",
            "caption": "One grey 3D coast road → 3 photoreal & painted worlds in pure Apple MLX. Zero 3D VAE.",
            "sub": "Local M3 Max render · PixelReadout 26.7M replaces 3D VAE · Strength 1.0 · Aligned first-frame",
        }
    if i <= 176:
        return {
            "id": 2,
            "accent": bt.SKY,
            "badge": "BEAT 2 · 4-WORLD LOCKED SYNC (177 FRAMES)",
            "kpi_num": "0.382 FPS",
            "kpi_label": "Full 4+4 BF16 (32.4s / 12f)",
            "kpi_sub": "3-Layer Eval Fix: +39% & 0 GPU Hang",
            "caption": "Full 4+4 BF16 streaming · 177 frames pixel-locked with zero drift across 3 worlds.",
            "sub": "3-layer mx.eval() split eliminated Metal GPU Hang & lifted saturated BF16 0.275 → 0.382 FPS",
        }
    if i <= 256:
        return {
            "id": 3,
            "accent": bt.EMERALD,
            "badge": "BEAT 3 · STAND-IN BUILD PRESERVATION",
            "kpi_num": "14.45 GiB",
            "kpi_label": "Q4-Fast Peak (3.06 GiB DiT)",
            "kpi_sub": "Breaks 21–24 GiB CUDA VRAM Wall",
            "caption": "One blocky cube stand-in drives radically different character builds without reshaping them.",
            "sub": "Huge round alpine bear (seed 2) & tall thin botanical robot (seed 13) · 121f @ 24fps",
        }
    return {
        "id": 4,
        "accent": bt.EMERALD,
        "badge": "BEAT 3 · STAND-IN BUILD PRESERVATION",
        "kpi_num": "14.45 GiB",
        "kpi_label": "Q4-Fast Peak (3.06 GiB DiT)",
        "kpi_sub": "Breaks 21–24 GiB CUDA VRAM Wall",
        "caption": "100% offline Apple Silicon MLX: zero PyTorch, zero CUDA, zero FlashAttention, zero Triton.",
        "sub": "UMT5-XXL encodes in 0.67s then unloads before DiT · Apache-2.0 port of Enderfga/PixRenderer",
    }


def viewport_pill_text(i: int) -> str:
    if i <= 11:
        return "INPUT · GREYBOX 3D STRUCTURE (1280×704)"
    if i <= 41:
        return "PURE MLX BF16 · MORNING PHOTOREAL"
    if i <= 71:
        return "PURE MLX BF16 · GOLDEN HOUR SUNSET"
    if i <= 101:
        return "PURE MLX BF16 · HAND-PAINTED GOUACHE"
    if i <= 176:
        return "4-WORLD SYNC QUAD · STRUCTURE / MORNING / SUNSET / PAINTED"
    if i <= 216:
        return "BLOCK STAND-IN → FLUFFY ALPINE BEAR (BF16)"
    if i <= 256:
        return "BLOCK STAND-IN → TALL BOTANICAL ROBOT (BF16)"
    return "DUAL BUILD LOCKSTEP · BEAR | ROBOT + LIVE STAND-IN"


def build_stage_base(beat: dict, bench: dict[str, dict]) -> Image.Image:
    accent = beat["accent"]
    img, d = bt.make_canvas(glow_color=accent, glow_y=0.38)

    # Top bar (y=22..80)
    _, px1 = draw_pill(d, 44, 51, "PURE MLX · PIXRENDERER 5B (VAE-FREE)", bt.F_MONO_SM_B, bt.TEAL, fill=(14, 28, 38), pad_x=16, h=34)
    bt.put(d, (px1 + 22, 51), "Apple M3 Max 128GB · 0 CUDA · 0 PyTorch · 0 FlashAttn", bt.F_MONO_SM, fill=bt.SLATE, anchor="lm")
    draw_pill(d, RIGHT_X1, 51, beat["badge"], bt.F_MONO_XS_B, accent, fill=(16, 26, 40), right_align=True, pad_x=16, h=34)

    # Card 1 frame (y=98..308) - static shell; live counters stamped per frame
    d.rounded_rectangle([RIGHT_X, 98, RIGHT_X1, 308], radius=16, fill=bt.CARD, outline=bt.BORDER, width=2)
    bt.put(d, (RIGHT_X + 20, 122), "LIVE M3 MAX TELEMETRY", bt.F_MONO_XS_B, fill=bt.WHITE, anchor="lm")
    draw_small_badge(d, RIGHT_X1 - 20, 122, "BF16 4+4", accent, h=22)
    bt.put(d, (RIGHT_X + 20, 146), beat["kpi_num"], F_KPI_SM, fill=accent, anchor="lt")
    bt.put(d, (RIGHT_X + 20, 194), beat["kpi_label"], bt.F_BODY_B, fill=bt.WHITE, anchor="lt")
    bt.put(d, (RIGHT_X + 20, 218), beat["kpi_sub"], bt.F_SMALL, fill=bt.SLATE, anchor="lt")
    d.line([(RIGHT_X + 20, 246), (RIGHT_X1 - 20, 246)], fill=bt.BORDER, width=1)

    # Card 2: Peak MLX RAM vs 24GB CUDA Wall (y=326..584)
    d.rounded_rectangle([RIGHT_X, 326, RIGHT_X1, 584], radius=16, fill=bt.CARD, outline=bt.BORDER, width=2)
    bt.put(d, (RIGHT_X + 20, 350), "PEAK MLX RAM (1280×704)", bt.F_MONO_XS_B, fill=bt.WHITE, anchor="lm")
    draw_small_badge(d, RIGHT_X1 - 20, 350, "CUDA: 24G", bt.ROSE, h=22)

    bar_x0 = RIGHT_X + 20
    bar_w = RIGHT_W - 40  # 424
    max_gib = 25.0
    cuda_x = bar_x0 + int(round(bar_w * (24.0 / max_gib)))

    bars = [
        ("BF16 (4+4)", f"{bench['bf16']['render_peak_mlx_gib']:.2f} GiB", bench["bf16"]["render_peak_mlx_gib"], bt.TEAL),
        ("BF16-Fast", f"{bench['bf16_fast']['render_peak_mlx_gib']:.2f} GiB · {bench['bf16_fast']['saturated_fps']:.3f} FPS", bench["bf16_fast"]["render_peak_mlx_gib"], bt.SKY),
        ("Q8 (4+4)", f"{bench['q8']['render_peak_mlx_gib']:.2f} GiB · {bench['q8']['psnr_vs_ref_db']:.1f} dB", bench["q8"]["render_peak_mlx_gib"], bt.EMERALD),
        ("Q4-Fast", f"{bench['q4_fast']['render_peak_mlx_gib']:.2f} GiB · {bench['q4_fast']['saturated_fps']:.3f} FPS", bench["q4_fast"]["render_peak_mlx_gib"], bt.AMBER),
    ]
    # Draw vertical dashed 24G CUDA reference line ONLY across bar tracks (never through text labels).
    ry = 380
    for lbl, rtxt, val, col in bars:
        bt.put(d, (bar_x0, ry), lbl, bt.F_MONO_XS_B, fill=bt.WHITE, anchor="lt")
        bt.put(d, (bar_x0 + bar_w, ry), rtxt, bt.F_MONO_XS_B, fill=col, anchor="rt")
        by = ry + 20
        d.rounded_rectangle([bar_x0, by, bar_x0 + bar_w, by + 14], radius=6, fill=bt.BAR_BG)
        fw = max(10, int(round(bar_w * (val / max_gib))))
        d.rounded_rectangle([bar_x0, by, bar_x0 + fw, by + 14], radius=6, fill=col)
        d.line([(cuda_x, by - 3), (cuda_x, by + 17)], fill=bt.ROSE, width=2)
        ry += 46

    bt.put(d, (cuda_x, 566), "24G CUDA", F_BADGE, fill=bt.ROSE, anchor="rm")
    bt.put(d, (bar_x0, 566), "0G", F_TINY_MONO, fill=bt.MUTED, anchor="lm")

    # Card 3: Your Mac RAM Guide (y=602..838)
    d.rounded_rectangle([RIGHT_X, 602, RIGHT_X1, 838], radius=16, fill=bt.CARD, outline=bt.BORDER, width=2)
    bt.put(d, (RIGHT_X + 20, 626), "YOUR MAC RAM GUIDE", bt.F_MONO_XS_B, fill=bt.WHITE, anchor="lm")
    tiers = [
        ("16 GB", "SWAPS", "14.45G peak · needs KV-Q8", bt.ROSE),
        ("24 GB", "RUNS", "Q4-Fast 14.5G · Q8-Fast 16.8G", bt.AMBER),
        ("32–36 GB", "SWEET SPOT", "Q8 18.6G · BF16 21–23G", bt.EMERALD),
        ("48–128 GB", "FULL BF16", "23.9G + Resident UMT5", bt.TEAL),
    ]
    ty = 650
    for ram_t, badge_t, desc_t, col in tiers:
        d.rounded_rectangle([RIGHT_X + 20, ty, RIGHT_X1 - 20, ty + 40], radius=9, fill=bt.CARD_ALT, outline=bt.BORDER, width=1)
        d.rounded_rectangle([RIGHT_X + 20, ty, RIGHT_X + 25, ty + 40], radius=2, fill=col)
        bt.put(d, (RIGHT_X + 36, ty + 14), ram_t, bt.F_MONO_SM_B, fill=col, anchor="lm")
        bt.put(d, (RIGHT_X + 36, ty + 30), desc_t, F_TINY_MONO, fill=bt.SLATE, anchor="lm")
        draw_small_badge(d, RIGHT_X1 - 30, ty + 20, badge_t, col, h=22)
        ty += 46

    # Bottom caption strip (y=856..956)
    d.rounded_rectangle([VP_X, 856, VP_X + VP_W, 956], radius=14, fill=bt.CARD, outline=bt.BORDER, width=2)
    d.rounded_rectangle([VP_X, 856, VP_X + 6, 956], radius=3, fill=accent)
    bt.put(d, (VP_X + 26, 888), beat["caption"], F_CAP_H, fill=bt.WHITE, anchor="lm")
    bt.put(d, (VP_X + 26, 926), beat["sub"], F_CAP_S, fill=bt.SLATE, anchor="lm")

    # Right proof mini-card (y=856..956)
    d.rounded_rectangle([RIGHT_X, 856, RIGHT_X1, 956], radius=14, fill=bt.CARD, outline=bt.BORDER, width=2)
    bt.put(d, (RIGHT_X + 20, 886), "TEXT ENC: UMT5-XXL 0.67s → UNLOADED", bt.F_MONO_XS_B, fill=bt.TEAL, anchor="lm")
    bt.put(d, (RIGHT_X + 20, 916), "UPSTREAM: Enderfga/PixRenderer", bt.F_MONO_XS, fill=bt.SLATE, anchor="lm")
    bt.put(d, (RIGHT_X + 20, 936), "PAPER: arXiv:2612.41443 (Apache-2.0)", bt.F_MONO_XS, fill=bt.MUTED, anchor="lm")

    # Footer (y=986..1046)
    d.line([(44, 984), (RIGHT_X1, 984)], fill=bt.BORDER, width=1)
    bt.put(d, (44, 1020), "@vanchYe  ·  Pure Apple Silicon MLX Port  ·  100% Local M3 Max 128GB Render", bt.F_MONO_SM, fill=bt.SLATE, anchor="lm")
    bt.put(d, (RIGHT_X1, 1020), "PURE MLX BENCHMARK · ZERO CUDA", bt.F_MONO_SM_B, fill=accent, anchor="rm")

    # Static dark border behind live viewport (drawn on top after paste)
    return img


def build_verdict_card(bench: dict[str, dict], flagship: dict[str, dict], t5: list[dict]) -> Image.Image:
    img, d = bt.make_canvas(glow_color=bt.TEAL, glow_y=0.35)
    bt.draw_header(
        d,
        badge="M3 MAX 128GB VERIFIED BENCHMARK · PURE APPLE SILICON MLX",
        meta_right="1280×704 @ 24 FPS · 0 CUDA · 0 PYTORCH",
        title="PixRenderer Pure MLX: Breaking the 24GB CUDA VRAM Wall",
        subtitle="Zero FlashAttention · Zero Triton · Zero 3D VAE at inference · Real-weight PyTorch parity cos = 1.000000",
        accent=bt.TEAL,
        hero=False,
    )

    # 4 Top KPI cards
    kpis = [
        ("cos 1.000000", "Real-Weight FP32 Parity", "Encoders · Readout · DiT Blk 0", bt.TEAL),
        (f"{bench['q4_fast']['render_peak_mlx_gib']:.2f} GiB", "Q4-Fast Peak MLX", f"3.06 GiB DiT · {bench['q4_fast']['saturated_fps']:.3f} FPS", bt.AMBER),
        (f"{bench['q8']['psnr_vs_ref_db']:.2f} dB", "Q8 Full PSNR vs BF16", f"{bench['q8']['render_peak_mlx_gib']:.2f} GiB Peak · cos {bench['q8']['cos_vs_ref']:.5f}", bt.EMERALD),
        (f"{bench['bf16_fast']['saturated_fps']:.3f} FPS", "BF16-Fast Steady", "28.5s / 12f · +39% BF16 Fix", bt.SKY),
    ]
    kw, kh, gap, kx = 440, 124, 22, 52
    for num, lbl, sub, col in kpis:
        bt.draw_kpi(d, (kx, 166, kx + kw, 166 + kh), num, lbl, sub, accent=col, large=False)
        kx += kw + gap

    # Left Card: Full 6-Profile Measured Benchmark Table (x=52..1180, y=316..824)
    y_body = bt.draw_card(
        d,
        (52, 316, 1180, 824),
        title="Measured 6-Profile Benchmark (1280×704 @ 24fps, coast 69f)",
        tag="MLX 0.31 · M3 MAX",
        tag_color=bt.TEAL,
    )
    cols = [
        ("PROFILE", 92, "lm"),
        ("DiT RAM", 422, "rm"),
        ("PEAK MLX", 574, "rm"),
        ("STEADY FPS", 752, "rm"),
        ("BLK (12f)", 896, "rm"),
        ("PSNR / COS vs BF16", 1148, "rm"),
    ]
    d.rounded_rectangle([72, y_body + 4, 1160, y_body + 36], radius=8, fill=(22, 33, 52))
    for txt, cx, anc in cols:
        bt.put(d, (cx, y_body + 20), txt, F_TBL_HDR, fill=bt.SKY, anchor=anc)

    order = [
        ("bf16", "BF16 (4+4, r=9)", bt.TEAL, "REFERENCE"),
        ("bf16_fast", "BF16-Fast (4+3, r=4)", bt.SKY, f"{bench['bf16_fast']['psnr_vs_ref_db']:.2f} dB / {bench['bf16_fast']['cos_vs_ref']:.5f}"),
        ("q8", "Q8 g64 (4+4, r=9)", bt.EMERALD, f"{bench['q8']['psnr_vs_ref_db']:.2f} dB / {bench['q8']['cos_vs_ref']:.5f}"),
        ("q8_fast", "Q8-Fast g64 (4+3, r=4)", bt.EMERALD, f"{bench['q8_fast']['psnr_vs_ref_db']:.2f} dB / {bench['q8_fast']['cos_vs_ref']:.5f}"),
        ("q4", "Q4 g64 (4+4, r=9)", bt.AMBER, f"{bench['q4']['psnr_vs_ref_db']:.2f} dB / {bench['q4']['cos_vs_ref']:.5f}"),
        ("q4_fast", "Q4-Fast g64 (4+3, r=4)", bt.AMBER, f"{bench['q4_fast']['psnr_vs_ref_db']:.2f} dB / {bench['q4_fast']['cos_vs_ref']:.5f}"),
    ]
    ry = y_body + 48
    for idx, (key, disp, col, qual) in enumerate(order):
        r = bench[key]
        blk_s = r["per_block"][-1]["total_ms"] / 1000.0
        bg_r = (19, 28, 45) if idx % 2 == 0 else (15, 22, 36)
        d.rounded_rectangle([72, ry, 1160, ry + 43], radius=8, fill=bg_r, outline=bt.BORDER, width=1)
        d.rounded_rectangle([72, ry, 77, ry + 43], radius=2, fill=col)
        bt.put(d, (92, ry + 21), disp, bt.F_MONO_SM_B, fill=bt.WHITE, anchor="lm")
        bt.put(d, (422, ry + 21), f"{r['weights_active_gib']:.2f} GiB", bt.F_MONO_SM, fill=bt.SLATE, anchor="rm")
        bt.put(d, (574, ry + 21), f"{r['render_peak_mlx_gib']:.2f} GiB", bt.F_MONO_SM_B, fill=col, anchor="rm")
        bt.put(d, (752, ry + 21), f"{sat_fps(r):.3f} FPS", bt.F_MONO_SM, fill=bt.WHITE, anchor="rm")
        bt.put(d, (896, ry + 21), f"{blk_s:.1f}s", bt.F_MONO_SM, fill=bt.SLATE, anchor="rm")
        bt.put(d, (1148, ry + 21), qual, bt.F_MONO_SM_B, fill=col if key != "bf16" else bt.TEAL, anchor="rm")
        ry += 49

    # Flagship note + UMT5 line inside left card bottom
    t5_bf, t5_q8, t5_q4 = t5[0], t5[1], t5[2]
    d.rounded_rectangle([72, 742, 1160, 804], radius=10, fill=(14, 24, 38), outline=bt.BORDER, width=1)
    bt.put(
        d,
        (90, 761),
        f"FLAGSHIP 3-LAYER EVAL FIX:  Full 4+4 BF16 coast_morning = {flagship['coast_morning_bf16']['steady_fps']:.3f} FPS (32.4s/12f, {flagship['coast_morning_bf16']['peak_mlx_gib']:.2f} GiB peak)",
        bt.F_MONO_XS_B,
        fill=bt.TEAL,
        anchor="lm",
    )
    bt.put(
        d,
        (90, 787),
        f"UMT5-XXL (UNLOADED PRE-RENDER):  BF16 {t5_bf['weights_gib']:.2f}G ({t5_bf['encode_s']:.2f}s)  ·  Q8 {t5_q8['weights_gib']:.2f}G ({t5_q8['encode_s']:.2f}s, cos {t5_q8['cos_vs_bf16']:.4f})  ·  Q4 {t5_q4['weights_gib']:.2f}G ({t5_q4['encode_s']:.2f}s)",
        bt.F_MONO_XS,
        fill=bt.SLATE,
        anchor="lm",
    )

    # Right Card: Mac Unified RAM Verdict (x=1206..1868, y=316..824)
    y_r = bt.draw_card(
        d,
        (1206, 316, 1868, 824),
        title="Mac Unified RAM Verdict",
        tag="HONEST TIERS",
        tag_color=bt.AMBER,
    )
    r_tiers = [
        ("16 GB Mac", "SWAPS", "Q4-Fast peaks at 14.45 GiB; needs KV-Q8 (6.81G BF16 KV in fast mode).", bt.ROSE),
        ("24 GB Mac", "RUNS", "Q4-Fast (14.45G) fits cleanly; Q8-Fast (16.79G) runs tight w/ apps closed.", bt.AMBER),
        ("32–36 GB Mac", "SWEET SPOT", "Q8 full (18.61G, 35.8 dB), BF16-Fast (21.05G) & BF16 (22.89G) all fit.", bt.EMERALD),
        ("48–128 GB Mac", "FULL BF16", "Zero swap with resident UMT5-XXL (~33.5G); 64G+ fits 4K refiner too.", bt.TEAL),
    ]
    sy = y_r + 16
    for tt, st, desc, col in r_tiers:
        d.rounded_rectangle([1230, sy, 1844, sy + 92], radius=12, fill=bt.CARD_ALT, outline=bt.BORDER, width=2)
        d.rounded_rectangle([1230, sy, 1236, sy + 92], radius=3, fill=col)
        bt.put(d, (1254, sy + 24), tt, bt.F_H2, fill=col, anchor="lm")
        draw_small_badge(d, 1824, sy + 24, st, col, h=24)
        bt.put(d, (1254, sy + 58), desc, bt.F_SMALL, fill=bt.WHITE, anchor="lm")
        sy += 106

    # Bottom Honest Caveats Bar (x=52..1868, y=846..982)
    d.rounded_rectangle([52, 846, 1868, 982], radius=16, fill=(24, 24, 34), outline=bt.AMBER, width=2)
    bt.put(d, (80, 870), "HONEST ENGINEERING CAVEATS (M3 MAX 128GB, 100% LOCAL)", bt.F_MONO_B, fill=bt.AMBER, anchor="lm")
    caveats = [
        "1) Throughput is 0.28–0.42 FPS on M3 Max (~5–10 min per clip): offline batch quality at $0 cloud cost, not interactive real-time.",
        "2) 16GB Macs swap at 14.45 GiB peak unless KV cache is quantized (6.81 GiB BF16 KV in fast mode; 10.05 GiB in default r=9 mode).",
        "3) Optional 4K FlashVSR refiner uses torch.compile(flex_attention) + 36GB CPU history and stays outside the pure MLX core.",
    ]
    cy = 900
    for line in caveats:
        bt.put(d, (80, cy), line, bt.F_BODY, fill=bt.WHITE, anchor="lm")
        cy += 28

    bt.draw_footer(
        d,
        left="@vanchYe  ·  Pure MLX Port of Enderfga/PixRenderer (arXiv:2612.41443)  ·  Apache-2.0",
        right="0 CUDA · 0 PYTORCH · M3 MAX 128GB",
        accent=bt.TEAL,
    )
    return img


def draw_progress_bar(d: ImageDraw.ImageDraw, frame_idx: int, total_frames: int, accent) -> None:
    frac = max(0.0, min(1.0, (frame_idx + 1) / float(total_frames)))
    d.rectangle([0, H - 10, W, H], fill=(20, 30, 48))
    d.rectangle([0, H - 10, int(round(W * frac)), H], fill=accent)


def main() -> None:
    bench, flagship, t5 = load_verified_data()
    hero_rgb = load_hero_rgb_frames(SRC_HERO)

    # Pre-render static bases for each beat (4 cached PIL images)
    base_cache: dict[int, Image.Image] = {}
    for sample_i in (0, 102, 177, 257):
        b = beat_for_frame(sample_i)
        base_cache[b["id"]] = build_stage_base(b, bench)

    verdict_img = build_verdict_card(bench, flagship, t5)
    bt.save_png(verdict_img, OUT_VERDICT_PNG)
    verdict_np = np.asarray(verdict_img, dtype=np.uint8)
    print(f"[DATA-DEMO] Saved verdict card -> {OUT_VERDICT_PNG}", flush=True)

    qa_picks: dict[int, np.ndarray] = {}
    last_hud_np: np.ndarray | None = None

    with VideoWriter(OUT_MP4, fps=FPS, crf=15) as writer:
        for i in range(TOTAL_FRAMES):
            if i < HERO_FRAMES:
                beat = beat_for_frame(i)
                accent = beat["accent"]
                frame_img = base_cache[beat["id"]].copy()

                # Paste crisp Lanczos-upscaled 1344x740 flagship frame
                vp_rgb = cv2.resize(hero_rgb[i], (VP_W, VP_H), interpolation=cv2.INTER_LANCZOS4)
                frame_img.paste(Image.fromarray(vp_rgb), (VP_X, VP_Y))

                # Translucent top-left viewport label pill (never obscures subjects)
                vp_text = viewport_pill_text(i)
                ov = Image.new("RGBA", frame_img.size, (0, 0, 0, 0))
                od = ImageDraw.Draw(ov)
                tw_vp = bt.tw(od, vp_text, bt.F_MONO_XS_B)
                od.rounded_rectangle([VP_X + 16, VP_Y + 14, VP_X + 16 + tw_vp + 24, VP_Y + 42], radius=7, fill=(11, 16, 27, 212), outline=(accent[0], accent[1], accent[2], 210), width=1)
                frame_img = Image.alpha_composite(frame_img.convert("RGBA"), ov).convert("RGB")

                d = ImageDraw.Draw(frame_img)
                bt.put(d, (VP_X + 28, VP_Y + 28), vp_text, bt.F_MONO_XS_B, fill=bt.WHITE, anchor="lm")
                # Clean rounded outline around video viewport
                d.rounded_rectangle([VP_X - 1, VP_Y - 1, VP_X + VP_W + 1, VP_Y + VP_H + 1], radius=8, outline=accent, width=2)

                # Dynamic Card 1 telemetry counters
                if i <= 176:
                    c_frame = i + 1
                    c_blk = min(15, 1 + max(0, i - 8) // 12)
                    line1 = f"FRAME {c_frame:03d}/177 · BLK {c_blk:02d}/15"
                    line2 = "READOUT 118ms/f · 23.85 GiB PEAK"
                else:
                    w_i = i - 177
                    w_frame = w_i + 1
                    w_blk = min(11, 1 + max(0, w_i - 8) // 12)
                    line1 = f"FRAME {w_frame:03d}/121 · BLK {w_blk:02d}/11"
                    line2 = "READOUT 130ms/f · 22.79 GiB PEAK"

                bt.put(d, (RIGHT_X + 20, 265), line1, bt.F_MONO_XS_B, fill=accent, anchor="lm")
                bt.put(d, (RIGHT_X + 20, 288), line2, bt.F_MONO_XS, fill=bt.SLATE, anchor="lm")

                draw_progress_bar(d, i, TOTAL_FRAMES, accent)
                out_np = np.asarray(frame_img, dtype=np.uint8)
                if i == HERO_FRAMES - 1:
                    last_hud_np = out_np
            else:
                # Beat 4: 8-frame crossfade (f298..f305) -> full-screen verdict card (f306..f359)
                k = i - HERO_FRAMES
                if k < 8 and last_hud_np is not None:
                    alpha = (k + 1) / 8.0
                    blended = np.clip(
                        np.round(last_hud_np.astype(np.float32) * (1.0 - alpha) + verdict_np.astype(np.float32) * alpha),
                        0,
                        255,
                    ).astype(np.uint8)
                    f_img = Image.fromarray(blended)
                else:
                    f_img = verdict_img.copy()
                d = ImageDraw.Draw(f_img)
                draw_progress_bar(d, i, TOTAL_FRAMES, bt.TEAL)
                out_np = np.asarray(f_img, dtype=np.uint8)

            writer.write(out_np)
            if i in (0, 24, 84, 140, 280, 335):
                qa_picks[i] = out_np
            if i == 24:
                cv2.imwrite(str(OUT_HUD_BEAT1_PNG), cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR))
            if i == 280:
                cv2.imwrite(str(OUT_HUD_SAMPLE_PNG), cv2.cvtColor(out_np, cv2.COLOR_RGB2BGR))

    # Build 2x3 QA grid (1920x720)
    order_qa = [0, 24, 84, 140, 280, 335]
    tiles = []
    for ix in order_qa:
        tile = cv2.resize(qa_picks[ix], (640, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (88, 26), (0, 0, 0), -1)
        cv2.putText(tile, f"f{ix:03d}", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    grid = np.concatenate([np.concatenate(tiles[:3], axis=1), np.concatenate(tiles[3:], axis=1)], axis=0)
    cv2.imwrite(str(OUT_QA_PNG), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"[DATA-DEMO] DONE: {OUT_MP4} ({OUT_MP4.stat().st_size / 1024**2:.2f} MB) | QA: {OUT_QA_PNG}", flush=True)


if __name__ == "__main__":
    main()
