#!/usr/bin/env python3
"""Render an AMA-10 ASCII .ply colored 3D point cloud to a 3-view (isometric, front, top) PNG image."""

import math
import sys
from PIL import Image, ImageDraw


def load_ply(path: str):
    pts = []
    in_body = False
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not in_body:
                if s == "end_header":
                    in_body = True
                continue
            parts = s.split()
            if len(parts) >= 6:
                x, y, z = float(parts[0]), float(parts[1]), float(parts[2])
                r, g, b = int(parts[3]), int(parts[4]), int(parts[5])
                pts.append((x, y, z, r, g, b))
    return pts


def project_view(pts, mode: str, size: int = 256):
    img = Image.new("RGB", (size, size), (18, 20, 26))
    draw = ImageDraw.Draw(img)
    # Draw subtle coordinate axes
    cx, cy = size // 2, size // 2
    scale = size * 0.34

    def _proj(x, y, z):
        if mode == "iso":
            # Yaw 35 deg, pitch 25 deg
            a, b_ang = math.radians(35.0), math.radians(25.0)
            xr = x * math.cos(a) - z * math.sin(a)
            zr = x * math.sin(a) + z * math.cos(a)
            yr = y * math.cos(b_ang) - zr * math.sin(b_ang)
            zd = y * math.sin(b_ang) + zr * math.cos(b_ang)
            return cx + xr * scale, cy - yr * scale, zd
        elif mode == "front":
            return cx + x * scale, cy - y * scale, z
        else:  # top
            return cx + x * scale, cy - z * scale, y

    o = _proj(0, 0, 0)
    for ax, col in [((0.8, 0, 0), (110, 45, 45)), ((0, 0.8, 0), (45, 110, 45)), ((0, 0, 0.8), (45, 75, 130))]:
        p = _proj(*ax)
        draw.line([o[0], o[1], p[0], p[1]], fill=col, width=1)

    proj_pts = []
    for (x, y, z, r, g, b) in pts:
        u, v, d = _proj(x, y, z)
        proj_pts.append((d, u, v, r, g, b))
    # Painter's algorithm (back to front)
    proj_pts.sort(key=lambda t: t[0])

    # Connect consecutive points lightly to show Morton surface continuity
    for idx in range(len(pts) - 1):
        u0, v0, _ = _proj(pts[idx][0], pts[idx][1], pts[idx][2])
        u1, v1, _ = _proj(pts[idx + 1][0], pts[idx + 1][1], pts[idx + 1][2])
        if (u0 - u1) ** 2 + (v0 - v1) ** 2 < (size * 0.25) ** 2:
            draw.line([u0, v0, u1, v1], fill=(55, 62, 74), width=1)

    for (d, u, v, r, g, b) in proj_pts:
        rad = max(2, min(6, int(3.8 + d * 1.4)))
        draw.ellipse([u - rad, v - rad, u + rad, v + rad], fill=(r, g, b), outline=(235, 235, 240))

    draw.text((8, 8), f"View: {mode.upper()} ({len(pts)} pts)", fill=(200, 210, 225))
    return img


def main():
    if len(sys.argv) < 3:
        print("Usage: render_ply.py input.ply output.png")
        sys.exit(1)
    pts = load_ply(sys.argv[1])
    if not pts:
        print("No vertices found in", sys.argv[1])
        sys.exit(1)
    sz = 256
    canvas = Image.new("RGB", (sz * 3, sz), (12, 14, 18))
    for idx, mode in enumerate(["iso", "front", "top"]):
        canvas.paste(project_view(pts, mode, sz), (idx * sz, 0))
    canvas.save(sys.argv[2])
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    zs = [p[2] for p in pts]
    print(f"[Render3D] {sys.argv[1]} -> {sys.argv[2]} | verts={len(pts)} | "
          f"x=[{min(xs):.2f},{max(xs):.2f}] y=[{min(ys):.2f},{max(ys):.2f}] z=[{min(zs):.2f},{max(zs):.2f}]")


if __name__ == "__main__":
    main()
