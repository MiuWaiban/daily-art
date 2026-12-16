"""每日程序画：以当天日期为种子，生成一幅分形/流场/生命游戏图案。

用法：python3 art.py [YYYY-MM-DD]
输出：art/<年>/<月>/<日期>.jpg，并更新 README 今日画与归档索引。
依赖：numpy、Pillow（工作流里 pip 安装）。
"""
import colorsys
import datetime
import hashlib
import pathlib
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parent
W, H = 1200, 900


def seed_of(date_str):
    return int(hashlib.sha256(date_str.encode()).hexdigest()[:12], 16)


def palette(rng, n=256):
    """由种子生成一条渐变色带（HSV 空间插值）。"""
    h0 = rng.random()
    h1 = h0 + rng.uniform(0.25, 0.6)
    s0, s1 = rng.uniform(0.55, 0.85), rng.uniform(0.65, 0.95)
    v0, v1 = rng.uniform(0.25, 0.4), rng.uniform(0.9, 1.0)
    lut = np.zeros((n, 3), dtype=np.uint8)
    for i in range(n):
        t = i / (n - 1)
        # 中段提亮，做出发光感
        tt = t ** 0.75
        r, g, b = colorsys.hsv_to_rgb((h0 + (h1 - h0) * t) % 1.0, s0 + (s1 - s0) * t, v0 + (v1 - v0) * tt)
        lut[i] = (int(r * 255), int(g * 255), int(b * 255))
    return lut


JULIA_CS = [(-0.8, 0.156), (-0.4, 0.6), (0.285, 0.01), (-0.70176, -0.3842),
            (-0.835, -0.2321), (0.355, 0.355), (-0.54, 0.54), (0.34, -0.05)]


def render_julia(rng, lut):
    base = JULIA_CS[int(rng.integers(0, len(JULIA_CS)))]
    c = complex(base[0] + rng.uniform(-0.03, 0.03), base[1] + rng.uniform(-0.03, 0.03))
    zoom = rng.uniform(1.15, 1.45)
    cx, cy = rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15)
    xs = np.linspace(cx - zoom, cx + zoom, W)
    ys = np.linspace(cy - zoom * H / W, cy + zoom * H / W, H)
    x, y = np.meshgrid(xs, ys)
    z = x + 1j * y
    iters = np.zeros(z.shape, dtype=np.float32)
    alive = np.ones(z.shape, dtype=bool)
    max_iter = 220
    for i in range(max_iter):
        z[alive] = z[alive] * z[alive] + c
        esc = alive & (np.abs(z) > 4)
        iters[esc] = i + 1 - np.log2(np.log(np.abs(z[esc])) + 1e-9)
        alive &= ~esc
        if not alive.any():
            break
    iters[alive] = max_iter
    return fractal_image(iters, alive, lut), f"Julia 集 · c = {c.real:.3f} {c.imag:+.3f}i"


def fractal_image(iters, alive, lut):
    """逃逸带循环上色：分形边缘的层层纹路用色带循环呈现，内部用深色。"""
    phase = (iters % 36) / 36.0
    idx = (phase * 255).astype(np.uint8)
    img = lut[idx]
    img[alive] = (12, 12, 20)
    return Image.fromarray(img, "RGB")


def render_flow(rng, lut):
    img = Image.new("RGB", (W, H), tuple(int(v) for v in lut[0]))
    draw = ImageDraw.Draw(img, "RGBA")
    a = rng.uniform(0.5, 2.5)
    b = rng.uniform(0.5, 2.5)
    phase = rng.uniform(0, 2 * np.pi)
    n_lines = 900
    steps = 90
    step_len = 6.0
    for _ in range(n_lines):
        x = rng.uniform(0, W)
        y = rng.uniform(0, H)
        t = rng.random()
        col = tuple(int(v) for v in lut[int(t * 200) + 30]) + (70,)
        pts = [(x, y)]
        for _ in range(steps):
            ang = np.sin(x / W * a * 2 * np.pi + phase) * 1.6 + np.cos(y / H * b * 2 * np.pi) * 1.6
            x += np.cos(ang) * step_len
            y += np.sin(ang) * step_len
            if not (-50 < x < W + 50 and -50 < y < H + 50):
                break
            pts.append((x, y))
        if len(pts) > 2:
            draw.line(pts, fill=col, width=2)
    return img, "流场线条 · 三角函数场"


def render_mandel(rng, lut):
    cx = rng.uniform(-0.75, -0.3)
    cy = rng.uniform(-0.35, 0.35)
    zoom = rng.uniform(0.25, 0.6)
    xs = np.linspace(cx - zoom, cx + zoom, W)
    ys = np.linspace(cy - zoom * H / W, cy + zoom * H / W, H)
    x, y = np.meshgrid(xs, ys)
    c = x + 1j * y
    z = np.zeros_like(c)
    iters = np.zeros(c.shape, dtype=np.float32)
    alive = np.ones(c.shape, dtype=bool)
    max_iter = 300
    for i in range(max_iter):
        z[alive] = z[alive] * z[alive] + c[alive]
        esc = alive & (np.abs(z) > 4)
        iters[esc] = i + 1 - np.log2(np.log(np.abs(z[esc])) + 1e-9)
        alive &= ~esc
        if not alive.any():
            break
    iters[alive] = max_iter
    return fractal_image(iters, alive, lut), f"Mandelbrot 局部 · 中心 ({cx:.3f}, {cy:.3f})"




LIFE_FRAMES = []  # render_life 填充的 GIF 帧（模块级暂存）


def _life_step(grid):
    """康威生命游戏一步（环面边界）。"""
    n = (np.roll(grid, 1, 0) + np.roll(grid, -1, 0) + np.roll(grid, 1, 1) + np.roll(grid, -1, 1)
         + np.roll(np.roll(grid, 1, 0), 1, 1) + np.roll(np.roll(grid, 1, 0), -1, 1)
         + np.roll(np.roll(grid, -1, 0), 1, 1) + np.roll(np.roll(grid, -1, 0), -1, 1))
    return ((grid == 1) & ((n == 2) | (n == 3))) | ((grid == 0) & (n == 3))


def _life_frame(grid, age, lut):
    """按细胞年龄上色：新生亮、长寿渐变，背景用色带暗端。"""
    gh, gw = grid.shape
    cell_h, cell_w = H // gh, W // gw
    idx = np.clip(age * 10, 0, 255).astype(np.uint8)
    small = lut[idx]
    small[grid == 0] = (10, 12, 18)
    img = np.repeat(np.repeat(small, cell_h, axis=0), cell_w, axis=1)
    return Image.fromarray(img[:H, :W], "RGB")


def render_life(rng, lut):
    """康威生命游戏：随机汤演化 120 代，末帧作图、过程存 GIF（经 LIFE_FRAMES 暂存）。"""
    gh, gw = 120, 160
    frames = []
    grid = None
    for attempt in range(5):
        grid = (rng.random((gh, gw)) < 0.18).astype(np.uint8)
        age = grid.copy()
        frames = []
        alive_ok = True
        for gen in range(121):
            if gen % 2 == 0:
                frames.append(_life_frame(grid, age, lut))
            if grid.sum() == 0:
                alive_ok = False
                break
            grid = _life_step(grid).astype(np.uint8)
            age = np.where(grid == 1, age + 1, 0)
        if alive_ok and grid.sum() > 0:
            break
    LIFE_FRAMES.clear()
    LIFE_FRAMES.extend(f.resize((600, 450), Image.NEAREST) for f in frames)
    final = _life_frame(grid, age, lut)
    return final, f"生命游戏 · 演化 120 代（末代存活 {int(grid.sum())} 格，附 GIF 动画）"


STYLES = [render_julia, render_flow, render_mandel, render_life]


def main():
    date_str = sys.argv[1] if len(sys.argv) > 1 else datetime.datetime.now(
        datetime.timezone(datetime.timedelta(hours=8))).strftime("%F")
    seed = seed_of(date_str)
    rng = np.random.default_rng(seed)
    lut = palette(rng)
    style = STYLES[seed % len(STYLES)]
    img, desc = style(rng, lut)
    year, month = date_str[:4], date_str[5:7]
    out_dir = ROOT / "art" / year / month
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{date_str}.jpg"
    img.save(out, "JPEG", quality=88)
    print(f"saved {out} style={style.__name__} desc={desc}")
    gif_rel = None
    if style is render_life and len(LIFE_FRAMES) > 1:
        gif_path = out_dir / f"{date_str}.gif"
        LIFE_FRAMES[0].save(gif_path, save_all=True, append_images=LIFE_FRAMES[1:],
                            duration=90, loop=0, optimize=True)
        gif_rel = f"art/{year}/{month}/{date_str}.gif"
        print(f"saved gif {gif_path} frames={len(LIFE_FRAMES)}")
    update_readme(date_str, desc, f"art/{year}/{month}/{date_str}.jpg", gif_rel)


def update_readme(date_str, desc, rel, gif_rel=None):
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8") if readme.exists() else ""
    gif_line = f"\n[▶ 看演化动画（GIF）]({gif_rel})\n" if gif_rel else ""
    today_block = f"## 今日画 · {date_str}\n\n![{date_str} 程序画]({rel})\n{gif_line}\n{desc}（种子：日期 {date_str}，同日重跑结果不变）\n"
    marker_start, marker_end = "<!-- TODAY -->", "<!-- /TODAY -->"
    if marker_start in text:
        pre, rest = text.split(marker_start, 1)
        _, post = rest.split(marker_end, 1)
        text = pre + marker_start + "\n" + today_block + marker_end + post
    else:
        text = text.rstrip() + "\n\n" + marker_start + "\n" + today_block + marker_end + "\n"
    # 归档索引
    arch_start, arch_end = "<!-- ARCHIVE -->", "<!-- /ARCHIVE -->"
    entries = sorted(ROOT.glob("art/*/*/*.jpg"), reverse=True)
    lines = []
    cur_month = None
    for e in entries:
        rel_e = e.relative_to(ROOT).as_posix()
        d = e.stem
        ym = d[:7]
        if ym != cur_month:
            lines.append(f"\n### {ym}\n")
            cur_month = ym
        gif_e = e.with_suffix(".gif")
        suffix = f" · [GIF]({gif_e.relative_to(ROOT).as_posix()})" if gif_e.exists() else ""
        lines.append(f"- [{d}]({rel_e}){suffix}")
    arch = arch_start + "\n" + "\n".join(lines) + "\n" + arch_end
    if arch_start in text:
        pre, rest = text.split(arch_start, 1)
        _, post = rest.split(arch_end, 1)
        text = pre + arch + post
    else:
        text = text.rstrip() + "\n\n## 归档\n\n" + arch + "\n"
    readme.write_text(text, encoding="utf-8")
    print("README updated")


if __name__ == "__main__":
    main()
