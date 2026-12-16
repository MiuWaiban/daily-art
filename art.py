"""每日程序画：以当天日期为种子，生成一幅分形/流场/生命游戏/像素画图案。

用法：python3 art.py [YYYY-MM-DD]
输出：art/<年>/<月>/<日期>.jpg（像素画为 .png），并更新 README 今日画与归档索引。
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


PX = 48  # 像素画网格边长


def _rgb(h, s, v):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


def _px_canvas(top, bottom):
    """竖直渐变底（48x48 numpy 画布）。"""
    arr = np.zeros((PX, PX, 3), dtype=np.uint8)
    for y in range(PX):
        t = y / (PX - 1)
        arr[y, :] = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
    return arr


def _px_disc(arr, cx, cy, r, col):
    yy, xx = np.mgrid[0:PX, 0:PX]
    arr[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = col


def _px_rect(arr, x0, y0, x1, y1, col):
    arr[max(0, y0):min(PX, y1), max(0, x0):min(PX, x1)] = col


def _px_ridge(arr, rng, base_y, amp, col):
    """随机游走山脊线以下填色。"""
    h = base_y
    heights = []
    for _ in range(PX):
        h += rng.integers(-1, 2)
        h = int(np.clip(h, base_y - amp, base_y + amp))
        heights.append(h)
    for x, top in enumerate(heights):
        arr[top:, x] = col
    return heights


def _px_pine(arr, x, y, s, col, trunk):
    """一棵松树：三角树冠 + 树干（y 为树底）。"""
    for i in range(s):
        w = max(1, int((i + 1) / s * s * 0.55))
        _px_rect(arr, x - w, y - s + i, x + w + 1, y - s + i + 1, col)
    _px_rect(arr, x, y, x + 1, y + max(1, s // 4), trunk)


def _px_clouds(arr, rng, col, n=3):
    for _ in range(n):
        cx, cy = int(rng.integers(4, PX - 4)), int(rng.integers(2, 12))
        w = int(rng.integers(3, 7))
        _px_rect(arr, cx - w, cy, cx + w, cy + 1, col)
        _px_rect(arr, cx - w + 1, cy - 1, cx + w - 1, cy, col)


def _px_mountains(rng):
    hue = rng.uniform(0.5, 0.62)
    arr = _px_canvas(_rgb(hue, 0.55, 0.75), _rgb(hue + 0.08, 0.35, 0.95))
    sx, sy = int(rng.integers(8, 40)), int(rng.integers(6, 12))
    _px_disc(arr, sx, sy, 3, _rgb(0.12, 0.7, 1.0))
    _px_clouds(arr, rng, (240, 245, 250))
    _px_ridge(arr, rng, 22, 4, _rgb(hue + 0.05, 0.4, 0.55))
    _px_ridge(arr, rng, 30, 4, _rgb(hue + 0.02, 0.5, 0.4))
    _px_ridge(arr, rng, 38, 3, _rgb(hue, 0.55, 0.28))
    # 湖面反光
    _px_rect(arr, 0, 44, PX, PX, _rgb(hue + 0.06, 0.45, 0.7))
    for _ in range(14):
        x, y = int(rng.integers(0, PX)), int(rng.integers(44, PX))
        _px_rect(arr, x, y, x + int(rng.integers(1, 4)), y + 1, (230, 240, 250))
    for _ in range(5):
        _px_pine(arr, int(rng.integers(2, PX - 2)), int(rng.integers(38, 44)), int(rng.integers(4, 7)),
                 _rgb(0.35, 0.6, 0.3), _rgb(0.08, 0.5, 0.25))
    return arr, "山水"


def _px_house(rng):
    hue = rng.uniform(0.52, 0.6)
    arr = _px_canvas(_rgb(hue, 0.5, 0.8), _rgb(hue + 0.06, 0.3, 0.95))
    _px_disc(arr, int(rng.integers(36, 44)), 7, 3, _rgb(0.12, 0.7, 1.0))
    _px_clouds(arr, rng, (245, 248, 252), n=2)
    _px_ridge(arr, rng, 30, 3, _rgb(0.3, 0.45, 0.55))
    _px_rect(arr, 0, 36, PX, PX, _rgb(0.32, 0.55, 0.45))
    # 房子
    hx, hy, hw, hh = 18, 26, 13, 10
    _px_rect(arr, hx, hy, hx + hw, hy + hh, _rgb(0.09, 0.35, 0.92))
    for i in range(5):  # 屋顶（逐行收窄成尖顶）
        inset = int(i * 1.6)
        _px_rect(arr, hx - 2 + inset, hy - 5 + i, hx + hw + 2 - inset, hy - 4 + i, _rgb(0.02, 0.65, 0.6))
    _px_rect(arr, hx + hw - 3, hy - 7, hx + hw - 1, hy - 4, _rgb(0.05, 0.3, 0.5))  # 烟囱
    for i in range(3):  # 炊烟
        _px_rect(arr, hx + hw - 3 + i, hy - 9 - i, hx + hw - 1 + i, hy - 8 - i, (225, 228, 232))
    _px_rect(arr, hx + 5, hy + 4, hx + 8, hy + hh, _rgb(0.07, 0.55, 0.35))  # 门
    _px_rect(arr, hx + 1, hy + 2, hx + 4, hy + 5, _rgb(0.13, 0.75, 1.0))  # 窗（暖光）
    _px_rect(arr, hx + 9, hy + 2, hx + 12, hy + 5, _rgb(0.13, 0.75, 1.0))
    for i in range(6):  # 小路
        _px_rect(arr, hx + 5 + (i % 2), hy + hh + i, hx + 8 + (i % 2), hy + hh + i + 1, _rgb(0.1, 0.3, 0.75))
    _px_pine(arr, 8, 34, 9, _rgb(0.35, 0.6, 0.32), _rgb(0.08, 0.5, 0.25))
    _px_pine(arr, 40, 35, 7, _rgb(0.35, 0.6, 0.38), _rgb(0.08, 0.5, 0.25))
    for _ in range(8):  # 花
        x, y = int(rng.integers(0, PX)), int(rng.integers(38, PX))
        arr[y, x] = _rgb(float(rng.uniform(0, 1)), 0.7, 1.0)
    return arr, "小房子"


def _px_starry(rng):
    arr = _px_canvas(_rgb(0.68, 0.6, 0.22), _rgb(0.62, 0.55, 0.4))
    for _ in range(90):  # 星星
        x, y = int(rng.integers(0, PX)), int(rng.integers(0, 36))
        arr[y, x] = (255, 255, 255) if rng.random() < 0.3 else (200, 210, 235)
    for _ in range(5):  # 十字亮星
        x, y = int(rng.integers(2, PX - 2)), int(rng.integers(2, 30))
        for dx, dy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]:
            arr[y + dy, x + dx] = (255, 250, 220)
    mx, my = int(rng.integers(30, 42)), int(rng.integers(6, 12))
    _px_disc(arr, mx, my, 4, (245, 240, 215))
    _px_disc(arr, mx + 2, my - 1, 3, _rgb(0.66, 0.58, 0.26))  # 挖出月牙
    _px_ridge(arr, rng, 40, 3, _rgb(0.65, 0.4, 0.16))
    for _ in range(6):
        _px_pine(arr, int(rng.integers(2, PX - 2)), int(rng.integers(42, 46)), int(rng.integers(5, 8)),
                 _rgb(0.6, 0.35, 0.1), _rgb(0.6, 0.3, 0.08))
    return arr, "星空"


def _px_beach(rng):
    arr = _px_canvas(_rgb(0.55, 0.55, 0.85), _rgb(0.52, 0.3, 0.97))
    _px_disc(arr, int(rng.integers(6, 14)), 7, 3, _rgb(0.12, 0.7, 1.0))
    _px_clouds(arr, rng, (245, 248, 252), n=2)
    _px_rect(arr, 0, 20, PX, 36, _rgb(0.53, 0.65, 0.75))  # 海
    for _ in range(16):  # 波光
        x, y = int(rng.integers(0, PX)), int(rng.integers(21, 35))
        _px_rect(arr, x, y, x + int(rng.integers(1, 4)), y + 1, (220, 240, 250))
    bx, by = int(rng.integers(26, 36)), 24  # 小船
    _px_rect(arr, bx, by, bx + 7, by + 1, _rgb(0.05, 0.4, 0.3))
    _px_rect(arr, bx + 1, by + 1, bx + 6, by + 2, _rgb(0.05, 0.4, 0.3))
    _px_rect(arr, bx + 3, by - 4, bx + 4, by, _rgb(0.08, 0.3, 0.4))
    for i in range(3):
        _px_rect(arr, bx + 4, by - 4 + i, bx + 6 - i, by - 3 + i, (250, 250, 245))
    for x in range(PX):  # 沙滩（弯曲岸线）
        shore = 36 + int(2.5 * np.sin(x / PX * np.pi))
        arr[shore:, x] = _rgb(0.11, 0.45, 0.9)
        arr[shore, x] = (250, 245, 225)
    px_, py_ = 10, 42  # 棕榈树
    for i in range(7):
        arr[py_ - i, px_ + (i // 3)] = _rgb(0.08, 0.5, 0.35)
    for dx, dy in [(-4, 0), (-3, -1), (-2, -2), (-1, -2), (0, -3), (1, -2), (2, -2), (3, -1), (4, 0), (-3, 1), (3, 1)]:
        arr[py_ - 7 + dy, px_ + 2 + dx] = _rgb(0.35, 0.6, 0.4)
    return arr, "海边"


def _px_forest(rng):
    arr = _px_canvas(_rgb(0.55, 0.45, 0.8), _rgb(0.4, 0.3, 0.9))
    _px_disc(arr, int(rng.integers(8, 16)), 6, 3, _rgb(0.12, 0.65, 1.0))
    _px_ridge(arr, rng, 26, 3, _rgb(0.35, 0.45, 0.5))
    _px_rect(arr, 0, 34, PX, PX, _rgb(0.33, 0.5, 0.38))
    for row_y, s_lo, s_hi, v in [(30, 6, 8, 0.42), (36, 8, 11, 0.32), (43, 10, 13, 0.24)]:
        for _ in range(6):
            _px_pine(arr, int(rng.integers(2, PX - 2)), row_y + int(rng.integers(-1, 2)),
                     int(rng.integers(s_lo, s_hi)), _rgb(0.35, 0.6, v), _rgb(0.08, 0.5, 0.22))
    for _ in range(7):  # 蘑菇与花
        x, y = int(rng.integers(1, PX - 1)), int(rng.integers(40, PX - 1))
        arr[y, x] = (240, 90, 80)
        arr[y + 1, x] = (245, 240, 230)
    for _ in range(6):  # 萤火虫
        arr[int(rng.integers(20, 40)), int(rng.integers(0, PX))] = (255, 240, 150)
    return arr, "森林"


PX_SCENES = [_px_mountains, _px_house, _px_starry, _px_beach, _px_forest]


def render_pixel(rng, lut):
    """像素画：48x48 网格程序化场景，最近邻放大到 960x960。"""
    scene = PX_SCENES[int(rng.integers(0, len(PX_SCENES)))]
    arr, name = scene(rng)
    img = Image.fromarray(arr, "RGB").resize((960, 960), Image.NEAREST)
    return img, f"像素画 · {name}"


STYLES = [render_julia, render_flow, render_mandel, render_life, render_pixel]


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
    # 像素画用 PNG 保锐利，其余 JPEG；清掉同日旧后缀文件（轮换规则变化时防重复）
    ext = "png" if style is render_pixel else "jpg"
    for other in ("jpg", "png"):
        if other != ext:
            stale = out_dir / f"{date_str}.{other}"
            if stale.exists():
                stale.unlink()
                print(f"removed stale {stale}")
    out = out_dir / f"{date_str}.{ext}"
    if ext == "png":
        img.save(out, "PNG")
    else:
        img.save(out, "JPEG", quality=88)
    print(f"saved {out} style={style.__name__} desc={desc}")
    gif_rel = None
    if style is render_life and len(LIFE_FRAMES) > 1:
        gif_path = out_dir / f"{date_str}.gif"
        LIFE_FRAMES[0].save(gif_path, save_all=True, append_images=LIFE_FRAMES[1:],
                            duration=90, loop=0, optimize=True)
        gif_rel = f"art/{year}/{month}/{date_str}.gif"
        print(f"saved gif {gif_path} frames={len(LIFE_FRAMES)}")
    update_readme(date_str, desc, f"art/{year}/{month}/{date_str}.{ext}", gif_rel)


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
    entries = sorted(
        list(ROOT.glob("art/*/*/*.jpg")) + list(ROOT.glob("art/*/*/*.png")),
        key=lambda e: e.stem, reverse=True)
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
