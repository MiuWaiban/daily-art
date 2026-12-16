"""月历壁纸：每月 1 日用当月 1 日的程序画作底，叠加日历网格生成壁纸。

用法：python3 wallpaper.py
- 北京时间不是 1 日且未设 FORCE=1 时直接退出（工作流每日 22:47 UTC 触发）。
- 环境变量 WALLPAPER_MONTH=YYYY-MM 可指定月份（默认北京时间当月）。
输出：wallpapers/<YYYY-MM>-desktop.jpg（1920x1080）、-phone.jpg（1080x1920），并更新 README 壁纸节。
依赖：numpy、Pillow；中文字体优先 Noto Sans CJK，缺失时回退英文标签。
"""
import calendar
import datetime
import os
import pathlib
import sys

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

import art as artmod

ROOT = pathlib.Path(__file__).resolve().parent
BJ = datetime.timezone(datetime.timedelta(hours=8))

FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
]
FALLBACK_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def load_font(size):
    for p in FONT_CANDIDATES:
        if pathlib.Path(p).exists():
            return ImageFont.truetype(p, size), True
    return ImageFont.truetype(FALLBACK_FONT, size), False


def base_art(date_str):
    """当月 1 日的程序画：仓库里已有就用已有的，没有就按同一种子现生成（与当日程序画一致）。"""
    year, month = date_str[:4], date_str[5:7]
    for ext in ("jpg", "png"):
        p = ROOT / "art" / year / month / f"{date_str}.{ext}"
        if p.exists():
            print(f"base art from repo: {p}")
            return Image.open(p).convert("RGB")
    print(f"base art generated fresh for {date_str}")
    seed = artmod.seed_of(date_str)
    rng = artmod.np.random.default_rng(seed)
    lut = artmod.palette(rng)
    style = artmod.STYLES[seed % len(artmod.STYLES)]
    img, desc = style(rng, lut)
    print(f"  style={style.__name__} desc={desc}")
    return img


def cover(img, w, h):
    """等比缩放铺满并居中裁剪。"""
    scale = max(w / img.width, h / img.height)
    nw, nh = int(img.width * scale + 0.5), int(img.height * scale + 0.5)
    resized = img.resize((nw, nh), Image.LANCZOS)
    x = (nw - w) // 2
    y = (nh - h) // 2
    return resized.crop((x, y, x + w, y + h))


def draw_calendar(img, year, month, panel_box, title_size, head_size, num_size):
    """在半透明深色面板上画月历（周一起，周末标色，不标今日）。"""
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.rounded_rectangle(panel_box, radius=28, fill=(8, 12, 18, 178))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    d = ImageDraw.Draw(img)
    x0, y0, x1, y1 = panel_box
    pw, ph = x1 - x0, y1 - y0
    title_font, cjk = load_font(title_size)
    head_font, _ = load_font(head_size)
    num_font, _ = load_font(num_size)
    title = f"{year} 年 {month} 月" if cjk else f"{year}-{month:02d}"
    tw = d.textlength(title, font=title_font)
    d.text((x0 + (pw - tw) / 2, y0 + ph * 0.045), title, font=title_font, fill=(245, 247, 250))
    weekdays = ["一", "二", "三", "四", "五", "六", "日"] if cjk else ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"]
    grid_top = y0 + ph * 0.20
    cell_w = pw / 7
    cell_h = (ph * 0.76) / 7  # 1 行星期 + 最多 6 行日期
    weekend_col = (255, 150, 120)
    normal_col = (238, 242, 248)
    for i, wd in enumerate(weekdays):
        col = weekend_col if i >= 5 else (170, 185, 205)
        tw = d.textlength(wd, font=head_font)
        d.text((x0 + cell_w * i + (cell_w - tw) / 2, grid_top), wd, font=head_font, fill=col)
    weeks = calendar.monthcalendar(year, month)  # 周一起，0 表示空位
    for r, week in enumerate(weeks):
        for c, day in enumerate(week):
            if day == 0:
                continue
            s = str(day)
            tw = d.textlength(s, font=num_font)
            col = weekend_col if c >= 5 else normal_col
            d.text((x0 + cell_w * c + (cell_w - tw) / 2,
                    grid_top + cell_h * (r + 1) + cell_h * 0.12),
                   s, font=num_font, fill=col)
    return img


def make_wallpapers(year, month):
    date_str = f"{year:04d}-{month:02d}-01"
    base = base_art(date_str)
    out_dir = ROOT / "wallpapers"
    out_dir.mkdir(parents=True, exist_ok=True)
    # 桌面版 1920x1080：面板居中
    desk = cover(base, 1920, 1080)
    desk = ImageEnhance.Brightness(desk).enhance(0.82)
    desk = draw_calendar(desk, year, month, (430, 165, 1490, 915), 64, 34, 40)
    desk_path = out_dir / f"{year:04d}-{month:02d}-desktop.jpg"
    desk.save(desk_path, "JPEG", quality=88)
    print(f"saved {desk_path}")
    # 手机版 1080x1920：面板居中偏上，底部留锁屏信息空间
    phone = cover(base, 1080, 1920)
    phone = ImageEnhance.Brightness(phone).enhance(0.82)
    phone = draw_calendar(phone, year, month, (70, 520, 1010, 1330), 58, 32, 38)
    phone_path = out_dir / f"{year:04d}-{month:02d}-phone.jpg"
    phone.save(phone_path, "JPEG", quality=88)
    print(f"saved {phone_path}")
    return desk_path, phone_path


def update_readme(year, month):
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8") if readme.exists() else ""
    ym = f"{year:04d}-{month:02d}"
    months = sorted({p.name[:7] for p in (ROOT / "wallpapers").glob("*-desktop.jpg")}, reverse=True)
    lines = []
    for m in months:
        lines.append(f"- {m}：[桌面版 1920×1080](wallpapers/{m}-desktop.jpg) · [手机版 1080×1920](wallpapers/{m}-phone.jpg)")
    block = (f"## 月历壁纸 · {ym}\n\n"
             f"![{ym} 月历壁纸（桌面版）](wallpapers/{ym}-desktop.jpg)\n\n"
             f"以当月 1 日的程序画作底、叠加日历网格（周末标色）。每月 1 日 06:47 自动生成。\n\n"
             + "\n".join(lines) + "\n")
    start, end = "<!-- WALLPAPER -->", "<!-- /WALLPAPER -->"
    section = start + "\n" + block + end
    if start in text:
        pre, rest = text.split(start, 1)
        _, post = rest.split(end, 1)
        text = pre + section + post
    else:
        text = text.rstrip() + "\n\n" + section + "\n"
    readme.write_text(text, encoding="utf-8")
    print("README wallpaper section updated")


def main():
    now = datetime.datetime.now(BJ)
    force = os.environ.get("FORCE", "").strip() in ("1", "true", "True")
    if now.day != 1 and not force:
        print(f"北京时间 {now:%F} 不是 1 日，跳过（FORCE=1 可强制生成）")
        return
    ym_env = os.environ.get("WALLPAPER_MONTH", "").strip()
    if ym_env:
        year, month = int(ym_env[:4]), int(ym_env[5:7])
    else:
        year, month = now.year, now.month
    print(f"生成 {year:04d}-{month:02d} 月历壁纸（force={force}）")
    make_wallpapers(year, month)
    update_readme(year, month)


if __name__ == "__main__":
    main()
