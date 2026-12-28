"""Native CT comparisons on the same field of view. No gap filling."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
import cv2
from .wide import ROWS, COLUMNS, COLS
from .native import sample, open_volume
from .sections import draw

LABELS = {
    "published": "Published",
    "half": "Halfway join",
    "bridge": "Bridge",
    "recto": "Recto frame",
    "fibre": "Recto + fibre",
    "front": "Ribbon raw",
    "checked": "Fixed checks",
    "selected": "Learned stops",
}
COLORS = {
    "published": (249, 197, 99),
    "half": (91, 158, 252),
    "bridge": (129, 233, 143),
    "recto": (40, 167, 255),
    "fibre": (58, 129, 255),
    "front": (110, 237, 120),
    "checked": (111, 233, 252),
    "selected": (248, 173, 237),
}
WHITE = (239, 239, 239)


def save(path, img):
    if not cv2.imwrite(str(path), img):
        raise OSError(path)


def put(pic, x, y, s, color=WHITE, size=0.59):
    cv2.putText(pic, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)


def surface(path, vol, g, height=481, width=5581, first=2, factor=None):
    # With a one-pixel halo, gradients are continuous at tile boundaries.
    if factor is None:
        factor = (len(g) - 1) // 26
    valid = np.isfinite(g[..., 0]).astype(float)
    planes = np.nan_to_num(g.transpose(2, 0, 1)).astype(float)
    intensity = np.full((height, width), np.nan)
    for lo in range(0, width, 240):
        hi = min(lo + 240, width)
        start = max(0, lo - 1)
        y, x = np.mgrid[:height, start : min(width, hi + 1)]
        uv = np.stack([first + y / 20, x / 20]) * factor
        ok = map_coordinates(valid, uv, order=1) > 0.99999
        q = np.stack([map_coordinates(p, uv, order=1) for p in planes], axis=-1)
        q[~ok] = np.nan
        n = np.cross(*np.gradient(q, axis=(0, 1)))
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-8)
        v = sample(path, vol, np.stack([q - n, q, q + n]))
        intensity[:, lo:hi] = v.mean(0)[:, lo - start : hi - start]
    ok = np.isfinite(intensity)
    base = gaussian_filter(np.nan_to_num(intensity), 7) / np.maximum(
        gaussian_filter(ok.astype(float), 7), 1e-8
    )
    out = np.zeros(ok.shape, np.uint8)
    out[ok] = np.clip(128 + 4 * (intensity - base)[ok], 10, 255)
    return out


def section(path, vol, grids, r, c, out, row0=53):
    p = grids["published"][r - row0, c - COLS.start]
    if not np.isfinite(p).all():
        return None
    center = np.rint(p).astype(int)
    z, y, x = center
    q = np.moveaxis(np.mgrid[z : z + 1, y - 60 : y + 60, x - 60 : x + 60], 0, -1)[0]
    xy = sample(path, vol, q)
    low, high = np.percentile(xy, [1, 99.7])
    field = np.clip(235 * (xy - low) / max(high - low, 1), 0, 235).astype("u1")
    tile = cv2.resize(
        cv2.cvtColor(field, cv2.COLOR_GRAY2BGR),
        (240, 240),
        interpolation=cv2.INTER_NEAREST,
    )
    img = np.full((340, 250 * (1 + len(grids)), 3), 24, np.uint8)
    put(
        img,
        10,
        24,
        f"PHerc0211    /    row {r}, column {c}    /    ZYX {z}, {y}, {x}    /    native XY    /    250 um bar",
    )
    for i, key in enumerate(["ct", *grids]):
        pane = tile.copy()
        if i:
            draw(pane, grids[key], center, COLORS[key])
        cv2.line(pane, (8, 228), (8 + round(500 / 9.362), 228), WHITE, 2)
        a = i * 250 + 5
        put(img, a, 54, LABELS.get(key, "CT alone"), COLORS.get(key, WHITE))
        img[66:306, a : a + 240] = pane
    put(
        img,
        10,
        331,
        "Same plane and contrast across columns. A missing line can indicate abstention or a surface outside the section.",
        size=0.54,
    )
    key = f"xy-{r}-{c}.png"
    save(out / key, img)
    return key


def overview(out, grids, report, valid, maps):
    img = np.full((136 + len(grids) * 224, 1434, 3), 23, np.uint8)
    put(
        img,
        18,
        31,
        "PHerc0211     /     24 new rows across one 52 mm seed     /     nominal width",
        size=0.8,
    )
    put(
        img,
        18,
        61,
        "CT sampled on each surface, growth downward. Black indicates gaps. Below each method, agreement with the withheld reference.",
        size=0.55,
    )
    for j, k in enumerate(grids):
        y = 75 + j * 224
        put(img, 18, y + 20, LABELS[k], COLORS[k], 0.68)
        if k in report:
            a = report[k]
            put(
                img,
                223,
                y + 20,
                f"{a['kept']:,} of {a['sites']:,} sites kept      {a['close']:,} within 3      {a['far']} over 10      {a['close_mm2']:.1f} / {a['available_mm2']:.1f} sq mm close",
            )
        img[y + 30 : y + 150, 18:1413] = cv2.resize(
            cv2.imread(str(out / (k + ".png"))),
            (1395, 120),
            interpolation=cv2.INTER_AREA,
        )
        if k == "published":
            for c in COLUMNS:
                put(img, 18 + 5 * (c - COLS.start) - 20, y + 180, f"c{c}")
            continue
        e = maps[k]
        color = np.zeros((*valid.shape, 3), np.uint8)
        color[valid] = (85, 85, 85)
        color[np.isfinite(e)] = (38, 180, 231)
        color[np.isfinite(e) & (e > 10)] = (81, 76, 241)
        color[e <= 3] = (151, 183, 49)
        img[y + 156 : y + 204, 18:1413] = cv2.resize(
            color, (1395, 48), interpolation=cv2.INTER_NEAREST
        )
    put(
        img,
        18,
        len(img) - 37,
        "Green   within 3 voxels       Gold   3 to 10       Red   over 10       Gray   rejected       Black   outside evaluation",
        size=0.62,
    )
    put(
        img,
        18,
        len(img) - 10,
        "Source   Vesuvius Challenge    /    Geometry agreement only. All methods require inspection before merging.",
        size=0.54,
    )
    save(out / "overview.png", img)


def render_all(path, out, grids, report, valid, maps):
    vol = open_volume(path)
    links = []
    for r in ROWS:
        for c in COLUMNS:
            key = section(path, vol, grids, r, c, out)
            if key:
                links.append((r, c, key))
    extra = [
        (r, c, section(path, vol, grids, r, c, out))
        for r, c in [(61, 96), (76, 146), (78, 79)]
    ]
    for name, g in grids.items():
        print("render", name, flush=True)
        save(out / (name + ".png"), surface(path, vol, g))
    overview(out, grids, report, valid, maps)
    page = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<title>PHerc0211 | Continuous growth</title><style>body{max-width:1500px;margin:auto;padding:2vw;background:#171717;color:white;font:17px/1.5 system-ui}a{color:#70dedc}img{width:100%}nav{display:flex;gap:16px;flex-wrap:wrap}figure{margin:32px 0}</style>
<h1>PHerc0211 · continuous growth</h1><p>Three seed rows, then 24 rows of growth. Compare coverage as well as deviations. Open each texture at full resolution using the links below.</p><a href="overview.png"><img src="overview.png" alt="Full surfaces and error maps"></a><nav>"""
    ]
    page.extend(f'<a href="{name}.png">{LABELS[name]}</a>' for name in grids)
    page.append('</nav><h2 id="index">Fixed sections</h2><nav>')
    page.extend(f'<a href="#p{r}-{c}">{r} / {c}</a>' for r, c, key in links)
    page.append("</nav>")
    page.extend(
        f'<figure id="p{r}-{c}"><a href="#index">Index</a><a href="{key}"><img loading="lazy" src="{key}" alt="XY at {r}, {c}"></a></figure>'
        for r, c, key in links
    )
    page.append(
        "<h2>Additional failure sections</h2><p>Selected after examining Ribbon errors. These examples are separate from the twelve fixed planes.</p>"
    )
    page.extend(
        f'<figure><img src="{key}" alt="Additional XY at {r}, {c}"></figure>'
        for r, c, key in extra
    )
    page.append(
        """<p>Local review. PHerc. 211, Biblioteca Nazionale di Napoli “Vittorio Emanuele III” (Officina dei Papiri Ercolanesi), ESRF Grenoble scan 20250720140115. Data from the <a href="https://scrollprize.org/data_browser/PHerc0211">Vesuvius Challenge</a> under <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>. Derived CT sections, surface sampling, overlays and local contrast by Ribbon. Recto Local Solver by Mihajlo Nestorović. No verified new papyrus or text.</p></html>"""
    )
    (out / "index.html").write_text("\n".join(page))
