"""Local evidence browser, with every strip in protocol order."""


def gallery(dest, results, axis, learned=False):
    title = "Ribbon and Recto on three scrolls"
    subtitle = (
        "Published PHerc0211 axis and focus"
        if axis
        else "Default focus and approximate axis"
    )
    page = [
        """<!DOCTYPE html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ribbon | CT comparisons</title>
<style>
body{margin:auto;max-width:1344px;background:#161616;color:#eee;font:17px/1.5 system-ui;padding:2vw}
a{color:#75d6ef} h1{margin:0} h2{margin:2em 0 .3em} figure{margin:0} img{width:100%;display:block}
nav{display:flex;gap:12px;flex-wrap:wrap} td,th{padding:6px 20px 6px 0;text-align:right} th:first-child{text-align:left}
</style>""",
        f"<h1>{title}</h1><p>{subtitle}</p>",
        "<p>Each case lists the scroll, edge row, center column and signed direction. The same three seed rows start both methods. The cyan surface was withheld. Counts show agreement within three voxels. Adjacent samples are correlated.</p>",
        "<table><tr><th>Scroll</th><th>Ribbon</th><th>Recto frame</th><th>Ribbon checked</th><th>Retained</th></tr>",
    ]
    for name, r in results.items():
        if "-" in name:
            continue
        row = [f"<tr><th>{name}</th>"]
        for k in ["front", "recto", "front_kept"]:
            n, h, _ = r[k]
            row.append(f"<td>{h}/{n} ({h/n:.1%})</td>" if n else "<td>None</td>")
        page.append(
            "".join(row) + f"<td>{r['front_kept'][0]/r['front'][0]:.1%}</td></tr>"
        )
    keys = [k for k in results if "-" in k]
    page.append(
        '</table><p>XY sections cross the sixth new row. Below them, CT samples show local fiber texture. A similar texture can occur on another sheet. At PHerc0306B row 49 the checks retain severe errors. No new area or ink is verified.</p><nav id="cases">'
    )
    for k in keys:
        page.append(f'<a href="#{k}">{k}</a>')
    page.append("</nav>")
    for i, k in enumerate(keys):
        page.append(
            f'<h2 id="{k}">Case {i+1} &nbsp; <small><a href="#cases">Index</a></small></h2><figure><a href="{k}.png"><img loading="lazy" src="{k}.png" alt="CT comparison for {k}"></a></figure>'
        )
    page.append(
        '<p>Private review. Source scans, M7 predictions and published meshes from the <a href="https://scrollprize.org/">Vesuvius Challenge</a> under <a href="https://creativecommons.org/licenses/by-nc/4.0/">CC BY-NC 4.0</a>. Derived sections, contrast adjustment and overlays by the Ribbon project. <a href="https://github.com/nestorvfx/RectoLocalScrollSolvers">Recto Local Solver</a> by Mihajlo Nestorović.</p></html>'
    )
    html = "\n".join(page)
    if learned:
        html = html.replace("Ribbon checked", "Ribbon selected").replace(
            "At PHerc0306B row 49 the checks retain severe errors.",
            "Exploratory replay of familiar strips. The last column uses the M7 risk model trained on PHerc0175A and PHerc0306B. Each side loses two columns of context. Check coverage before comparing.",
        )
    (dest / "index.html").write_text(html)
