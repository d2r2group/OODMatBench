"""Build the OODMatBench logo files from the Inkscape source `logo-source.svg` (run `make logo`).

The source holds the mark (a purple D around a molecule with a gold atom) and the wordmark
"OOD Mat Bench" with live Lato Black text. Written next to this script, text converted to paths so
no font is needed to show them:

- `logo.svg`, `logo-dark.svg`: mark + wordmark (the source's view box)
- `mark.svg`, `mark-dark.svg`: the mark alone (every element inside the D's bounding box)
- `favicon.svg`: the mark centred on a light rounded square
- PNGs of each (Typst): `logo*.png` 1600 px wide, `mark*.png` 512 px high and
  `favicon-{32,180,512}.png` (180 px, the Apple touch icon: square corners, since iOS rounds icons
  itself and shows transparent corners as black)

`-dark` variants are for dark backgrounds: black ink becomes white and the purple becomes the site's
dark-theme accent (the logo purple has 2.4:1 contrast on the site's dark background); gold is kept.
Needs Typst and the Lato Black font (`--font`, default from `fc-match`); Python packages fonttools,
uharfbuzz and svgelements (the Makefile passes them to `uv run --with`). Rewrites a file only when
its bytes change.
"""

from __future__ import annotations

import argparse
import io
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import svgelements
import uharfbuzz as hb
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "logo-source.svg"
SVG_NS = "http://www.w3.org/2000/svg"
INK = "#000000"
PURPLE = "#751ED7"
DARK = {INK: "#FFFFFF", PURPLE: "#A77BEB"}  # light colour -> dark-variant colour
# Presentation properties kept from the source's `style` (the rest is editor state).
KEEP = ("fill", "stroke", "stroke-width", "stroke-linecap", "stroke-linejoin")
MARK_PAD = 2.0  # view-box units around the mark
FAVICON_PAD = 0.12  # fraction of the mark's larger side, on each side
FAVICON_BG = "#FFFFFF"
FAVICON_RADIUS = 0.22  # corner radius, fraction of the side
APPLE_TOUCH_PX = 180
LOGO_PX = 1600  # PNG width
MARK_PX = 512  # PNG height
FAVICON_PX = (32, 180, 512)

Box = tuple[float, float, float, float]  # x, y, width, height (view box) or x0, y0, x1, y1

ET.register_namespace("", SVG_NS)


def fmt(v: float) -> str:
    """Shortest decimal for `v` at 3 places."""
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return "0" if s == "-0" else s


def style_of(el: ET.Element) -> dict[str, str]:
    """Presentation attributes merged with the `style` attribute (style wins, as in CSS)."""
    props = {k: el.attrib[k] for k in KEEP if k in el.attrib}
    for item in el.attrib.get("style", "").split(";"):
        if ":" in item:
            k, v = (s.strip() for s in item.split(":", 1))
            props[k] = v
    return props


def normalize_color(v: str) -> str:
    """Hex colours in upper case, so the dark-variant map matches whatever case the editor wrote."""
    return v.upper() if re.fullmatch(r"#[0-9a-fA-F]{6}", v) else v


class Shaper:
    """Text to an SVG path `d` with HarfBuzz shaping (kerning) and the font's outlines."""

    def __init__(self, font: Path) -> None:
        self.tt = TTFont(font)
        self.glyphs = self.tt.getGlyphSet()
        self.order = self.tt.getGlyphOrder()
        self.upem = self.tt["head"].unitsPerEm
        self.hb_font = hb.Font(hb.Face(hb.Blob.from_file_path(str(font))))

    def path(self, text: str, x: float, y: float, size: float) -> str:
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.hb_font, buf, {"kern": True, "liga": True})
        k = size / self.upem
        pen = SVGPathPen(self.glyphs, ntos=fmt)
        pen_x = 0
        for info, pos in zip(buf.glyph_infos, buf.glyph_positions, strict=True):
            dx = x + (pen_x + pos.x_offset) * k
            dy = y - pos.y_offset * k
            self.glyphs[self.order[info.codepoint]].draw(TransformPen(pen, (k, 0, 0, -k, dx, dy)))
            pen_x += pos.x_advance
        return pen.getCommands()


def clean(el: ET.Element, shaper: Shaper) -> ET.Element | None:
    """The element as a plain SVG shape (text as a path), or None for editor-only elements."""
    tag = el.tag.removeprefix(f"{{{SVG_NS}}}")
    props = {k: normalize_color(v) for k, v in style_of(el).items() if k in KEEP}
    if tag == "g":
        out = ET.Element(f"{{{SVG_NS}}}g")
        if "transform" in el.attrib:
            out.set("transform", el.attrib["transform"])
        for child in el:
            c = clean(child, shaper)
            if c is not None:
                out.append(c)
        return out
    if tag == "text":
        span = el.find(f"{{{SVG_NS}}}tspan")
        src = span if span is not None else el
        text = "".join(src.itertext()).strip()
        m = re.search(r"font-size:([\d.]+)px", el.attrib.get("style", ""))
        if m is None:
            raise ValueError(f"text {text!r} has no font-size in px")
        size = float(m.group(1))
        if span is not None:
            props.update({k: normalize_color(v) for k, v in style_of(span).items() if k in KEEP})
        d = shaper.path(text, float(src.attrib["x"]), float(src.attrib["y"]), size)
        out = ET.Element(f"{{{SVG_NS}}}path", {"d": d})
        props.pop("stroke-width", None)  # the source's text has a stroke width but no stroke
    elif tag in ("path", "circle"):
        geometry = ("d", "transform") if tag == "path" else ("cx", "cy", "r", "transform")
        attrs = {k: el.attrib[k] for k in geometry if k in el.attrib}
        out = ET.Element(f"{{{SVG_NS}}}{tag}", attrs)
        if props.get("stroke", "none") == "none":
            for k in ("stroke", "stroke-width", "stroke-linecap", "stroke-linejoin"):
                props.pop(k, None)
    else:
        return None  # defs, sodipodi:namedview, metadata, title (set again on output)
    for k, v in props.items():
        out.set(k, v)
    return out


def bbox(el: ET.Element) -> Box:
    """Bounding box of one element in the root's user units, with its stroke."""
    doc = f'<svg xmlns="{SVG_NS}">{ET.tostring(el, encoding="unicode")}</svg>'
    parsed = svgelements.SVG.parse(io.StringIO(doc)).elements()
    shapes = [e for e in parsed if isinstance(e, svgelements.Shape)]
    boxes = [b for e in shapes if (b := e.bbox(with_stroke=True)) is not None]
    x0, y0, x1, y1 = zip(*boxes, strict=True)
    return min(x0), min(y0), max(x1), max(y1)


def document(
    elements: list[ET.Element], view: Box, dark: bool, radius: float | None = None
) -> bytes:
    """An SVG document of `elements` in `view`, recoloured for dark backgrounds if `dark`, on a
    `FAVICON_BG` square with corner radius `radius` (fraction of the width) unless it is None."""
    attrs = {
        "viewBox": " ".join(fmt(v) for v in view),
        "width": fmt(view[2]),
        "height": fmt(view[3]),
    }
    root = ET.Element(f"{{{SVG_NS}}}svg", {**attrs, "role": "img"})
    ET.SubElement(root, f"{{{SVG_NS}}}title").text = "OODMatBench"
    if radius is not None:
        x, y, w, h = view
        rect = {"x": fmt(x), "y": fmt(y), "width": fmt(w), "height": fmt(h), "fill": FAVICON_BG}
        if radius > 0:
            rect["rx"] = fmt(radius * w)
        ET.SubElement(root, f"{{{SVG_NS}}}rect", rect)
    for el in elements:
        root.append(recolor(el, dark))
    ET.indent(root, space=" ")
    return ET.tostring(root, encoding="unicode", xml_declaration=False).encode() + b"\n"


def recolor(el: ET.Element, dark: bool) -> ET.Element:
    """A copy of `el` with `DARK` applied to fill and stroke if `dark`."""
    out = ET.Element(el.tag, dict(el.attrib))
    for k in ("fill", "stroke"):
        if dark and out.get(k) in DARK:
            out.set(k, DARK[out.attrib[k]])
    for child in el:
        out.append(recolor(child, dark))
    return out


def write(path: Path, data: bytes) -> None:
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)
        print(f"wrote {path.relative_to(HERE.parents[1])}")


def png(svg: bytes, view: Box, px: float, along: str, out: Path) -> None:
    """Render `svg` with Typst to `out`, `px` pixels along its width (`along="w"`) or height."""
    w, h = view[2], view[3]
    ppi = px / (w if along == "w" else h) * 72
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "in.svg").write_bytes(svg)
        (Path(tmp) / "in.typ").write_text(
            f"#set page(width: {fmt(w)}pt, height: {fmt(h)}pt, margin: 0pt, fill: none)\n"
            '#image("in.svg", width: 100%, height: 100%)\n'
        )
        subprocess.run(
            [
                "typst",
                "compile",
                "--root",
                tmp,
                "--ignore-system-fonts",
                "--ppi",
                f"{ppi:.6f}",
                str(Path(tmp) / "in.typ"),
                str(Path(tmp) / "out.png"),
            ],
            check=True,
        )
        write(out, (Path(tmp) / "out.png").read_bytes())


def default_font() -> Path:
    cmd = ["fc-match", "-f", "%{file}", "Lato:black"]
    return Path(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--font", type=Path, help="Lato Black TTF (default: fc-match)")
    args = parser.parse_args()
    font = args.font or default_font()
    if "Black" not in font.name:
        parser.error(f"{font} is not Lato Black; pass --font")
    shaper = Shaper(font)

    src = ET.parse(SOURCE).getroot()
    elements = [c for el in src if (c := clean(el, shaper)) is not None]
    x, y, w, h = (float(v) for v in src.attrib["viewBox"].split())
    logo_view = (x, y, w, h)

    # The mark: the D (the largest element) and everything inside its box.
    boxes = [bbox(el) for el in elements]
    d_box = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    mark = [
        el
        for el, b in zip(elements, boxes, strict=True)
        if b[0] >= d_box[0] and b[1] >= d_box[1] and b[2] <= d_box[2] and b[3] <= d_box[3]
    ]
    x0, y0, x1, y1 = d_box
    mark_view = (x0 - MARK_PAD, y0 - MARK_PAD, x1 - x0 + 2 * MARK_PAD, y1 - y0 + 2 * MARK_PAD)
    side = max(x1 - x0, y1 - y0) * (1 + 2 * FAVICON_PAD)
    fav_view = ((x0 + x1 - side) / 2, (y0 + y1 - side) / 2, side, side)

    for dark in (False, True):
        suffix = "-dark" if dark else ""
        logo = document(elements, logo_view, dark)
        write(HERE / f"logo{suffix}.svg", logo)
        png(logo, logo_view, LOGO_PX, "w", HERE / f"logo{suffix}.png")
        mk = document(mark, mark_view, dark)
        write(HERE / f"mark{suffix}.svg", mk)
        png(mk, mark_view, MARK_PX, "h", HERE / f"mark{suffix}.png")
    fav = document(mark, fav_view, dark=False, radius=FAVICON_RADIUS)
    write(HERE / "favicon.svg", fav)
    touch = document(mark, fav_view, dark=False, radius=0)
    for px in FAVICON_PX:
        png(touch if px == APPLE_TOUCH_PX else fav, fav_view, px, "w", HERE / f"favicon-{px}.png")


if __name__ == "__main__":
    main()
