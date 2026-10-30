# The site's icon: the ASCII duck's face, <(o), in Geist Mono (600) in the light theme's colours, with an orange
# beak. The letters are traced out of the font into paths, so the icon needs no font: text in an SVG favicon is
# drawn with whatever font the reader has, and in Google's results the ASCII duck came out as a smudge. Writes
# favicon.svg (rounded corners) and og/icon.svg (square, the source of apple-touch-icon.png, since iOS rounds its
# own); the PNG and favicon.ico commands are in front-end/README.md. Needs fontTools and brotli (for the woff2):
#   python3 -I front-end/og/icon.py
from pathlib import Path

from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont

HERE = Path(__file__).resolve().parent
SIZE = 64  # the viewBox
WIDTH = 0.72  # of it the letters span
PAPER, GREEN, BEAK = '#f2efe6', '#007455', '#c56a00'
# Each character and its colour.
FACE = [('<', BEAK), ('(', GREEN), ('o', GREEN), (')', GREEN)]

font = TTFont(HERE.parent / 'fonts' / 'geist-mono-600.woff2')
glyphs, cmap = font.getGlyphSet(), font.getBestCmap()
advance = font['hmtx'][cmap[ord('o')]][0]

# The letters' outline, in font units, centred in the square.
bounds = BoundsPen(glyphs)
for i, (ch, _) in enumerate(FACE):
    glyphs[cmap[ord(ch)]].draw(TransformPen(bounds, (1, 0, 0, 1, i * advance, 0)))
x0, y0, x1, y1 = bounds.bounds
s = SIZE * WIDTH / (x1 - x0)
tx, ty = SIZE / 2 - s * (x0 + x1) / 2, SIZE / 2 + s * (y0 + y1) / 2


def path(colour):
    pen = SVGPathPen(glyphs, ntos=lambda v: f'{v:.2f}'.rstrip('0').rstrip('.'))
    for i, (ch, c) in enumerate(FACE):
        if c == colour:
            glyphs[cmap[ord(ch)]].draw(TransformPen(pen, (s, 0, 0, -s, tx + s * i * advance, ty)))
    return pen.getCommands()


def svg(rx):
    corner = f' rx="{rx}"' if rx else ''
    paths = ''.join(f'<path fill="{c}" d="{path(c)}"/>' for c in dict.fromkeys(c for _, c in FACE))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE} {SIZE}">'
            f'<rect width="{SIZE}" height="{SIZE}"{corner} fill="{PAPER}"/>{paths}</svg>\n')


(HERE.parent / 'favicon.svg').write_text(svg(12))
(HERE / 'icon.svg').write_text(svg(0))
