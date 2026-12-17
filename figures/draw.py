"""Run python -m figures.draw from the repository root. Requires ReportLab and pdftoppm."""

import io
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from afm.evidence import leave_one_out, table
from afm.example import surface
from afm.sampling import reconstruct

ink, grey, green, orange, line, white = (
    "#12293a",
    "#476072",
    "#00796b",
    "#b8451d",
    "#cedbe1",
    "#ffffff",
)
out = Path(__file__).parent


def start(h):
    global c, buf
    buf = io.BytesIO()
    c = Canvas(buf, pagesize=(900, h), invariant=True)
    c.setFillColor(HexColor(white))
    c.rect(0, 0, 900, h, stroke=0, fill=1)
    c.setLineJoin(1)


def end(name):
    c.save()
    png = subprocess.check_output(
        ["pdftoppm", "-singlefile", "-png", "-r", "144", "-"], input=buf.getvalue()
    )
    Image.open(io.BytesIO(png)).convert("RGB").save(out / (name + ".png"))


def text(x, y, s, size=16, color=ink, b=True, align="left"):
    c.setFont("Helvetica-Bold" if b else "Helvetica", size)
    c.setFillColor(HexColor(color))
    {"left": c.drawString, "mid": c.drawCentredString, "right": c.drawRightString}[
        align
    ](x, y, str(s))


def stroke(points, color=ink, w=1.3, dash=()):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(w)
    c.setDash(dash)
    p = c.beginPath()
    for i, (x, y) in enumerate(points):
        (p.lineTo if i else p.moveTo)(x, y)
    c.drawPath(p)
    c.setDash([])


def dot(x, y, r=4, col=green, border=white, w=1):
    c.setFillColor(HexColor(col))
    c.setStrokeColor(HexColor(border))
    c.setLineWidth(w)
    c.circle(x, y, r, stroke=1, fill=1)


def map_curve():
    z, x = surface()
    order = np.random.default_rng(114).permutation(len(x))
    v = order[512:]
    a, p = reconstruct(x[order[:512]], x[v], 30)
    dip = x[:, 75:].min(1)
    j = np.flatnonzero(
        (dip[v] < -3.5)
        & (v % 128 > 50)
        & (v % 128 < 110)
        & (v // 128 > 18)
        & (v // 128 < 72)
    )[0]
    i = v[j]
    start(336)
    text(15, 308, "Late minimum  /  nN", 19)
    text(364, 308, "One pixel, 30 of 150 readings kept", 19)
    text(885, 308, "SIMULATION", 14, grey, True, "right")
    colors = np.array(
        [[34, 33, 87], [41, 88, 140], [16, 146, 143], [111, 196, 118], [250, 226, 112]]
    )

    def rgb(y):
        return np.array(
            [np.interp(y, np.linspace(-4.2, -0.6, 5), ch) for ch in colors.T],
            dtype="uint8",
        ).T

    im = Image.fromarray(rgb(dip).reshape(128, 128, 3)).resize(
        (512, 512), Image.Resampling.NEAREST
    )
    c.drawImage(ImageReader(im), 15, 50, 238, 238)
    scale = Image.fromarray(rgb(np.linspace(-0.6, -4.2, 512))[:, None])
    c.drawImage(ImageReader(scale), 263, 50, 11, 238)
    for val in [-4, -3, -2, -1]:
        text(280, 45 + (val + 4.2) * 238 / 3.6, val, 15, grey, False)
    text(15, 19, "128 × 128 simulated pixels", 16, grey, False)
    X = lambda t: 366 + t * 7.95
    Y = lambda t: 154 + t * 22
    for t in [-4, -2, 0, 2, 4]:
        stroke([(366, Y(t)), (875, Y(t))], grey if t == 0 else line, 0.9)
        text(353, Y(t) - 5, t, 15, grey, False, "right")
    text(361, 273, "Force (nN)", 15, grey)
    for t in [0, 16, 32, 48, 64]:
        text(X(t), 43, t, 15, grey, False, "mid")
    text(620, 14, "Nominal probe travel (nm)", 16, grey, False, "mid")
    stroke(zip(X(z), Y(x[i])), ink, 3.6)
    stroke(zip(X(z), Y(p[j])), white, 2.7, (6, 4))
    stroke(zip(X(z), Y(p[j])), green, 2, (6, 4))
    for k in a:
        dot(X(z[k]), Y(x[i, k]), 3.5, green)
    u = 15 + 238 * ((i % 128) + 0.5) / 128
    t = 288 - 238 * ((i // 128) + 0.5) / 128
    dot(u, t, 7, ink, white, 2)
    stroke([(u + 7, t), (257, t), (257, 298), (350, 298)], white, 2.2)
    stroke([(u + 7, t), (257, t), (257, 298), (350, 298)], ink, 1.1, (3, 3))
    text(409, 245, "Maximum force", 16, ink)
    k = x[i].argmax()
    stroke([(405, 249), (X(z[k]) + 5, Y(x[i, k]))], ink)
    k = x[i, 75:].argmin() + 75
    stroke([(X(z[k]) + 6, Y(x[i, k])), (617, 85)], orange)
    text(621, 80, "Late minimum", 16, orange)
    for y, label, col, ds in [
        (271, "Original", ink, ()),
        (245, "Rebuilt", green, (6, 4)),
        (219, "Kept", green, ()),
    ]:
        if label == "Kept":
            dot(735, y)
        else:
            stroke([(719, y), (751, y)], col, 2.5, ds)
        text(761, y - 5, label, 16, ink, False)
    end("one-pixel")


def sampling():
    start(252)
    text(14, 221, "Readings", 17)
    text(152, 221, "Curves within all four limits (%)", 19)
    text(625, 221, "Late minimum off by > 0.10 nN", 17)
    for x0 in (154, 642):
        for dx, label, col in [(0, "Uniform", grey), (109, "Adaptive", green)]:
            dot(x0 + dx, 191, 5, col)
            text(x0 + dx + 11, 186, label, 15, col)
    X = lambda f: 154 + (f - 50) * 7.45
    for v in range(50, 101, 10):
        stroke([(X(v), 31), (X(v), 169)], line, 0.8)
        text(X(v), 11, v, 14, grey, False, "mid")
    stroke([(594, 10), (594, 232)], line)
    for y, k in zip([145, 98, 51], [30, 50, 75]):
        text(14, y - 6, f"{k} / 150", 18)
        row = {r["method"]: r for r in table("map") if int(r["k"]) == k}
        data = [row[n] for n in ["uniform", "adaptive"]]
        lo, h = [100 * (1 - int(r["failed"]) / int(r["n"])) for r in data]
        stroke([(X(lo), y), (X(h), y)], green, 2)
        for val, dx, col, align, r, xx in zip(
            [lo, h], [-10, 10], [grey, green], ["right", "left"], data, [686, 804]
        ):
            dot(X(val), y, 5.6, col)
            text(X(val) + dx, y - 6, f"{val:.2f}", 17, col, True, align)
            text(
                xx,
                y - 6,
                "%.2f%%" % (100 * int(r["dip_failed"]) / int(r["n"])),
                18,
                col,
                True,
                "mid",
            )
    end("sampling")


def properties():
    start(270)
    f, y, z = np.array([[float(v) for v in r.values()] for r in table("properties")]).T
    text(15, 243, "Scan medians  /  nN", 18)
    dot(475, 249, 5, ink)
    text(488, 243, "Measured", 16)
    dot(599, 249, 5, white, orange, 2)
    text(612, 243, "Predicted from other frequencies", 16, orange)
    for x0, vals, title, ticks in [
        (65, y, "Maximum force", [4.6, 4.8, 5, 5.2]),
        (510, z, "Late minimum", [-2, -1, 0, 1, 2]),
    ]:
        text(x0, 203, title, 18)
        pred = leave_one_out(f, vals)
        text(
            x0 + 346,
            203,
            f"MAE {np.abs(pred - vals).mean():.3f} nN",
            16,
            grey,
            True,
            "right",
        )
        Y = lambda v, ticks=ticks: 53 + 121 * (v - ticks[0]) / (ticks[-1] - ticks[0])
        for v in ticks:
            stroke([(x0, Y(v)), (x0 + 346, Y(v))], line)
            text(x0 - 10, Y(v) - 5, v, 15, grey, False, "right")
        for i, h in enumerate(f):
            u = x0 + 36 + i * 91
            stroke([(u, Y(pred[i])), (u, Y(vals[i]))], grey, 1.7)
            dot(u, Y(vals[i]), 5.4, ink)
            dot(u, Y(pred[i]), 5.6, white, orange, 2.3)
            text(u, 15, str(int(h)) + " kHz", 15, grey, False, "mid")
    end("properties")


def paired():
    start(298)
    text(15, 270, "Late minimum within tolerance (%)", 18)
    text(533, 270, "Whole curve across 65,536 pixels", 18)
    rows = [r for r in table("paired") if r["k"] == "30"]
    X = lambda x: 54 + 410 * x / 0.25
    Y = lambda v: 66 + (v - 40) * 2.6
    for v in range(40, 101, 20):
        stroke([(54, Y(v)), (464, Y(v))], line, 1)
        text(43, Y(v) - 5, v, 15, grey, False, "right")
    for tick in [0, 0.05, 0.1, 0.15, 0.2, 0.25]:
        text(
            X(tick),
            41,
            f"{tick:.2f}",
            15,
            ink if tick == 0.1 else grey,
            tick == 0.1,
            "mid",
        )
    stroke([(X(0.10), 60), (X(0.1), 228)], ink, 1, (3, 3))
    text(X(0.10), 235, "Study limit", 14, ink, True, "mid")
    text(260, 11, "Allowed error in the late minimum (nN)", 16, grey, False, "mid")
    for key, col, label, tx, ty in [
        ("uniform_only", grey, "Uniform", 305, 146),
        ("adaptive_only", green, "Adaptive", 62, 200),
    ]:
        pts = [
            (X(float(r["criterion"])), Y(100 * (int(r["both"]) + int(r[key])) / 65536))
            for r in rows[1:-1]
        ]
        stroke(pts, col, 2.1, () if col == green else (5, 3))
        for x, y in pts:
            dot(x, y, 4.1, col)
        text(tx, ty, label, 16, col)
    stroke([(497, 19), (497, 277)], line)
    text(534, 235, "Passed all four limits", 15, grey, False)
    text(881, 235, "Pixels", 15, grey, False, "right")
    for y, key, lab, col in zip(
        [194, 151, 108, 65],
        ["both", "adaptive_only", "uniform_only", "neither"],
        ["Both methods", "Adaptive only", "Uniform only", "Neither method"],
        [ink, green, grey, ink],
    ):
        stroke([(533, y + 25), (882, y + 25)], line, 0.8)
        text(534, y, lab, 18, col, key == "adaptive_only")
        text(881, y, format(int(rows[0][key]), ","), 19, col, True, "right")
    text(534, 16, "30 readings per curve for both methods", 16, grey, False)
    end("paired")


if __name__ == "__main__":
    map_curve()
    sampling()
    properties()
    paired()
