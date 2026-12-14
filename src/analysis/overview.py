"""The method pictorial: designer, level, AI agent, Bayesian inference and the LLM proposer.

A minimal loop drawn as SVG, with a real designed level and real candidate levels inside it. The
file is self-contained (it renders in a browser or a README); a dot travels the loop (SMIL, paused
for readers who prefer reduced motion).
"""

from xml.sax.saxutils import escape

GRID = 9
W, H = 980, 470

STYLE = """
.ov-bg{fill:#ffffff}
.ov-card{fill:#ffffff;stroke:#dee2e6;stroke-width:1.5}
.ov-title{fill:#212529;font:600 16px Inter,"Helvetica Neue",Helvetica,Arial,sans-serif}
.ov-sub{fill:#495057;font:13px Inter,"Helvetica Neue",Helvetica,Arial,sans-serif}
.ov-math{fill:#343a40;font:italic 400 15px "Latin Modern Roman","CMU Serif",Georgia,"Times New Roman",serif}
.ov-edge{fill:#495057;font:italic 13px Inter,"Helvetica Neue",Helvetica,Arial,sans-serif}
.ov-arrow{fill:none;stroke:#495057;stroke-width:1.8;stroke-linecap:round}
.ov-arrow-llm{fill:none;stroke:#e0779f;stroke-width:1.8;stroke-linecap:round}
.ov-dash{stroke-dasharray:7 6}
.ov-head{fill:#495057}.ov-head-llm{fill:#e0779f}
.ov-floor{fill:#f8f9fa}.ov-floor2{fill:#f1f3f5}.ov-wall{fill:#495057}.ov-goal{fill:#40c057}
.ov-lava{fill:#fd7e14}.ov-coin{fill:#f2b632;stroke:#a87612;stroke-width:.8}.ov-key{fill:#e8a13a}
.ov-door{fill:#8d6e4a}.ov-line{fill:none;stroke:#e9ecef;stroke-width:.8}
.ov-path{fill:none;stroke:#212529;stroke-width:2.6;stroke-linecap:round;stroke-linejoin:round}
.ov-path-case{fill:none;stroke:#ffffff;stroke-width:5.5;stroke-linecap:round;stroke-linejoin:round}
.ov-pick{fill:none;stroke:#4a68c0;stroke-width:2.5}
.ov-robot{fill:#495057}.ov-robot-dark{fill:#343a40}.ov-face{fill:#2b3035}
.ov-eye{fill:#c3cff2}.ov-pupil{fill:#4a68c0}.ov-mouth{fill:none;stroke:#adb5bd;stroke-width:2;stroke-linecap:round}
.ov-antenna{stroke:#495057;stroke-width:3;stroke-linecap:round}.ov-light{fill:#e0779f}.ov-chest{fill:#c3cff2}
.ov-bar{fill:#c3cff2;stroke:#4a68c0;stroke-width:1.2}.ov-bar-top{fill:#4a68c0;stroke:#33509f;stroke-width:1.2}
.ov-check{fill:#ffffff;stroke:#495057;stroke-width:1.6}
.ov-editor{fill:#f8f9fa;stroke:#dee2e6;stroke-width:1.2}.ov-editor-bar{fill:#f1f3f5}
.ov-src{fill:#343a40;font:10.5px "SFMono-Regular",Menlo,Consolas,"Liberation Mono",monospace;white-space:pre}
.ov-kw{fill:#33509f;font-weight:600}.ov-fn{fill:#b8466f}.ov-dot1{fill:#e0779f}.ov-dot2{fill:#c98f2e}.ov-dot3{fill:#3fb0a3}
.ov-spark{fill:#e0779f}
.ov-token{fill:#4a68c0}.ov-token-llm{fill:#e0779f}
"""

TILE_CLASS = {"w": "ov-wall", "g": "ov-goal", "D": "ov-door", "L": "ov-lava"}


def _level(x0: float, y0: float, cell: float, code: str, start=None, path=None, lines=True) -> list[str]:
    out = []
    for i, symbol in enumerate(code):
        r, c = divmod(i, GRID)
        x, y = x0 + c * cell, y0 + r * cell
        tile_class = TILE_CLASS.get(symbol, "ov-floor" if (r + c) % 2 else "ov-floor2")
        out.append(f'<rect class="{tile_class}" x="{x:.1f}" y="{y:.1f}" width="{cell:.1f}" height="{cell:.1f}"/>')
        if lines and symbol in ".kc":
            out.append(
                f'<rect class="ov-line" x="{x + 0.4:.1f}" y="{y + 0.4:.1f}" width="{cell - 0.8:.1f}" height="{cell - 0.8:.1f}"/>'
            )
        m = cell / 2
        if symbol == "c":
            out.append(f'<circle class="ov-coin" cx="{x + m:.1f}" cy="{y + m:.1f}" r="{cell * 0.27:.1f}"/>')
        elif symbol == "k":
            out.append(f'<circle class="ov-key" cx="{x + m:.1f}" cy="{y + m:.1f}" r="{cell * 0.22:.1f}"/>')
    if path and len(path) > 1:
        d = "".join(
            f"{'L' if j else 'M'}{x0 + (p % GRID + 0.5) * cell:.1f} {y0 + (p // GRID + 0.5) * cell:.1f}"
            for j, p in enumerate(path)
        )
        out.append(f'<path class="ov-path-case" d="{d}"/><path class="ov-path" d="{d}"/>')
    if start is not None:
        out.append(
            f'<circle class="ov-path" cx="{x0 + (start[1] + 0.5) * cell:.1f}" cy="{y0 + (start[0] + 0.5) * cell:.1f}" '
            f'r="{cell * 0.28:.1f}"/>'
        )
    return out


def _arrow(d: str, cls: str = "ov-arrow", dashed: bool = False, head: str = "ov-head", ident: str | None = None) -> str:
    marker = "url(#ov-head-llm)" if head == "ov-head-llm" else "url(#ov-head)"
    extra = " ov-dash" if dashed else ""
    ident = f' id="{ident}"' if ident else ""
    return f'<path{ident} class="{cls}{extra}" d="{d}" marker-end="{marker}"/>'


def _text(x: float, y: float, value: str, cls: str, anchor: str = "middle") -> str:
    return f'<text class="{cls}" x="{x}" y="{y}" text-anchor="{anchor}">{escape(value)}</text>'


def overview_svg(level: str, start: list[int], path: list[int], thumbnails: list[str]) -> str:
    """The pictorial, given the featured level (with the agent's path) and six candidate levels."""
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" class="ov" viewBox="0 0 {W} {H}" role="img" '
        'aria-label="The loop: a designer picks the most informative level, the AI agent plays it, '
        'Bayesian inference updates the belief over programs, and an LLM proposes new programs when none fits.">',
        f"<style>{STYLE}</style>",
        f'<rect class="ov-bg" width="{W}" height="{H}" rx="12"/>',
        "<defs>"
        '<marker id="ov-head" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path class="ov-head" d="M0 0L10 5L0 10z"/></marker>'
        '<marker id="ov-head-llm" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        '<path class="ov-head-llm" d="M0 0L10 5L0 10z"/></marker></defs>',
    ]

    # designer: candidate levels, one picked
    parts.append('<rect class="ov-card" x="40" y="160" width="200" height="170" rx="18"/>')
    parts.append(_text(140, 190, "Designer", "ov-title"))
    for i, code in enumerate(thumbnails[:6]):
        r, c = divmod(i, 3)
        x, y = 68 + c * 50, 208 + r * 50
        picked = i == 4
        parts.append(f'<g opacity="{1 if picked else 0.42}">' + "".join(_level(x, y, 4.4, code, lines=False)) + "</g>")
        if picked:
            parts.append(
                f'<rect class="ov-pick" x="{x - 3}" y="{y - 3}" width="{4.4 * 9 + 6:.1f}" height="{4.4 * 9 + 6:.1f}" rx="5"/>'
            )
    parts.append(_text(140, 318, "argmax EIG", "ov-math"))

    # the designed level the agent plays
    parts.append('<rect class="ov-card" x="390" y="14" width="200" height="214" rx="18"/>')
    parts.append(_text(490, 42, "Designed level", "ov-title"))
    parts.extend(_level(490 - 4.5 * 17, 58, 17, level, start=start, path=path))

    # the AI agent: a small robot
    parts.append('<rect class="ov-card" x="740" y="160" width="200" height="170" rx="18"/>')
    parts.append(_text(840, 190, "AI agent", "ov-title"))
    parts.append(
        '<line class="ov-antenna" x1="840" y1="212" x2="840" y2="226"/>'
        '<circle class="ov-light" cx="840" cy="209" r="5"/>'
        '<rect class="ov-robot" x="799" y="240" width="8" height="20" rx="3"/>'
        '<rect class="ov-robot" x="873" y="240" width="8" height="20" rx="3"/>'
        '<rect class="ov-robot-dark" x="805" y="224" width="70" height="52" rx="14"/>'
        '<rect class="ov-face" x="814" y="233" width="52" height="34" rx="9"/>'
        '<circle class="ov-eye" cx="829" cy="247" r="7"/><circle class="ov-pupil" cx="830" cy="248" r="3.4"/>'
        '<circle class="ov-eye" cx="851" cy="247" r="7"/><circle class="ov-pupil" cx="852" cy="248" r="3.4"/>'
        '<path class="ov-mouth" d="M832 259q8 5 16 0"/>'
        '<rect class="ov-robot" x="833" y="276" width="14" height="6" rx="2"/>'
        '<rect class="ov-robot-dark" x="814" y="282" width="52" height="30" rx="10"/>'
        '<rect class="ov-robot" x="803" y="286" width="9" height="20" rx="4.5"/>'
        '<rect class="ov-robot" x="868" y="286" width="9" height="20" rx="4.5"/>'
        '<circle class="ov-chest" cx="840" cy="297" r="5"/>'
    )

    # Bayesian inference: posterior over programs and the predictive check
    parts.append('<rect class="ov-card" x="390" y="268" width="200" height="182" rx="18"/>')
    parts.append(_text(490, 296, "Bayesian inference", "ov-title"))
    heights = [16, 30, 92, 22, 12, 40]
    for i, h in enumerate(heights):
        cls = "ov-bar-top" if i == 2 else "ov-bar"
        parts.append(f'<rect class="{cls}" x="{418 + i * 20}" y="{420 - h}" width="13" height="{h}" rx="3"/>')
    parts.append('<path class="ov-check" d="M552 352l20 20l-20 20l-20-20z"/>')
    parts.append(_text(552, 377, "e*", "ov-math"))
    parts.append(_text(470, 440, "p(m | 𝒟)", "ov-math"))

    # LLM proposer: an editor window with a program it wrote, marked by a sparkle
    parts.append('<rect class="ov-card" x="40" y="344" width="200" height="120" rx="18"/>')
    parts.append(_text(140, 369, "LLM proposer", "ov-title"))
    parts.append(
        '<rect class="ov-editor" x="54" y="380" width="172" height="72" rx="7"/>'
        '<path class="ov-editor-bar" d="M54.6 387a6.4 6.4 0 0 1 6.4-6.4h158a6.4 6.4 0 0 1 6.4 6.4v5.4h-170.8z"/>'
        '<circle class="ov-dot1" cx="64" cy="387" r="2.6"/><circle class="ov-dot2" cx="72" cy="387" r="2.6"/>'
        '<circle class="ov-dot3" cx="80" cy="387" r="2.6"/>'
    )
    code = [
        ('<tspan class="ov-kw">def</tspan> <tspan class="ov-fn">policy</tspan>(s, mem):', 409),
        ("  h = turn_left(mem)", 424),
        ('  <tspan class="ov-kw">return</tspan> step(s, h)', 439),
    ]
    parts.extend(f'<text class="ov-src" x="62" y="{y}" xml:space="preserve">{line}</text>' for line, y in code)
    star = "M0 -9 Q1.6 -1.6 9 0 Q1.6 1.6 0 9 Q-1.6 1.6 -9 0 Q-1.6 -1.6 0 -9Z"
    parts.append(
        f'<path class="ov-spark" transform="translate(222 381)" d="{star}"/>'
        f'<path class="ov-spark" transform="translate(209 372) scale(.5)" d="{star}" opacity=".8"/>'
    )

    # the loop
    loop = [
        "M240 215 C300 160 330 120 384 120",
        "M596 120 C690 120 760 120 790 154",
        "M840 336 C840 400 700 392 596 380",
        "M384 330 C330 330 300 300 246 286",
    ]
    parts.append(_arrow(loop[0]) + _text(300, 140, "design", "ov-edge"))
    parts.append(_arrow(loop[1]) + _text(700, 108, "play", "ov-edge"))
    parts.append(_arrow(loop[2]) + _text(748, 416, "trajectory", "ov-edge"))
    parts.append(_arrow(loop[3]) + _text(318, 296, "posterior", "ov-edge"))
    parts.append(_arrow("M384 392 C330 392 300 392 246 392", "ov-arrow-llm", dashed=True, head="ov-head-llm"))
    parts.append(_text(316, 384, "misfit", "ov-edge"))
    parts.append(_arrow("M246 428 C300 428 330 428 384 428", "ov-arrow-llm", head="ov-head-llm"))
    parts.append(_text(316, 448, "new programs", "ov-edge"))

    # tokens travelling the loops
    main = (
        "M240 215 C300 160 330 120 384 120 L596 120 C690 120 760 120 790 154 L840 336 "
        "C840 400 700 392 596 380 L384 330 C330 330 300 300 246 286 Z"
    )
    parts.append(
        f'<circle class="ov-token" r="6"><animateMotion dur="9s" repeatCount="indefinite" path="{main}"/></circle>'
    )
    side = "M384 392 C330 392 300 392 246 392 L246 428 C300 428 330 428 384 428"
    parts.append(
        '<circle class="ov-token-llm" r="5" opacity="0"><animateMotion dur="9s" begin="4.5s" repeatCount="indefinite" '
        f'path="{side}"/><animate attributeName="opacity" dur="9s" begin="4.5s" repeatCount="indefinite" '
        'values="1;1;0;0" keyTimes="0;.45;.5;1"/></circle>'
    )
    parts.append("</svg>")
    return "\n".join(parts)
