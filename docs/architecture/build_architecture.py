"""Génère le schéma d'architecture globale du projet (docs/architecture.png).

Le schéma est construit en SVG (logos embarqués en base64), puis rendu en PNG
avec Google Chrome en mode headless.

Usage :
    uv run python docs/architecture/build_architecture.py
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGOS = HERE / "logos"
HTML_OUT = HERE / "architecture.html"
PNG_OUT = HERE.parent / "architecture.png"

W, H = 1600, 980
SCALE = 2  # PNG final : 3200 x 1960

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "chromium",
    "chromium-browser",
]

# Palette
INK = "#0F172A"
MUTED = "#475569"
SOFT = "#94A3B8"
LINE = "#E2E8F0"
GREEN = "#059669"
BLUE = "#2563EB"
VIOLET = "#7C3AED"
TEAL = "#0891B2"
ORANGE = "#EA580C"

TINT = {
    GREEN: "#ECFDF5",
    BLUE: "#EFF6FF",
    VIOLET: "#F5F3FF",
    TEAL: "#ECFEFF",
    ORANGE: "#FFF7ED",
}

# Icônes au trait (style Lucide, viewBox 24x24)
ICONS = {
    "ocr": [
        "M3 7V5a2 2 0 0 1 2-2h2",
        "M17 3h2a2 2 0 0 1 2 2v2",
        "M21 17v2a2 2 0 0 1-2 2h-2",
        "M7 21H5a2 2 0 0 1-2-2v-2",
        "M7 8h8",
        "M7 12h10",
        "M7 16h6",
    ],
    "zoom": [
        "M19 11a8 8 0 1 1-16 0a8 8 0 1 1 16 0",
        "m21 21-4.3-4.3",
        "M11 8v6",
        "M8 11h6",
    ],
    "table": [
        "M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z",
        "M3 9h18",
        "M3 15h18",
        "M9 3v18",
        "M15 3v18",
    ],
    "search": [
        "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z",
        "M14 2v6h6",
        "M14 14.5a2.5 2.5 0 1 1-5 0a2.5 2.5 0 1 1 5 0",
        "M13.3 16.3 15.5 18.5",
    ],
    "shield": [
        "M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z",
        "m9 12 2 2 4-4",
    ],
    "loop": [
        "M21 12a9 9 0 0 0-9-9 9.75 9.75 0 0 0-6.74 2.74L3 8",
        "M3 3v5h5",
        "M3 12a9 9 0 0 0 9 9 9.75 9.75 0 0 0 6.74-2.74L21 16",
        "M16 16h5v5",
    ],
    "layers": [
        "m12 2 10 5-10 5L2 7z",
        "m2 17 10 5 10-5",
        "m2 12 10 5 10-5",
    ],
    "gauge": ["m12 14 4-4", "M3.34 19a10 10 0 1 1 17.32 0"],
    "db": [
        "M21 5c0 1.66-4 3-9 3S3 6.66 3 5s4-3 9-3 9 1.34 9 3",
        "M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5",
        "M3 12c0 1.66 4 3 9 3s9-1.34 9-3",
    ],
    "chart": ["M3 3v18h18", "M18 17V9", "M13 17V5", "M8 17v-3"],
    "sliders": [
        "M21 4h-7",
        "M10 4H3",
        "M21 12h-9",
        "M8 12H3",
        "M21 20h-5",
        "M12 20H3",
        "M14 2v4",
        "M8 10v4",
        "M16 18v4",
    ],
    "play": ["M6 3 20 12 6 21z"],
    "doc": [
        "M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z",
        "M14 2v6h6",
        "M16 13H8",
        "M16 17H8",
        "M10 9H8",
    ],
    "plug": [
        "M12 22v-5",
        "M9 8V2",
        "M15 8V2",
        "M18 8v5a4 4 0 0 1-4 4h-4a4 4 0 0 1-4-4V8z",
    ],
    "user": [
        "M16 7a4 4 0 1 1-8 0a4 4 0 1 1 8 0",
        "M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2",
    ],
    "braces": [
        "M8 3H7a2 2 0 0 0-2 2v5a2 2 0 0 1-2 2 2 2 0 0 1 2 2v5a2 2 0 0 0 2 2h1",
        "M16 21h1a2 2 0 0 0 2-2v-5a2 2 0 0 1 2-2 2 2 0 0 1-2-2V5a2 2 0 0 0-2-2h-1",
    ],
    "image": [
        "M5 3h14a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z",
        "M11 9a2 2 0 1 1-4 0a2 2 0 1 1 4 0",
        "m21 15-3.1-3.1a2 2 0 0 0-2.8 0L6 21",
    ],
    "timer": [
        "M20 13a8 8 0 1 1-16 0a8 8 0 1 1 16 0",
        "M12 9v4l2 2",
        "M10 2h4",
    ],
    "zap": ["M13 2 3 14h9l-1 8 10-12h-9l1-8z"],
    "check": [
        "M22 12a10 10 0 1 1-20 0a10 10 0 1 1 20 0",
        "m9 12 2 2 4-4",
    ],
}

# Logos simple-icons : couleur de marque
BRAND = {
    "python": "#3776AB",
    "nvidia": "#76B900",
    "huggingface": "#FF9D00",
    "pytorch": "#EE4C2C",
    "ruff": "#30173D",
    "yaml": "#CB171E",
}


# --------------------------------------------------------------------------- #
# Primitives SVG
# --------------------------------------------------------------------------- #
def t(x, y, s, size=12, color=INK, weight=400, anchor="start", mono=False):
    family = ' font-family="var(--mono)"' if mono else ""
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
        f'font-weight="{weight}" text-anchor="{anchor}"{family}>{escape(s)}</text>'
    )


def rect(x, y, w, h, fill="#FFFFFF", stroke=LINE, r=10, sw=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>'
    )


def icon(name, x, y, size=20, color=INK, sw=1.8):
    k = size / 24
    paths = "".join(f'<path d="{d}"/>' for d in ICONS[name])
    return (
        f'<g transform="translate({x} {y}) scale({k})" fill="none" '
        f'stroke="{color}" stroke-width="{sw / k * k}" stroke-linecap="round" '
        f'stroke-linejoin="round">{paths}</g>'
    )


def icon_badge(name, x, y, color, size=30):
    """Icône dans une pastille teintée."""
    pad = size * 0.2
    return rect(x, y, size, size, fill=TINT[color], stroke="none", r=8) + icon(
        name, x + pad, y + pad, size - 2 * pad, color
    )


def simple_icon(name, x, y, size=20, color=None):
    svg = (LOGOS / f"{name}.svg").read_text()
    d = re.search(r'<path d="([^"]+)"', svg).group(1)
    k = size / 24
    return (
        f'<g transform="translate({x} {y}) scale({k})">'
        f'<path d="{d}" fill="{color or BRAND[name]}"/></g>'
    )


def png_logo(name, x, y, w, h):
    data = base64.b64encode((LOGOS / f"{name}.png").read_bytes()).decode()
    return (
        f'<image x="{x}" y="{y}" width="{w}" height="{h}" '
        f'preserveAspectRatio="xMidYMid meet" '
        f'href="data:image/png;base64,{data}"/>'
    )


def arrow(d, color=INK, dash=None, sw=1.6, both=False):
    marker = {
        INK: "a-ink",
        BLUE: "a-blue",
        ORANGE: "a-orange",
        TEAL: "a-teal",
        VIOLET: "a-violet",
    }[color]
    da = f' stroke-dasharray="{dash}"' if dash else ""
    start = f' marker-start="url(#{marker}-s)"' if both else ""
    return (
        f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{da} '
        f'marker-end="url(#{marker})"{start} stroke-linecap="round"/>'
    )


def label_pill(x, y, s, color, size=10.5):
    w = len(s) * size * 0.56 + 14
    return rect(x - w / 2, y - 11, w, 18, fill="#FFFFFF", stroke=color, r=9) + t(
        x, y + 2, s, size, color, 600, "middle"
    )


def panel(x, y, w, h, num, title, color, tag=None):
    out = [
        rect(x, y, w, h, fill="#FFFFFF", stroke=LINE, r=16, sw=1.2),
        f'<rect x="{x}" y="{y}" width="{w}" height="5" rx="2.5" fill="{color}"/>',
        f'<circle cx="{x + 30}" cy="{y + 34}" r="13" fill="{color}"/>',
        t(x + 30, y + 39, str(num), 13, "#FFFFFF", 700, "middle"),
        t(x + 52, y + 40, title, 16.5, INK, 700),
    ]
    if tag:
        out.append(t(x + w - 20, y + 39, tag, 11.5, SOFT, 500, "end"))
    return "".join(out)


def card(x, y, w, h, title, lines, color, icon_name=None, sub=None, bullets=True):
    out = [rect(x, y, w, h, fill="#FFFFFF", stroke=LINE, r=10)]
    tx = x + 14
    if icon_name:
        out.append(icon_badge(icon_name, x + 12, y + 12, color))
        tx = x + 52
    out.append(t(tx, y + 27 if not sub else y + 24, title, 13.5, INK, 700))
    if sub:
        out.append(t(tx, y + 39, sub, 10.5, color, 600, mono=True))
    ly = y + 64
    for line in lines:
        if bullets:
            out.append(f'<circle cx="{x + 18}" cy="{ly - 4}" r="2.2" fill="{color}"/>')
            out.append(t(x + 28, ly, line, 11.5, MUTED))
        else:
            out.append(t(x + 14, ly, line, 11.5, MUTED))
        ly += 19
    return "".join(out)


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
def header():
    out = [
        t(40, 50, "docagent_kv", 28, INK, 800),
        t(222, 50, "· architecture globale", 28, SOFT, 400),
        t(
            40,
            78,
            "Agent VLM multimodal pour le traitement de documents, "
            "puis serving optimisé pour la réutilisation du KV cache entre les "
            "étapes de l'agent",
            13.5,
            MUTED,
        ),
    ]
    # Légende
    lx, ly = 1190, 30
    out.append(rect(lx, ly, 370, 58, fill="#FFFFFF", stroke=LINE, r=10))
    items = [
        (INK, None, "requêtes / réponses"),
        (BLUE, "5 4", "traces (asynchrone)"),
        (ORANGE, "5 4", "replay Phase 2"),
    ]
    for i, (c, dash, s) in enumerate(items):
        cx = lx + 16 + (i % 2) * 180
        cy = ly + 20 + (i // 2) * 20
        out.append(arrow(f"M{cx} {cy} H{cx + 30}", c, dash))
        out.append(t(cx + 40, cy + 4, s, 11.5, MUTED))
    return "".join(out)


def data_panel():
    x, y, w, h = 40, 108, 240, 510
    out = [panel(x, y, w, h, 1, "Données", GREEN)]
    out.append(simple_icon("huggingface", x + 18, y + 62, 20))
    out.append(t(x + 46, y + 72, "Hugging Face Datasets", 12.5, INK, 600))
    out.append(t(x + 46, y + 87, "benchmarks publics", 11, SOFT))
    chips = [
        ("DocVQA", "QA"),
        ("MP-DocVQA", "multi-page"),
        ("InfographicVQA", "QA"),
        ("FUNSD", "formulaires"),
        ("CORD", "reçus"),
    ]
    cy = y + 104
    for name, kind in chips:
        out.append(rect(x + 18, cy, w - 36, 30, fill=TINT[GREEN], stroke="none", r=8))
        out.append(t(x + 30, cy + 19.5, name, 12, INK, 600))
        out.append(t(x + w - 30, cy + 19.5, kind, 10.5, GREEN, 600, "end"))
        cy += 37
    out.append(
        card(
            x + 18,
            y + 300,
            w - 36,
            96,
            "Ingestion",
            ["PDF / images → pages", "licences vérifiées"],
            GREEN,
            "doc",
            sub="make download_data",
        )
    )
    out.append(
        card(
            x + 18,
            y + 406,
            w - 36,
            90,
            "Page store",
            ["images + OCR en cache", "clé = hash de page"],
            GREEN,
            "db",
        )
    )
    return "".join(out)


def tool_tile(x, y, name, l1, l2, ic):
    w, h = 110, 116
    return "".join(
        [
            rect(x, y, w, h, fill="#FFFFFF", stroke=LINE, r=10),
            icon_badge(ic, x + w / 2 - 17, y + 12, BLUE, 34),
            t(x + w / 2, y + 66, name, 12.5, INK, 700, "middle"),
            t(x + w / 2, y + 84, l1, 10.5, MUTED, 400, "middle"),
            t(x + w / 2, y + 99, l2, 10.5, MUTED, 400, "middle"),
        ]
    )


def agent_panel():
    x, y, w, h = 320, 108, 640, 510
    out = [
        panel(
            x, y, w, h, 2, "Agent documentaire", BLUE, "Phase 1 · ReAct sans framework"
        )
    ]
    # Orchestrateur
    out.append(
        card(
            340,
            160,
            290,
            120,
            "Orchestrateur ReAct",
            [
                "pensée → appel d'outil JSON → obs.",
                "budget de pas, conditions d'arrêt",
                "sorties validées (schémas Pydantic)",
            ],
            BLUE,
            "loop",
            sub="make run_agent",
        )
    )
    # Context builder
    cx, cy = 650, 160
    out.append(rect(cx, cy, 290, 120, fill="#FFFFFF", stroke=LINE, r=10))
    out.append(icon_badge("layers", cx + 12, cy + 12, BLUE))
    out.append(t(cx + 52, cy + 24, "Context builder", 13.5, INK, 700))
    out.append(t(cx + 52, cy + 39, "ordre pensé pour le cache", 10.5, BLUE, 600))
    segs = [
        ("system", 46, "#1D4ED8", "#FFFFFF"),
        ("outils", 46, "#2563EB", "#FFFFFF"),
        ("pages (img)", 80, "#3B82F6", "#FFFFFF"),
        ("résultats", 56, "#DBEAFE", "#1E3A8A"),
        ("notes", 38, "#EFF6FF", "#1E3A8A"),
    ]
    sx = cx + 12
    for name, sw_, fill, fg in segs:
        out.append(
            f'<rect x="{sx}" y="{cy + 58}" width="{sw_ - 2}" height="24" rx="4" '
            f'fill="{fill}"/>'
        )
        out.append(t(sx + (sw_ - 2) / 2, cy + 74, name, 10, fg, 600, "middle"))
        sx += sw_
    out.append(
        f'<path d="M{cx + 12} {cy + 90} h{136} M{cx + 162} {cy + 90} h{94}" '
        f'stroke="{SOFT}" stroke-width="1"/>'
    )
    out.append(t(cx + 12, cy + 106, "préfixe stable → hit", 10.5, BLUE, 600))
    out.append(t(cx + 266, cy + 106, "suffixe dynamique", 10.5, MUTED, 400, "end"))

    # Outils
    out.append(rect(340, 298, 600, 162, fill=TINT[BLUE], stroke="#BFDBFE", r=12))
    out.append(t(354, 318, "Registre d'outils", 12.5, INK, 700))
    out.append(
        t(926, 318, "appels indépendants exécutés en parallèle", 11, BLUE, 500, "end")
    )
    tiles = [
        ("OCR", "texte +", "bounding boxes", "ocr"),
        ("Crop / Zoom", "région renvoyée", "en haute réso.", "zoom"),
        ("Tables", "extraction", "structurée", "table"),
        ("Recherche", "dans tout le", "document", "search"),
        ("Cohérence", "totaux, dates,", "réf. croisées", "shield"),
    ]
    tx = 352
    for name, l1, l2, ic in tiles:
        out.append(tool_tile(tx, 332, name, l1, l2, ic))
        tx += 118

    # Confiance
    out.append(rect(340, 478, 400, 124, fill="#FFFFFF", stroke=LINE, r=10))
    out.append(icon_badge("gauge", 352, 490, BLUE))
    out.append(t(392, 506, "Confiance & escalade", 13.5, INK, 700))
    out.append(t(392, 521, "score par champ et par trajectoire", 10.5, BLUE, 600))
    out.append(t(354, 548, "Calibration mesurée : ECE, risque–couverture", 11.5, MUTED))
    pills = [
        ("≥ seuil : répondre", GREEN),
        ("retry / vérifier", "#D97706"),
        ("< seuil : humain", "#DC2626"),
    ]
    px = 354
    for s, c in pills:
        pw = len(s) * 6.1 + 18
        out.append(
            f'<rect x="{px}" y="566" width="{pw}" height="22" rx="11" '
            f'fill="{c}" fill-opacity="0.1"/>'
        )
        out.append(t(px + pw / 2, 581, s, 10.5, c, 700, "middle"))
        px += pw + 8

    # Sortie
    out.append(rect(760, 478, 180, 124, fill="#FFFFFF", stroke=LINE, r=10))
    out.append(icon_badge("braces", 772, 490, BLUE))
    out.append(t(812, 510, "Sortie", 13.5, INK, 700))
    outs = [
        ("check", "réponse / champs JSON"),
        ("gauge", "scores de confiance"),
        ("user", "file de revue humaine"),
    ]
    oy = 534
    for ic, s in outs:
        out.append(icon(ic, 774, oy, 14, BLUE, 2))
        out.append(t(796, oy + 11, s, 11, MUTED))
        oy += 21

    # Flèches internes
    out.append(arrow("M630 220 H648", INK))
    out.append(arrow("M470 282 V296", INK, both=True))
    out.append(arrow("M540 462 V476", INK))
    out.append(arrow("M742 540 H758", INK))
    return "".join(out)


def serving_panel():
    x, y, w, h = 990, 108, 570, 510
    out = [panel(x, y, w, h, 3, "Serving du modèle", VIOLET, "GPU · open-weight")]
    # API
    out.append(rect(1010, 160, 530, 56, fill="#FFFFFF", stroke=LINE, r=10))
    out.append(icon_badge("plug", 1022, 173, VIOLET))
    out.append(t(1062, 185, "API compatible OpenAI", 13.5, INK, 700))
    out.append(
        t(
            1062,
            202,
            "/v1/chat/completions · streaming · sortie JSON guidée",
            11,
            VIOLET,
            500,
            mono=True,
        )
    )
    # Moteurs
    for bx, logo, lw, lh, sub, cmd in [
        (1010, "vllm", 120, 34, "prefix caching automatique", "make serve_vllm"),
        (1282, "sglang", 112, 34, "RadixAttention", "make serve_sglang"),
    ]:
        out.append(rect(bx, 230, 258, 92, fill="#FFFFFF", stroke=LINE, r=10))
        out.append(png_logo(logo, bx + 14, 240, lw, lh))
        out.append(t(bx + 244, 262, cmd, 10, SOFT, 500, "end", mono=True))
        out.append(t(bx + 16, 296, sub, 11.5, MUTED))
        out.append(t(bx + 16, 312, "Phase 1 : baseline, caches off", 10.5, SOFT))
    out.append('<circle cx="1275" cy="276" r="13" fill="#FFFFFF" stroke="#DDD6FE"/>')
    out.append(t(1275, 280, "vs", 10.5, VIOLET, 700, "middle"))
    # Modèle
    out.append(rect(1010, 336, 530, 58, fill=TINT[VIOLET], stroke="#DDD6FE", r=10))
    out.append(simple_icon("huggingface", 1024, 354, 22))
    out.append(t(1056, 360, "Qwen2.5-VL-7B-Instruct", 13.5, INK, 700))
    out.append(t(1056, 378, "encodeur vision (ViT) + LLM décodeur", 11, MUTED))
    out.append(t(1526, 370, "≈ 7B params · bf16", 11, VIOLET, 600, "end"))
    # Couche KV
    out.append(t(1010, 418, "Optimisations KV cache", 12.5, INK, 700))
    out.append(t(1540, 418, "Phase 2 · isolées puis combinées", 11, ORANGE, 600, "end"))
    tiles = [
        (1010, 428, "image", "Cache encodeur vision", "pages vues, crops chevauchants"),
        (1282, 428, "timer", "Rétention KV (TTL)", "pendant les appels d'outils"),
        (1010, 494, None, "", "offload CPU / disque"),
        (1282, 494, "zap", "Décodage spéculatif", "appels d'outils JSON"),
    ]
    for tx, ty, ic, title, sub in tiles:
        out.append(rect(tx, ty, 258, 58, fill="#FFFFFF", stroke="#FED7AA", r=10))
        if ic:
            out.append(icon_badge(ic, tx + 12, ty + 14, ORANGE))
            out.append(t(tx + 52, ty + 26, title, 12.5, INK, 700))
            out.append(t(tx + 52, ty + 43, sub, 11, MUTED))
        else:
            out.append(png_logo("lmcache", tx + 12, ty + 13, 96, 20))
            out.append(t(tx + 14, ty + 48, sub, 11, MUTED))
            out.append(
                t(tx + 244, ty + 28, "préfixes évincés", 10.5, ORANGE, 600, "end")
            )
    # GPU
    out.append(rect(1010, 566, 530, 38, fill=INK, stroke="none", r=10))
    out.append(simple_icon("nvidia", 1024, 574, 22))
    out.append(t(1056, 590, "GPU CUDA ≥ 24 Go", 12.5, "#FFFFFF", 700))
    out.append(
        t(1526, 590, "poids + KV cache en mémoire GPU", 11, "#CBD5E1", 500, "end")
    )
    return "".join(out)


def traces_panel():
    x, y, w, h = 40, 648, 600, 240
    out = [panel(x, y, w, h, 4, "Traces & évaluation", TEAL)]
    out.append(
        card(
            60,
            700,
            270,
            170,
            "Traces d'exécution",
            [
                "prompts & appels d'outils",
                "durée de chaque outil",
                "tokens texte / image par pas",
                "TTFT, prefill, décodage",
                "→ entrée de la Phase 2",
            ],
            TEAL,
            "db",
            sub="traces/*.jsonl",
        )
    )
    out.append(
        card(
            350,
            700,
            270,
            170,
            "Évaluation",
            [
                "ANLS · exact match · F1 champs",
                "ECE · courbes risque–couverture",
                "nb de pas & coût par document",
                "vs baseline : 1 appel VLM / doc",
                "tests : make run_pytest",
            ],
            TEAL,
            "chart",
            sub="make evaluate",
        )
    )
    out.append(arrow("M332 785 H348", INK))
    return "".join(out)


def bench_panel():
    x, y, w, h = 670, 648, 890, 240
    out = [
        panel(
            x,
            y,
            w,
            h,
            5,
            "Benchmarks latence & KV cache",
            ORANGE,
            "Phase 2 · chaque gain reporté avec son impact sur la précision",
        )
    ]
    steps = [
        (
            "Configs d'ablation",
            "configs/*.yaml",
            "sliders",
            [
                "1 YAML = 1 ablation",
                "baseline : caches off",
                "reproductible en",
                "1 commande",
            ],
        ),
        (
            "Replay harness",
            "make replay_bench",
            "play",
            [
                "rejoue les traces",
                "mono-utilisateur",
                "charge concurrente",
                "vLLM vs SGLang",
            ],
        ),
        (
            "Profilage",
            "par étape",
            "timer",
            [
                "encodage vision",
                "prefill · décodage",
                "outils · file d'attente",
                "recalcul de préfixe",
            ],
        ),
        (
            "Rapport",
            "make report",
            "chart",
            [
                "TTFT · latence E2E",
                "hit rate · mém. GPU",
                "débit · précision",
                "→ blog + papier",
            ],
        ),
    ]
    sx = 690
    for i, (title, sub, ic, lines) in enumerate(steps):
        out.append(card(sx, 700, 190, 170, title, lines, ORANGE, ic, sub=sub))
        if i < 3:
            out.append(arrow(f"M{sx + 192} 785 H{sx + 218}", INK))
        sx += 220
    return "".join(out)


def cross_arrows():
    out = [
        # Données -> agent
        arrow("M282 228 H338", INK),
        t(310, 207, "doc +", 10, GREEN, 700, "middle"),
        t(310, 219, "question", 10, GREEN, 700, "middle"),
        # Agent <-> serving
        arrow("M942 180 H1008", INK),
        t(975, 173, "requête", 10, MUTED, 600, "middle"),
        arrow("M1008 204 H942", INK),
        t(975, 222, "réponse", 10, MUTED, 600, "middle"),
        # Agent -> traces
        arrow("M440 604 V634 H300 V698", BLUE, "5 4"),
        label_pill(372, 634, "trace de chaque run", BLUE, 9.5),
        # Traces -> replay
        arrow("M195 872 V880 H1005 V872", ORANGE, "5 4"),
        label_pill(655, 880, "traces enregistrées", ORANGE, 9.5),
        # Replay -> serving
        arrow("M1080 698 V608", ORANGE, "5 4"),
        label_pill(1160, 633, "requêtes rejouées × config", ORANGE, 9.5),
    ]
    return "".join(out)


def footer():
    y = 924
    out = [
        rect(40, y - 18, 1520, 56, fill="#FFFFFF", stroke=LINE, r=12),
        t(60, y + 15, "Outillage", 12.5, INK, 700),
    ]
    items = [
        ("python", "Python 3.12"),
        (None, "uv"),
        ("pytorch", "PyTorch"),
        ("huggingface", "Hugging Face"),
        ("nvidia", "CUDA"),
        ("ruff", "Ruff (PEP-8)"),
        (None, "pre-commit"),
        ("yaml", "configs YAML"),
    ]
    x = 150
    for logo, name in items:
        if logo:
            out.append(simple_icon(logo, x, y + 1, 20))
        elif name == "uv":
            out.append(rect(x, y + 1, 20, 20, fill="#DE5FE9", stroke="none", r=5))
            out.append(t(x + 10, y + 15.5, "uv", 10.5, "#FFFFFF", 800, "middle"))
        else:
            out.append(rect(x, y + 1, 20, 20, fill="#FAB040", stroke="none", r=5))
            out.append(icon("check", x + 3, y + 4, 14, "#FFFFFF", 2.4))
        out.append(t(x + 28, y + 16, name, 12, MUTED, 500))
        x += 28 + len(name) * 6.7 + 34
    out.append(
        t(
            1540,
            y + 16,
            "Données publiques & modèles open-weight uniquement",
            11.5,
            SOFT,
            500,
            "end",
        )
    )
    return "".join(out)


def markers():
    defs = []
    for mid, c in [
        ("a-ink", INK),
        ("a-blue", BLUE),
        ("a-orange", ORANGE),
        ("a-teal", TEAL),
        ("a-violet", VIOLET),
    ]:
        for suffix, orient in [("", "auto"), ("-s", "auto-start-reverse")]:
            defs.append(
                f'<marker id="{mid}{suffix}" viewBox="0 0 10 10" refX="8" refY="5" '
                f'markerWidth="7" markerHeight="7" orient="{orient}">'
                f'<path d="M1 1 L9 5 L1 9 z" fill="{c}"/></marker>'
            )
    return "<defs>" + "".join(defs) + "</defs>"


def build_svg():
    body = "".join(
        [
            markers(),
            f'<rect width="{W}" height="{H}" fill="#F8FAFC"/>',
            header(),
            data_panel(),
            agent_panel(),
            serving_panel(),
            traces_panel(),
            bench_panel(),
            cross_arrows(),
            footer(),
        ]
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}">{body}</svg>'
    )


def build_html(svg):
    return f"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><title>docagent_kv architecture</title>
<style>
  :root {{
    --mono: "SF Mono", "JetBrains Mono", Menlo, monospace;
  }}
  html, body {{ margin: 0; padding: 0; background: #F8FAFC; }}
  svg {{ display: block; font-family: -apple-system, "SF Pro Text", "Inter",
    "Helvetica Neue", Arial, sans-serif; }}
  text[font-family="var(--mono)"] {{ font-family: var(--mono); }}
</style></head>
<body>{svg}</body></html>
"""


def find_chrome():
    for c in CHROME_CANDIDATES:
        if Path(c).exists() or shutil.which(c):
            return c
    sys.exit("Google Chrome / Chromium introuvable : impossible de rendre le PNG.")


def main():
    HTML_OUT.write_text(build_html(build_svg()), encoding="utf-8")
    subprocess.run(
        [
            find_chrome(),
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--force-device-scale-factor={SCALE}",
            f"--window-size={W},{H}",
            f"--screenshot={PNG_OUT}",
            HTML_OUT.as_uri(),
        ],
        check=True,
        capture_output=True,
    )
    print(f"PNG généré : {PNG_OUT}")


if __name__ == "__main__":
    main()
