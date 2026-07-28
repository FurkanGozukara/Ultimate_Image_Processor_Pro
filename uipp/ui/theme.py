"""Application CSS.

Buttons get an explicit colour class instead of relying on Gradio's two
variants, so that no two buttons inside the same tab look alike.  Every button
also gets a readable minimum font size - the small secondary buttons (Open
Outputs Folder, Clear, ...) were noticeably harder to read than the primary ones.
"""

from __future__ import annotations

# Ordered palette.  Each tab walks this list, so no two buttons inside one tab
# share a colour.  Rose is reserved for Stop/Delete so a destructive control is
# never mistaken for a safe one.
BUTTON_COLORS = [
    "uipp-blue",
    "uipp-green",
    "uipp-amber",
    "uipp-violet",
    "uipp-cyan",
    "uipp-orange",
    "uipp-slate",
]

STOP_COLOR = "uipp-rose"

_COLOR_STOPS = {
    "uipp-blue": ("#2563eb", "#1d4ed8", "#93c5fd"),
    "uipp-green": ("#16a34a", "#15803d", "#86efac"),
    "uipp-amber": ("#d97706", "#b45309", "#fcd34d"),
    "uipp-violet": ("#7c3aed", "#6d28d9", "#c4b5fd"),
    "uipp-rose": ("#e11d48", "#be123c", "#fda4af"),
    "uipp-cyan": ("#0891b2", "#0e7490", "#a5f3fc"),
    "uipp-orange": ("#ea580c", "#c2410c", "#fdba74"),
    "uipp-slate": ("#475569", "#334155", "#cbd5e1"),
}


def _button_rules() -> str:
    rules = []
    for name, (start, end, ring) in _COLOR_STOPS.items():
        rules.append(
            f"""
.{name} button, button.{name} {{
    background: linear-gradient(180deg, {start} 0%, {end} 100%) !important;
    border: 1px solid {end} !important;
    color: #ffffff !important;
    font-weight: 650 !important;
    font-size: 1.02rem !important;
    letter-spacing: .01em;
    min-height: 44px !important;
    box-shadow: 0 1px 2px rgba(15,23,42,.18);
}}
.{name} button:hover, button.{name}:hover {{
    filter: brightness(1.08);
}}
.{name} button:focus-visible, button.{name}:focus-visible {{
    outline: 3px solid {ring} !important;
    outline-offset: 1px;
}}
.{name} button:disabled, button.{name}:disabled {{
    filter: grayscale(.55) brightness(.85);
    opacity: .7;
}}
"""
        )
    return "\n".join(rules)


APP_CSS = (
    """
/* ---------- typography ---------- */
.uipp-title h1 { margin-bottom: .15rem !important; }
.uipp-subtitle { opacity: .78; font-size: .95rem; margin-top: 0 !important; }

/* every button is readable, not just the primary one */
button.lg, .uipp-big button { font-size: 1.05rem !important; min-height: 46px !important; }
.uipp-sidebar button { font-size: .98rem !important; min-height: 40px !important; }

/* ---------- folder scan cards ---------- */
.uipp-scan {
    border-radius: 10px;
    padding: 10px 12px;
    font-size: .92rem;
    line-height: 1.45;
    border: 1px solid rgba(148,163,184,.35);
    background: rgba(148,163,184,.08);
}
.uipp-scan.ok      { border-color: rgba(22,163,74,.45);  background: rgba(22,163,74,.10); }
.uipp-scan.warn    { border-color: rgba(217,119,6,.45);  background: rgba(217,119,6,.10); }
.uipp-scan.error   { border-color: rgba(220,38,38,.45);  background: rgba(220,38,38,.10); }
.uipp-scan.busy    { border-color: rgba(37,99,235,.45);  background: rgba(37,99,235,.10); }
.uipp-scan b { font-weight: 650; }
.uipp-scan .uipp-chip {
    display: inline-block; padding: 1px 8px; margin: 2px 4px 2px 0;
    border-radius: 999px; font-size: .82rem;
    background: rgba(100,116,139,.18); border: 1px solid rgba(100,116,139,.28);
}

/* ---------- run status card ---------- */
.uipp-status {
    border-radius: 10px; padding: 12px 14px; font-size: .95rem;
    border: 1px solid rgba(148,163,184,.35); background: rgba(148,163,184,.08);
}
.uipp-status.running { border-color: rgba(37,99,235,.5);  background: rgba(37,99,235,.10); }
.uipp-status.done    { border-color: rgba(22,163,74,.5);  background: rgba(22,163,74,.10); }
.uipp-status.error   { border-color: rgba(220,38,38,.5);  background: rgba(220,38,38,.10); }
.uipp-status.stopped { border-color: rgba(217,119,6,.5);  background: rgba(217,119,6,.10); }
.uipp-status .uipp-head { font-weight: 700; margin-bottom: 4px; }
.uipp-status .uipp-metrics { display: flex; flex-wrap: wrap; gap: 6px 14px; margin-top: 6px; opacity: .9; }
.uipp-status .uipp-metrics span { white-space: nowrap; }
.uipp-bar {
    height: 9px; border-radius: 999px; margin-top: 8px; overflow: hidden;
    background: rgba(100,116,139,.25);
}
.uipp-bar > div {
    height: 100%; border-radius: 999px;
    background: linear-gradient(90deg, #2563eb, #22d3ee);
    transition: width .25s ease;
}
.uipp-status.done .uipp-bar > div  { background: linear-gradient(90deg,#16a34a,#4ade80); }
.uipp-status.error .uipp-bar > div { background: linear-gradient(90deg,#dc2626,#f87171); }

/* ---------- error list ---------- */
.uipp-errors textarea { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: .86rem; }

/* ---------- help boxes ---------- */
.uipp-help {
    border-left: 3px solid rgba(37,99,235,.55);
    padding: 2px 0 2px 10px;
    font-size: .9rem;
    opacity: .85;
}
"""
    + _button_rules()
)


class ButtonPalette:
    """Hands out a different colour to each button inside one tab."""

    def __init__(self, start: int = 0) -> None:
        self._index = int(start)

    def next(self) -> list[str]:
        color = BUTTON_COLORS[self._index % len(BUTTON_COLORS)]
        self._index += 1
        return [color, "uipp-big"]

    def take(self, name: str) -> list[str]:
        """Explicitly request a colour (still readable + big)."""

        return [name, "uipp-big"]
