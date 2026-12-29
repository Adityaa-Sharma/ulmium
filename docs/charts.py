"""Draws the charts of the README and docs/benchmarks.md: python docs/charts.py

The numbers come from docs/benchmarks.md, with MLX in the fastest of its modes. Every chart
is written twice, for light and dark pages.
"""

from pathlib import Path

OUT = Path(__file__).parent / "charts"
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
THEMES = {
    "light": {
        "ink": "#191919",
        "soft": "#666666",
        "axis": "#c2c2c2",
        "Ulmium": "#257de0",
        "mlx-lm": "#f47230",
        "llama.cpp": "#00b894",
        "vLLM": "#f2a600",
        "MLX": "#f47230",
    },
    "dark": {
        "ink": "#efefef",
        "soft": "#9c9c9c",
        "axis": "#474747",
        "Ulmium": "#338ced",
        "mlx-lm": "#e76624",
        "llama.cpp": "#00a888",
        "vLLM": "#d28e05",
        "MLX": "#e76624",
    },
}
WIDTH, LEFT, RIGHT = 800, 190, 70
BAR, GAP, GROUP_GAP, TOP = 16, 2, 18, 100

CHARTS = {
    "sixteen-requests": {
        "title": "Time to finish 16 requests at once",
        "note": "Seconds, lower is better. 1,024 prompt and 128 new tokens per request, 4-bit models.",
        "series": ["Ulmium", "mlx-lm"],
        "format": "{:.1f} s",
        "rows": {
            "Qwen3-4B": [8.65, 12.38],
            "Qwen3-30B-A3B": [11.97, 19.86],
            "Qwen2.5-Coder-7B": [12.65, 16.91],
            "Qwen3.6-35B-A3B": [13.18, 17.67],
            "Gemma 4 26B-A4B": [13.96, 20.56],
            "gpt-oss-20b": [15.63, 22.90],
            "Qwen3.8-27B": [47.28, 69.19],
        },
    },
    "total-4b": {
        "title": "Time to finish all requests, Qwen3-4B",
        "note": "Seconds, lower is better. 1,024 prompt tokens and 128 new tokens per request.",
        "series": ["Ulmium", "mlx-lm", "llama.cpp"],
        "format": "{:.2f} s",
        "rows": {
            "1 request": [2.39, 2.56, 3.05],
            "8 requests": [5.33, 7.13, 9.16],
            "16 requests": [8.65, 12.38, 17.69],
        },
    },
    "first-token-4b": {
        "title": "Average wait for the first token, Qwen3-4B server",
        "note": "Seconds, lower is better. 1,024 prompt tokens per request, all sent at once.",
        "series": ["Ulmium", "vLLM"],
        "format": "{:.2f} s",
        "rows": {
            "1 request": [0.282, 0.480],
            "8 requests": [1.394, 3.196],
            "16 requests": [2.609, 5.996],
        },
    },
    "generation-4b": {
        "title": "Text generation, Qwen3-4B",
        "note": "Tokens per second over all requests, higher is better. 128 prompt tokens per request.",
        "series": ["Ulmium", "mlx-lm", "llama.cpp"],
        "format": "{:g}",
        "rows": {
            "1 request": [63.2, 62.7, 55.9],
            "8 requests": [455, 385, 321],
            "16 requests": [803, 635, 392],
        },
    },
    "larger-models": {
        "title": "Time to finish 16 requests, larger models",
        "note": "Seconds, lower is better. 1,024 prompt and 128 new tokens per request.",
        "series": ["Ulmium", "mlx-lm", "llama.cpp"],
        "format": "{:.1f} s",
        "rows": {
            "Qwen3-30B-A3B": [11.97, 19.86, 22.74],
            "Qwen3.6-35B-A3B": [13.18, 17.67, 24.10],
            "Gemma 4 26B-A4B": [13.96, 20.56, 25.39],
            "Qwen3.8-27B": [47.28, 69.19, 99.37],
        },
    },
    "images-and-videos": {
        "title": "Time to make an image or a video",
        "note": "Seconds, lower is better. Images of 1024 x 1024, and 4 seconds of video with sound.",
        "series": ["Ulmium", "MLX"],
        "format": "{:.1f} s",
        "rows": {
            "FLUX.2 klein 4B": [6.6, 10.7],
            "Z-Image-Turbo": [22.48, 29.35],
            "LTX-2.3": [51.1, 83.4],
        },
    },
}


def draw(chart: dict, colors: dict) -> str:
    series, rows = chart["series"], chart["rows"]
    group = len(series) * (BAR + GAP) - GAP
    bottom = TOP + len(rows) * (group + GROUP_GAP) - GROUP_GAP
    scale = (WIDTH - LEFT - RIGHT) / max(max(values) for values in rows.values())
    parts = []

    def text(x, y, words, size=13, color="ink", more=""):
        fill = colors[color]
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" {more}>{words}</text>'
        )

    text(0, 20, chart["title"], 18, more='font-weight="600"')
    text(0, 42, chart["note"], color="soft")
    x = LEFT
    for name in series:
        parts.append(f'<rect x="{x}" y="64" width="12" height="12" rx="3" fill="{colors[name]}"/>')
        text(x + 18, 75, name)
        x += 44 + 8 * len(name)
    y = TOP
    for label, values in rows.items():
        text(LEFT - 12, y + group / 2 + 4.5, label, more='text-anchor="end"')
        for name, value in zip(series, values, strict=True):
            w = value * scale
            parts.append(  # square at the axis, round at the end
                f'<path fill="{colors[name]}" d="M{LEFT} {y}h{w - 4:.1f}q4 0 4 4v{BAR - 8}q0 4 -4 4'
                f'h{4 - w:.1f}z"/>'
            )
            bold = 'font-weight="600"' if name == "Ulmium" else ""
            text(f"{LEFT + w + 7:.1f}", y + 12.5, chart["format"].format(value), 12, more=bold)
            y += BAR + GAP
        y += GROUP_GAP - GAP
    parts.append(
        f'<path d="M{LEFT - 0.5} {TOP - 6}V{bottom + 6}" stroke="{colors["axis"]}" fill="none"/>'
    )
    size = f'width="{WIDTH}" height="{bottom + 12}" viewBox="0 0 {WIDTH} {bottom + 12}"'
    head = f'<svg xmlns="http://www.w3.org/2000/svg" {size} font-family="{FONT}" role="img">'
    return "\n".join([head, f"<title>{chart['title']}</title>", *parts, "</svg>\n"])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, chart in CHARTS.items():
        for theme, colors in THEMES.items():
            (OUT / f"{name}-{theme}.svg").write_text(draw(chart, colors))
