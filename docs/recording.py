"""Records the README's terminal animation: python docs/recording.py

Runs the command below in a real terminal and draws what it printed, at the speed it came.
Only the typing of the command is made up, and long lines break at spaces. Run it twice, so that the model is in memory.
"""

import fcntl
import os
import pty
import struct
import termios
import time
from html import escape
from pathlib import Path

OUT = Path(__file__).parent / "charts" / "terminal.svg"
MODEL = "mlx-community/gemma-4-26b-a4b-it-4bit"
PROMPT = (
    "Write a Python function that checks whether brackets in a string are balanced. "
    "Then explain it in two sentences."
)
COLUMNS, SIZE, ADVANCE, LINE = 92, 14, 8.4, 20
LEFT, TOP = 20, 58
KEYSTROKE, PAUSE, HOLD = 0.04, 0.4, 7.0  # seconds per 3 typed characters, before and after the run


def record(command: list[str]) -> list[tuple[float, str]]:
    """What the command printed, and when, in seconds after its start."""
    pid, fd = pty.fork()
    if pid == 0:
        os.execvp(command[0], command)
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", 30, COLUMNS, 0, 0))
    start = time.perf_counter()
    events, data = [], b""
    while True:
        try:
            new = os.read(fd, 65536)
        except OSError:  # the command ended
            new = b""
        if not new:
            break
        data += new
        try:
            events.append((time.perf_counter() - start, data.decode()))
        except UnicodeDecodeError:  # half a character
            continue
        data = b""
    if os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]):
        raise SystemExit("".join(text for _, text in events))
    return events


def typed() -> list[tuple[float, str]]:
    lines = [f"ulmium generate {MODEL} \\\r\n"]
    rest = f'  "{PROMPT}"'
    while rest:  # break at words, as a person would
        cut = len(rest) if len(rest) < COLUMNS - 4 else rest.rindex(" ", 0, COLUMNS - 4)
        lines.append(rest[:cut] + "\r\n")
        rest = rest[cut:].lstrip() and "   " + rest[cut:].lstrip()
    text = "".join(lines)
    return [(i / 3 * KEYSTROKE, text[i : i + 3]) for i in range(0, len(text), 3)]


def wrapped(events: list[tuple[float, str]]) -> list[tuple[float, str]]:
    """The same text, with long lines broken at spaces."""
    text = list("".join(text for _, text in events))
    start = 0
    for i, letter in enumerate(text):
        if letter == "\n":
            start = i + 1
        elif i - start >= COLUMNS and " " in text[start:i]:
            space = i - text[start:i][::-1].index(" ") - 1
            text[space] = "\n"
            start = space + 1
    letters = iter(text)
    return [(when, "".join(next(letters) for _ in old)) for when, old in events]


def draw(events: list[tuple[float, str]], commands: int) -> str:
    """The first `commands` events are typed, the others printed."""
    total = events[-1][0] + HOLD
    row, column = 0, 2
    parts, styles, cursor = [], [], []

    def place(text, name, when):
        nonlocal row, column
        for i, line in enumerate(text.replace("\r", "").split("\n")):
            if i:
                row, column = row + 1, 0
            if line.strip():
                parts.append(
                    f'<text class="{name}" x="{LEFT + column * ADVANCE:.1f}" '
                    f'y="{TOP + row * LINE}" textLength="{len(line) * ADVANCE:.1f}">'
                    f"{escape(line)}</text>"
                )
            column += len(line)
        cursor.append((when, column, row))

    for i, (when, text) in enumerate(events):
        percent = 100 * when / total
        styles.append(f"@keyframes k{i}{{0%{{opacity:0}}{percent:.2f}%,100%{{opacity:1}}}}")
        styles.append(f".k{i}{{animation-name:k{i}}}")
        place(text, f"{'c' if i < commands else 'o'} k{i}", when)
    height = TOP + row * LINE + 24
    moves = "".join(
        f"{100 * when / total:.2f}%{{transform:translate({x * ADVANCE:.1f}px,{y * LINE}px)}}"
        for when, x, y in cursor
    )
    width = round(2 * LEFT + COLUMNS * ADVANCE)
    label = f"ulmium generate {MODEL} answering a question in a terminal"
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" \
viewBox="0 0 {width} {height}" role="img">
<title>{label}</title>
<style>
text{{font:{SIZE}px ui-monospace,SFMono-Regular,Menlo,Consolas,'DejaVu Sans Mono',monospace;\
white-space:pre;fill:#d6d6d6}}
.c{{fill:#fff;font-weight:600}} .p{{fill:#5aa9ff}}
.cursor{{fill:#9c9c9c;transform:translate({column * ADVANCE:.1f}px,{row * LINE}px)}}
@media (prefers-reduced-motion:no-preference){{
text,.cursor{{animation-duration:{total:.2f}s;animation-timing-function:step-end;\
animation-iteration-count:infinite}}
.cursor{{animation-name:move}}
{"".join(styles)}
@keyframes move{{{moves}}}
}}
</style>
<rect width="{width}" height="{height}" rx="10" fill="#1b1d21"/>
<circle cx="22" cy="20" r="6" fill="#ff5f57"/><circle cx="42" cy="20" r="6" fill="#febc2e"/>\
<circle cx="62" cy="20" r="6" fill="#28c840"/>
<rect class="cursor" x="{LEFT}" y="{TOP - 13}" width="8" height="17"/>
<text class="p" x="{LEFT}" y="{TOP}">$</text>
{chr(10).join(parts)}
</svg>
"""


if __name__ == "__main__":
    command = typed()
    start = command[-1][0] + PAUSE
    printed = wrapped(record(["ulmium", "generate", MODEL, PROMPT]))
    OUT.write_text(draw(command + [(start + t, text) for t, text in printed], len(command)))
    print(f"first word after {printed[0][0]:.1f} s, all after {printed[-1][0]:.1f} s")
