"""Reasoning that a model writes into its reply, and how it is kept out of what the user reads.

Some models (a Gemma-style template served by Ollama, with thinking switched off) put a "thought"
channel into the visible text: `thought\\n ...reasoning... <channel|>the answer`, sometimes with nothing
between the two (`thought\\n<channel|>`), and sometimes it never reaches the closing marker (the call
ends at the length limit). Shown, that reasoning is a column of half-sentences and of formulas nobody
checked; stored, it is replayed into every later turn.

Two tools, both pure text handling that never reads a formula:

- `ReasoningGate` filters one model call's stream. A call whose text *starts* with a `thought` line is
  held back until the closing marker and dropped with it; a call that ends without the marker shows
  nothing. Ordinary replies are held for at most a few characters (until it is clear the text does not
  start that way), so they still stream live.
  The same holds for a call that starts by repeating the `<reasoning>` block a notice handed it (`loop._reasoning_so_far`).
- `clean_reply` cleans a whole text (a stored reply, the text of a finished call): a leak at the start,
  a `thought` line with a closing marker later in the text, a `thought` line with no marker (everything
  from it on) and stray markers. A word such as "thoughtful" or a line that only mentions "thought" in
  a sentence is left alone.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

MARKERS = ("<channel|>", "<|channel>", "<|channel|>")
_MARKER = re.compile(r"<\|?channel\|?>")
_THOUGHT_LINE = re.compile(r"[ \t]*thought[ \t]*\r?\n")
_LEAK_AT_START = re.compile(r"\s*thought[ \t]*\r?\n")
_SPAN = re.compile(r"(?:^|\n)[ \t]*thought[ \t]*\r?\n.*?<\|?channel\|?>[ \t]*", re.DOTALL)
# The block a notice from the server hands over; a reply that starts with one repeats it.
_ECHO_OPEN, _ECHO_CLOSE = "<reasoning>", re.compile(r"</reasoning>")
_ECHO = re.compile(r"\A\s*<reasoning>.*?(?:</reasoning>\s*|\Z)", re.DOTALL)
_LONGEST_MARKER = max(len(m) for m in (*MARKERS, "</reasoning>"))


def _partial_marker_at_end(text: str) -> int:
    """How many trailing characters could be the start of a marker split across two chunks."""
    for k in range(min(len(text), _LONGEST_MARKER - 1), 0, -1):
        tail = text[-k:]
        if any(marker.startswith(tail) for marker in MARKERS):
            return k
    return 0


def clean_reply(text: str) -> str:
    """The text without reasoning that leaked into it (see the module docstring)."""
    text = _ECHO.sub("", text)
    start = _LEAK_AT_START.match(text)
    if start:
        marker = _MARKER.search(text, start.end())
        text = text[marker.end() :].lstrip() if marker else ""
    text = _SPAN.sub("\n", text)
    # A `thought` line that never reached its marker: the call ended inside the reasoning.
    for match in re.finditer(r"(?:^|\n)(?=[ \t]*thought[ \t]*\r?\n)", text):
        if _THOUGHT_LINE.match(text, match.end()):
            text = text[: match.start()].rstrip()
            break
    return _MARKER.sub("", text)


class ReasoningGate:
    """Filter for the text of one model call, chunk by chunk: `feed` returns what may be shown now and
    `finish` what is left at the end of the call. Use a new gate per call."""

    def __init__(self) -> None:
        self._state = "start"  # start: undecided; dropping: inside a leak; after: just past it; pass: ordinary text
        self._buffer = ""
        self._closing = _MARKER
        self.leaked = False  # a leading reasoning block was seen (and dropped)

    def feed(self, text: str) -> str:
        if not text:
            return ""
        if self._state == "pass":
            return self._passing(text)
        if self._state == "after":
            return self._after(text)
        self._buffer += text
        if self._state == "start":
            self._decide()
        if self._state == "dropping":
            return self._dropping()
        if self._state == "pass":
            text, self._buffer = self._buffer, ""
            return self._passing(text)
        return ""

    def finish(self) -> str:
        buffer, self._buffer = self._buffer, ""
        if self._state == "dropping":
            return ""
        if self._state == "pass":
            return buffer  # the end of a text that looked like a marker but was not one
        self._state = "pass"
        return clean_reply(buffer) if buffer.strip() else buffer

    # -- states ------------------------------------------------------------------------------------
    def _decide(self) -> None:
        stripped = self._buffer.lstrip()
        if not stripped or "thought".startswith(stripped) or _ECHO_OPEN.startswith(stripped):
            return  # not enough text yet to tell
        if stripped.startswith(_ECHO_OPEN):
            self._state, self.leaked, self._closing = "dropping", True, _ECHO_CLOSE
            return
        if not stripped.startswith("thought"):
            self._state = "pass"
            return
        rest = stripped[len("thought") :]
        if re.match(r"[ \t]*\r?\n", rest):
            self._state, self.leaked = "dropping", True
        elif rest.strip(" \t") == "":
            return  # "thought" and spaces so far: wait for the line to end
        else:
            self._state = "pass"  # "thoughtful ...", "thought about ..."

    def _dropping(self) -> str:
        marker = self._closing.search(self._buffer)
        if marker is None:
            self._buffer = self._buffer[-_LONGEST_MARKER:]  # only a split marker can still matter
            return ""
        rest = self._buffer[marker.end() :]
        self._buffer, self._state = "", "after"
        return self._after(rest)

    def _after(self, text: str) -> str:
        """The blank lines between the dropped reasoning and the reply go too."""
        text = text.lstrip()
        if not text:
            return ""
        self._state = "pass"
        return self._passing(text)

    def _passing(self, text: str) -> str:
        text = self._buffer + text
        self._buffer = ""
        text = _MARKER.sub("", text)
        keep = _partial_marker_at_end(text)
        if keep:
            text, self._buffer = text[:-keep], text[-keep:]
        return text


# A line that only announces the next action ("OK, let me make the call now."). Long reasoning can end in hundreds.
_ANNOUNCES = re.compile(
    r"^\W*(?:(?:ok(?:ay)?|so|now|actually|wait|hmm|alright|good|yes)\b[\s,.:]*)*"
    r"(?:i(?:'|\u2019)?ll|i will|let me|let(?:'|\u2019)s|i should|i need to|i really need|i want to|i can|i am going|"
    r"i(?:'|\u2019)m going|making|using|calling|time to|just)\b",
    re.IGNORECASE,
)
_STATES = re.compile(
    r"[=<>\u2264\u2265\u2260\u2248]|\\(?:le|ge|ne|leq|geq|neq|approx|sim|propto|to)\b"
)


_INTERNALS = re.compile(r"@[re]\d|\bload(?:ing)?\b[^.\n]{0,40}\btools?\b", re.IGNORECASE)


def without_tool_talk(text: str, tool_names: Collection[str], first: bool) -> str:
    """The words beside a tool call without the lines about Minerva's own parts (a result id, a tool's name, loading
    tools) and, after the first such words of the turn, without lines that only announce the next action. A line that
    states mathematics stays."""
    kept = []
    for line in text.split("\n"):
        internal = _INTERNALS.search(line) or any(
            "_" in name and re.search(rf"\b{name}\b", line) for name in tool_names
        )
        announces = _ANNOUNCES.match(line) and not _STATES.search(line)
        if (internal and not _STATES.search(line)) or (announces and not first):
            continue
        kept.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()


_AGAIN_SHARE = 0.45  # shared word triples; in 24 recorded turns: 0.48 and 1.0 when repeated, otherwise at most 0.25
_AGAIN_TRIPLES = 10  # a shorter text is left alone


def _triples(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + 3]) for i in range(len(words) - 2)}


def _display_formulas(text: str) -> set[str]:
    return {re.sub(r"[\s.,;]", "", f) for f in re.findall(r"\$\$(.+?)\$\$", text, re.DOTALL)}


def without_said_again(earlier: str, answer: str) -> str:
    """`earlier` (text written beside tool calls), or nothing when the final answer says it again.

    It goes as a whole or not at all: a paragraph or a formula taken out of it leaves a sentence that leads to
    nothing. It goes only if the answer also has each of its displayed formulas and its numbers of three or more
    digits, and if each of its longer paragraphs is said again, so nothing the user can read only there is lost.
    """
    said = _triples(answer)
    paragraphs = [_triples(p) for p in re.split(r"\n\s*\n", earlier) if not _display_formulas(p)]
    long = [p for p in paragraphs if len(p) >= _AGAIN_TRIPLES]
    again = (
        bool(long)
        and all(len(p & said) >= _AGAIN_SHARE * len(p) for p in long)
        and set(_LONG_NUMBER.findall(earlier)) <= set(_LONG_NUMBER.findall(answer))
        and _display_formulas(earlier) <= _display_formulas(answer)
    )
    return "" if again else earlier


_LONG_NUMBER = re.compile(r"\d[\d.]*\d\d")


def without_loops(thinking: str) -> str:
    """Reasoning without lines that were already said and without lines that only announce a next action, so that its
    end is the last working and not a loop. Nothing is rewritten; text with no such line comes back as it is."""
    seen: set[str] = set()
    kept: list[str] = []
    for line in thinking.split("\n"):
        key = re.sub(r"[^\w=+\-*/^<>\\]+", "", line).lower()
        if key and (key in seen or (_ANNOUNCES.match(line) and not _STATES.search(line))):
            continue
        seen.add(key)
        kept.append(line)
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    return text or thinking.strip()


def working_so_far(calls: Sequence[str], last_chars: int, earlier_chars: int, total: int) -> str:
    """The end of the reasoning of each call of a turn, in order: most of the last one, less of those before it, the
    newest first when not all fit. A call that went astray at the end must not be all that is handed on."""
    parts: list[str] = []
    room = total
    for text in reversed([c.strip() for c in calls if c.strip()]):
        most = min(room, earlier_chars if parts else last_chars)
        if most < min(len(text), 500):
            break
        parts.append(("[...] " if len(text) > most else "") + text[-most:])
        room -= most if len(text) > most else len(text)
    return "\n\n(next step)\n".join(reversed(parts))
