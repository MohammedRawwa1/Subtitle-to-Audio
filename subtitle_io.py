"""Tolerant subtitle loading, repair and text normalization.

Supported inputs
----------------
* ``.srt``            -- SubRip
* ``.vtt``            -- WebVTT (cue settings, NOTE/STYLE/REGION blocks)
* ``.ass`` / ``.ssa`` -- Advanced SubStation Alpha
* anything else       -- delegated to ``pysubparser`` (``.sub``, ``.txt``)

Everything that had to be repaired while reading is collected in
``LoadResult.repairs`` so a run can report it instead of dying on a single
malformed timestamp (the old separate ``fix.py`` behaviour, folded in here).

Repairs covered:
  * BOM, CRLF, non-UTF-8 encodings, Arabic-Indic digits in timestamps
  * extra fractional precision (``00:00:01,000.123``)
  * ``.`` used where ``,`` belongs, and timestamps with no milliseconds
  * ``->`` / ``\u2192`` arrows, swapped start/end, ``H:MM:SS`` vs ``MM:SS``
  * cue blocks with a missing/odd index, stray blank lines inside a block
  * WebVTT cue settings after the end timestamp, header/NOTE/STYLE blocks
  * ASS/SSA override tags and ``\\N`` / ``\\h`` escapes (in text normalization)
"""

from __future__ import annotations

import html
import os
import re
from dataclasses import dataclass, field

__all__ = [
    "Cue",
    "LoadResult",
    "load_subtitles",
    "normalize_text",
    "parse_timestamp_ms",
    "detect_format",
    "apply_lexicon",
]

# ---------------------------------------------------------------- timestamps

# Arabic-Indic (U+0660..0669) and Extended Arabic-Indic (U+06F0..06F9) digits.
_DIGIT_TRANS = {
    **{0x0660 + i: 0x30 + i for i in range(10)},
    **{0x06F0 + i: 0x30 + i for i in range(10)},
}

_ARROW = re.compile(r"\s*(?:-->|->|\u2192|\u2013>|\u2014>)\s*")
_ARROW_HINT = re.compile(r"-->|->|\u2192")

# HH:MM:SS,mmm  |  MM:SS.mmm  |  H:MM:SS.cc (ASS centiseconds)  |  extra precision
_TS_CORE = (
    r"(?:(?P<h>\d{1,3}):)?(?P<m>\d{1,2}):(?P<s>\d{1,2})"
    r"(?:[.,](?P<frac>\d{1,6})(?:\.(?P<extra>\d+))?)?"
)
_TS = re.compile(_TS_CORE)
_TS_FULL = re.compile(rf"^\s*{_TS_CORE}\s*$")
_TS_TOKEN = r"(?:\d{1,3}:)?\d{1,2}:\d{1,2}(?:[.,]\d{1,6}(?:\.\d+)?)?"
_TS_LEADING = re.compile(rf"^\s*(?P<ts>{_TS_TOKEN})")
_TS_ANY = re.compile(_TS_TOKEN)


def parse_timestamp_ms(token: str) -> int | None:
    """Parse one whole timestamp token to milliseconds, or None if invalid.

    The token must be a timestamp and nothing else (apart from whitespace), so
    garbage around a stamp cannot silently turn into a valid cue time. Minutes
    and seconds must be in range. Tolerates a missing hour field, a comma or a
    dot separator, a missing millisecond field, ASS centiseconds
    (``0:00:01.50`` == 1500 ms) and extra fractional precision (anything past
    3 digits is dropped).
    """
    if not token:
        return None
    translated = str(token).translate(_DIGIT_TRANS)
    m = _TS_FULL.match(translated)
    if not m:
        return None
    hours = int(m.group("h") or 0)
    minutes = int(m.group("m"))
    seconds = int(m.group("s"))
    if minutes > 59 or seconds > 59:
        return None
    frac = m.group("frac") or ""
    millis = int((frac + "000")[:3]) if frac else 0
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def _parse_timestamp_pair(line: str) -> tuple[int | None, int | None]:
    """Split a subtitle timing line into (start_ms, end_ms).

    WebVTT cue settings may follow the end timestamp, so the end side accepts
    trailing text after a valid timestamp prefix. The start side must be a
    whole timestamp.
    """
    line = line.translate(_DIGIT_TRANS)
    parts = _ARROW.split(line, maxsplit=1)
    if len(parts) != 2:
        return None, None
    start = parse_timestamp_ms(parts[0].strip())
    end_match = _TS_LEADING.match(parts[1])
    end = parse_timestamp_ms(end_match.group("ts")) if end_match else None
    return start, end


def _looks_like_timing(line: str) -> bool:
    return bool(_ARROW_HINT.search(line)) and bool(_TS_ANY.search(line.translate(_DIGIT_TRANS)))


# ------------------------------------------------------------------- formats


def detect_format(path: str, text: str = "") -> str:
    """Return one of 'srt' | 'vtt' | 'ass' | 'sub' | 'txt'."""
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext == "ssa":
        ext = "ass"
    if ext in ("srt", "vtt", "ass", "sub", "txt"):
        return ext
    head = text[:2048].lstrip("\ufeff \t\r\n")
    if head.upper().startswith("WEBVTT"):
        return "vtt"
    if re.search(r"^\[(?:Events|Script Info)\]", head, re.I | re.M) or "Dialogue:" in head:
        return "ass"
    return "srt"


# ------------------------------------------------------------------- parsing


@dataclass
class Cue:
    """One subtitle cue with original text preserved and a separate speech form.

    ``raw_text`` is the text exactly as it appeared in the subtitle file.
    ``text`` is the display/normalized text. ``speech`` is the spoken form
    (normalized text plus pronunciation overrides), so a lexicon can never
    change the original subtitle text.
    """

    index: int
    start_ms: int
    end_ms: int
    text: str
    raw_text: str = ""
    speech: str = ""

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms

    @property
    def original(self) -> str:
        return self.raw_text if self.raw_text else self.text

    @property
    def spoken(self) -> str:
        return self.speech if self.speech else self.text


@dataclass
class LoadResult:
    cues: list[Cue] = field(default_factory=list)
    fmt: str = "srt"
    encoding: str = "utf-8"
    repairs: list[str] = field(default_factory=list)
    path: str = ""
    gaps: list[tuple[int, int, int]] = field(default_factory=list)
    overlaps: list[tuple[int, int, int]] = field(default_factory=list)
    out_of_order: int = 0

    @property
    def total_duration_ms(self) -> int:
        return max((c.end_ms for c in self.cues), default=0)


def _read_text(path: str, repairs: list[str]) -> tuple[str, str]:
    with open(path, "rb") as f:
        raw = f.read()
    if raw.startswith(b"\xff\xfe") or raw.startswith(b"\xfe\xff"):
        return raw.decode("utf-16"), "utf-16"
    if raw.startswith(b"\xef\xbb\xbf"):
        repairs.append("stripped UTF-8 BOM")
        return raw.decode("utf-8-sig"), "utf-8-sig"
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            if enc != "utf-8":
                repairs.append(f"decoded as {enc} (not valid UTF-8)")
            return text, enc
        except UnicodeDecodeError:
            continue
    repairs.append("decoded with replacement characters")
    return raw.decode("utf-8", errors="replace"), "utf-8/replace"


def _normalize_newlines(text: str) -> str:
    # CRLF is not a defect -- most SRTs written on Windows have it -- so this is
    # normalized silently rather than reported as a repair.
    text = text.replace("\ufeff", "")
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


_INDEX_LINE = re.compile(r"\d{1,7}")


def _parse_srt(text: str, repairs: list[str]) -> list[tuple[int, int, list[str]]]:
    """Split a SubRip/WebVTT body into raw (start_ms, end_ms, text_lines).

    Scanned line by line rather than by blank-line blocks, so a file that is
    missing its blank separator (or its final newline) still parses instead of
    swallowing the next cue.
    """
    raw: list[list] = []
    current: list | None = None

    for line in text.split("\n"):
        if _looks_like_timing(line):
            # The index line of this cue may be glued to the previous cue's text.
            if current is not None and current[2]:
                if _INDEX_LINE.fullmatch(current[2][-1].strip()):
                    current[2].pop()
                    repairs.append("recovered an index line glued to the previous cue")
                if current[2]:
                    repairs.append("recovered a cue that was missing its blank separator")
            start, end = _parse_timestamp_pair(line)
            if start is None or end is None:
                repairs.append(f"dropped an unreadable timing line: {line[:60]!r}")
                current = None
                continue
            current = [start, end, []]
            raw.append(current)
            continue

        if line.strip() == "":
            current = None  # blank line ends the cue (and hides the next index)
            continue
        if current is None:
            continue  # index line / cue identifier before its timing line
        current[2].append(line)

    return [(int(r[0]), int(r[1]), r[2]) for r in raw]


def _parse_vtt(text: str, repairs: list[str]) -> list[tuple[int, int, list[str]]]:
    if text.lstrip().upper().startswith("WEBVTT"):
        text = re.sub(r"^[ \t]*WEBVTT[^\n]*\n", "", text, count=1, flags=re.I)
    kept: list[str] = []
    skipping = False
    for line in text.split("\n"):
        stripped = line.strip()
        upper = stripped.upper()
        if upper.startswith(("NOTE", "STYLE", "REGION")):
            skipping = True
            continue
        if stripped == "":
            skipping = False
            kept.append(line)
            continue
        if not skipping:
            kept.append(line)
    return _parse_srt("\n".join(kept), repairs)


_ASS_PREFIX = re.compile(r"^\s*dialogue\s*:", re.I)
_ASS_SECTION = re.compile(r"^\s*\[([^\]]+)\]\s*$")
_ASS_DEFAULT_FORMAT = ["layer", "start", "end", "style", "name", "marginl", "marginr", "marginv", "effect", "text"]


def _parse_ass(text: str, repairs: list[str]) -> list[tuple[int, int, list[str]]]:
    """Parse ASS/SSA Dialogue lines using the Events section's Format field order."""
    raw: list[tuple[int, int, list[str]]] = []
    fields = list(_ASS_DEFAULT_FORMAT)
    in_events = False

    for line in text.split("\n"):
        section = _ASS_SECTION.match(line)
        if section:
            in_events = section.group(1).strip().lower() == "events"
            if in_events:
                fields = list(_ASS_DEFAULT_FORMAT)
            continue
        if not in_events:
            continue

        stripped = line.strip()
        if stripped.lower().startswith("format:"):
            declared = [part.strip().lower() for part in stripped.split(":", 1)[1].split(",")]
            if all(name in declared for name in ("start", "end", "text")):
                fields = declared
            else:
                repairs.append(f"ignored an ASS Format line missing Start/End/Text: {stripped[:60]!r}")
            continue

        if not _ASS_PREFIX.match(line):
            continue
        body_line = _ASS_PREFIX.sub("", line, count=1).strip()
        raw_parts = body_line.split(",")
        count = len(fields)
        if len(raw_parts) < count:
            repairs.append("dropped a malformed ASS Dialogue line")
            continue
        text_index = fields.index("text")
        if text_index == count - 1:
            parts = body_line.split(",", count - 1)
        elif len(raw_parts) > count:
            extra = len(raw_parts) - count
            parts = [",".join(raw_parts[: text_index + 1 + extra])] + raw_parts[text_index + 1 + extra :]
        else:
            parts = raw_parts
        if len(parts) < count:
            repairs.append("dropped a malformed ASS Dialogue line")
            continue
        values = {name: parts[i].strip() for i, name in enumerate(fields)}
        start = parse_timestamp_ms(values.get("start", ""))
        end = parse_timestamp_ms(values.get("end", ""))
        if start is None or end is None:
            repairs.append(f"dropped an unreadable ASS timing: {values.get('start')!r}, {values.get('end')!r}")
            continue
        # Keep the raw text exact (including \N escapes); normalize_text handles
        # escapes safely later, without damaging Windows paths.
        raw.append((start, end, [values.get("text", "")]))
    return raw


# --------------------------------------------------------------- text cleanup

# Only real subtitle tags are stripped, so text like "a < b > c" survives.
_TAG = re.compile(
    r"</?(?:i|b|u|s|em|strong|font|ruby|rt|rp|br|p|c|v|lang|span)\b[^>]*>",
    re.I,
)
_BR_RE = re.compile(r"<\s*br\s*/?\s*>", re.I)
# Only ASS override blocks ({...} whose content starts with a backslash or is a
# legacy tag like {Y:i}); literal braces in prose/code/JSON must survive.
_BRACE = re.compile(r"\{\\[^}]*\}|\{[A-Za-z]+:[^}]*\}")
_WS = re.compile(r"[ \t\u00a0\u202f]+")

# Protected spans for text normalization: URLs, emails, paths and dotted tokens
# must not be split or re-spaced. Placeholders use private-use characters.
_PLACEHOLDER_RE = re.compile("\ue000(\\d+)\ue001")
_URL_RE = re.compile(r"\b(?:https?|ftp|file)://[^\s<>\"']+", re.I)
_WWW_RE = re.compile(r"\bwww\.[^\s<>\"']+", re.I)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b")
_WIN_PATH_RE = re.compile(r"(?<![\w])[A-Za-z]:\\[^\s]*")
_UNC_PATH_RE = re.compile(r"\\\\[^\s]+")
_UNIX_PATH_RE = re.compile(r"(?<![\w])/(?:[\w.-]+)(?:/[\w.-]*)*")
_DOTTED_RE = re.compile(r"(?<![\w-])[\w-]+(?:\.[\w-]+)+(?![\w-])")


def _stash(text: str, pattern, store: list[str]) -> str:
    def repl(match):
        store.append(match.group(0))
        return f"\ue000{len(store) - 1}\ue001"

    return pattern.sub(repl, text)


def _restore(text: str, store: list[str]) -> str:
    def repl(match):
        index = int(match.group(1))
        return store[index] if 0 <= index < len(store) else match.group(0)

    return _PLACEHOLDER_RE.sub(repl, text)


def _replace_ass_escapes(text: str) -> str:
    """Replace ASS line/space escapes without touching Windows paths."""
    store: list[str] = []
    out = _stash(text, _WIN_PATH_RE, store)
    out = _stash(out, _UNC_PATH_RE, store)
    out = out.replace("\\N", " ").replace("\\n", " ").replace("\\h", " ")
    return _restore(out, store)


_ABBREV = (
    (re.compile(r"\bMr\.", re.I), "Mister"),
    (re.compile(r"\bMrs\.", re.I), "Missus"),
    (re.compile(r"\bMs\.", re.I), "Miss"),
    (re.compile(r"\bDr\.", re.I), "Doctor"),
    (re.compile(r"\bProf\.", re.I), "Professor"),
    (re.compile(r"\bSt\.", re.I), "Saint"),
    (re.compile(r"\bvs\.?\b", re.I), "versus"),
    (re.compile(r"\betc\.", re.I), "etcetera"),
    (re.compile(r"\be\.g\.", re.I), "for example"),
    (re.compile(r"\bi\.e\.", re.I), "that is"),
    (re.compile(r"\bNo\.\s*(?=\d)", re.I), "number "),
)
_CURRENCY = (("$", "dollars"), ("\u20ac", "euros"), ("\u00a3", "pounds"), ("\u00a5", "yen"))


def _expand_text(text: str) -> str:
    """Text normalization: the things TTS engines read badly.

    Conservative on purpose -- digits are left alone because modern engines read
    them well, while symbols, dashes and hashtags are not. URLs, email
    addresses, file paths and dotted tokens are protected so punctuation
    clean-up can never split them.
    """
    store: list[str] = []
    out = _stash(text, _URL_RE, store)
    out = _stash(out, _WWW_RE, store)
    out = _stash(out, _EMAIL_RE, store)
    out = _stash(out, _WIN_PATH_RE, store)
    out = _stash(out, _UNC_PATH_RE, store)
    out = _stash(out, _UNIX_PATH_RE, store)

    out = out.replace("\u2019", "'").replace("\u2018", "'")
    out = out.replace("\u201c", '"').replace("\u201d", '"')
    # Expand dotted abbreviations before dotted tokens are protected.
    for pattern, replacement in _ABBREV:
        out = pattern.sub(replacement, out)
    out = _stash(out, _DOTTED_RE, store)

    # Em/en dash and ellipsis are pauses, not words.
    out = re.sub(r"\s*[\u2014\u2013]\s*", ", ", out)
    out = re.sub(r"\s*\u2026\s*", ", ", out)
    out = out.replace("&", " and ")
    out = re.sub(r"#(\w[\w-]*)", r"hashtag \1", out)
    out = re.sub(r"(\d)\s*%", r"\1 percent", out)
    out = re.sub(r"(\d)\s*\+\s*(?=\d)", r"\1 plus ", out)
    out = re.sub(r"\bC\+\+", "C plus plus", out)
    for symbol, word in _CURRENCY:
        out = re.sub(
            re.escape(symbol) + r"\s*(\d[\d.,]*)",
            lambda m, w=word: f"{m.group(1)} {w}",
            out,
        )
    out = re.sub(r"(,\s*){2,}", ", ", out)
    out = re.sub(r"^[-\u2013\u2014]\s+", "", out)  # leading dialogue dash
    # Tidy punctuation spacing without splitting repeated punctuation ("NOW!!")
    # or touching protected tokens.
    out = re.sub(r"\s+([,.;!?])", r"\1", out)
    out = re.sub(r"([,.;!?])(?=[^\s\d\\/.,;!?])", r"\1 ", out)
    return _restore(out, store)


def apply_lexicon(text: str, lexicon: dict | None) -> str:
    """Apply pronunciation overrides: whole words, case-insensitive, longest first.

    Used for names and technical terms the engine would get wrong ("SQL" ->
    "sequel", "nginx" -> "engine x"). Runs after normalization so it wins.
    """
    if not text or not lexicon:
        return text
    sources = sorted((source for source in lexicon if source), key=len, reverse=True)
    if not sources:
        return text
    # One pass, so a replacement is never re-scanned by a later rule ("New York"
    # must not then be hit by a "New" rule) and the longest match wins.
    pattern = re.compile(
        "|".join(rf"(?<![\w-]){re.escape(source)}(?![\w-])" for source in sources),
        re.I,
    )
    replacements = {source.lower(): lexicon[source] for source in sources}
    return pattern.sub(lambda m: replacements[m.group(0).lower()], text)


def normalize_text(text: str, *, expand: bool = True, ass_escapes: bool = False) -> str:
    """Turn raw subtitle text into something worth speaking.

    Strips markup/override tags and HTML entities, flattens line breaks, then
    (unless ``expand=False``) expands the symbols and abbreviations TTS engines
    mispronounce. Original text is kept by the loader in ``Cue.raw_text``.
    """
    if not text:
        return ""
    out = _BRACE.sub(" ", text)
    out = _BR_RE.sub(" ", out)
    out = _TAG.sub("", out)
    if ass_escapes:
        out = _replace_ass_escapes(out)
    out = html.unescape(out)
    if expand:
        out = _expand_text(out)
    out = _WS.sub(" ", out)
    out = re.sub(r"\s*\n\s*", " ", out)
    return out.strip()


# --------------------------------------------------------------------- public


def load_subtitles(path: str, *, normalize: bool = True, expand: bool = True) -> LoadResult:
    """Load a subtitle file, repairing what can be repaired.

    Raises FileNotFoundError / ValueError with a readable message when the file
    is missing or yields no usable cues.
    """
    repairs: list[str] = []
    text, encoding = _read_text(path, repairs)
    text = _normalize_newlines(text)
    fmt = detect_format(path, text)

    if fmt == "srt":
        raw = _parse_srt(text, repairs)
    elif fmt == "vtt":
        raw = _parse_vtt(text, repairs)
    elif fmt == "ass":
        raw = _parse_ass(text, repairs)
    else:
        raw = _parse_via_pysubparser(path, fmt, repairs)

    ass_escapes = fmt == "ass"
    cues: list[Cue] = []
    for start, end, body in raw:
        raw_body = "\n".join(body)
        joined = " ".join(body)
        if start > end:
            repairs.append(f"swapped a reversed cue ({start} > {end})")
            start, end = end, start
        if end <= start:
            repairs.append("dropped a cue with zero length")
            continue
        if normalize:
            cue_text = normalize_text(joined, expand=expand, ass_escapes=ass_escapes)
        else:
            cue_text = joined.strip()
        if not cue_text:
            repairs.append("dropped a cue with no text")
            continue
        cues.append(
            Cue(
                index=len(cues) + 1,
                start_ms=int(start),
                end_ms=int(end),
                text=cue_text,
                raw_text=raw_body.strip(),
                speech=cue_text,
            )
        )

    if not cues:
        raise ValueError(f"no usable subtitle cues found in {path}")

    out_of_order = sum(1 for a, b in zip(cues, cues[1:], strict=False) if b.start_ms < a.start_ms)
    if out_of_order:
        cues.sort(key=lambda cue: (cue.start_ms, cue.end_ms))
        for position, cue in enumerate(cues, 1):
            cue.index = position
        repairs.append(f"reordered {out_of_order} out-of-order cue boundary(ies)")

    gaps: list[tuple[int, int, int]] = []
    overlaps: list[tuple[int, int, int]] = []
    for left, right in zip(cues, cues[1:], strict=False):
        if right.start_ms < left.end_ms:
            overlaps.append((left.index, right.index, left.end_ms - right.start_ms))
        elif right.start_ms > left.end_ms:
            gaps.append((left.index, right.index, right.start_ms - left.end_ms))

    return LoadResult(
        cues=cues,
        fmt=fmt,
        encoding=encoding,
        repairs=repairs,
        path=path,
        gaps=gaps,
        overlaps=overlaps,
        out_of_order=out_of_order,
    )


def _parse_via_pysubparser(path: str, fmt: str, repairs: list[str]) -> list[tuple[int, int, list[str]]]:
    """Fallback path for formats we do not parse ourselves (.sub, .txt)."""
    try:
        from pysubparser import parser as _parser
    except Exception as e:  # pragma: no cover - dependency is pinned
        raise ValueError(f"cannot read .{fmt} files: {e}") from e
    try:
        parsed = list(_parser.parse(path))
    except Exception as e:
        raise ValueError(f"cannot read {path} as .{fmt}: {e}") from e
    repairs.append(f"read .{fmt} via pysubparser")
    out: list[tuple[int, int, list[str]]] = []
    for sub in parsed:

        def _ms(t):
            return ((t.hour * 60 + t.minute) * 60 + t.second) * 1000 + t.microsecond // 1000

        body = getattr(sub, "lines", None) or [getattr(sub, "text", "") or ""]
        out.append((_ms(sub.start), _ms(sub.end), list(body)))
    return out
