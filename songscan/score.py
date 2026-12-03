"""Sheet music, as MusicXML: tidied up, read for the song's details (and, for
a lead sheet, its chord chart), moved to another key, and drawn.

Needs the "score" extra (music21, verovio, svglib). music21 is large and
slow to import, so this is imported only when sheet music is read or drawn.
"""

import io
import os
import re
from importlib.resources import files
from typing import Literal, overload
from xml.etree import ElementTree

import verovio
from music21 import converter, expressions, harmony, interval, layout, pitch, stream, tempo
from music21 import key as m21key
from music21 import meter
from music21.musicxml.m21ToXml import GeneralObjectExporter
from reportlab.graphics import renderPDF
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from svglib.svglib import svg2rlg

from .models import ScanError, ScanMeta

# A lead sheet's chart has this many bars to a line, when it doesn't say
BARS_PER_LINE = 4

# Drawing: verovio's page, in its units (A4's shape: a narrower page, for a
# larger staff on the page drawn), and the SVG's zoom
_PAGE = {"pageWidth": 1500, "pageHeight": 2121, "scale": 100}

# Accidentals verovio draws in its music font in text (chord names), which
# neither the PDF nor every SVG viewer has: as letters, in the text's font
_TEXT_ACCIDENTALS = {
    "\uea64": "b",  # in chord symbols
    "\uea65": "",
    "\uea66": "#",
    "\ue260": "b",
    "\ue261": "",
    "\ue262": "#",
    "\ue263": "##",
    "\ue264": "bb",
}
_MUSIC_FONT_TEXT = re.compile(
    r'(<tspan font-size="\d+px">[^<]*)(</tspan>)\s*<tspan font-family="Leipzig" font-size="\d+px">([^<])</tspan>'
)

# Where verovio's fonts are, when render isn't told: SONGSCAN_VEROVIO_RESOURCES,
# else those it comes with
RESOURCE_PATH_ENV = "SONGSCAN_VEROVIO_RESOURCES"


def resource_path() -> str:
    """Where verovio's fonts (its resources) are drawn from by default:
    $SONGSCAN_VEROVIO_RESOURCES, else those verovio comes with.

    verovio keeps its own default per thread, and sets it only on the thread
    that imports it: on any other (a web server's request) it looks where its
    wheel was built, and can't draw. So render always says where they are."""
    return os.environ.get(RESOURCE_PATH_ENV) or str(files("verovio") / "data")


_KEY_RE = re.compile(r"^\s*([A-Ga-g])([#♯b♭]?)(m|min|minor)?\s*$")


def load(musicxml: str) -> stream.Score:
    """The score *musicxml* writes; ScanError if it isn't one."""
    try:
        score = converter.parseData(_staffed(musicxml), format="musicxml")
    except Exception as error:  # music21 raises many kinds
        raise ScanError(f"This isn't MusicXML that can be read: {error}") from error
    if not isinstance(score, stream.Score) or not score.parts or not score.flatten().notes:
        raise ScanError("This MusicXML has no music in it.")
    return score


def _staffed(musicxml: str) -> str:
    """*musicxml* with each chord symbol and direction (dynamics, words,
    tempo…) that doesn't say which staff it's on put on the first, as
    MusicXML takes it to be, in a part of more than one staff (a piano's).
    music21 puts such a mark on every staff of the part, so that it would be
    drawn, and written out, once a staff. Unchanged if it isn't XML that can
    be read (music21 then says why), or has no such part."""
    try:
        root = ElementTree.fromstring(musicxml)
    except ElementTree.ParseError:
        return musicxml
    changed = False
    for part in root.iter("part"):
        if not any((s.text or "").strip() not in ("", "1") for s in part.iter("staves")):
            continue
        for measure in part.iter("measure"):
            for mark in measure:
                if mark.tag not in ("harmony", "direction") or mark.find("staff") is not None:
                    continue
                staff = ElementTree.Element("staff")
                staff.text = "1"
                # In its place: a direction's <sound> and <listening> come after it
                after = next((i for i, child in enumerate(mark) if child.tag in ("sound", "listening")), None)
                mark.insert(len(mark) if after is None else after, staff)
                changed = True
    return ElementTree.tostring(root, encoding="unicode") if changed else musicxml


def to_musicxml(score: stream.Score) -> str:
    return GeneralObjectExporter(score).parse().decode("utf-8")


def clean(musicxml: str) -> str:
    """*musicxml* as music21 writes it: well-formed and consistent, whatever
    wrote it. ScanError if it can't be read."""
    return to_musicxml(load(musicxml))


# --- What the score says ---


def key_name(key: m21key.Key | m21key.KeySignature) -> str:
    """A key as ChordPro writes it: "G", "Bb", "F#m"."""
    if not isinstance(key, m21key.Key):
        key = key.asKey("major")
    name = _ascii(key.tonic.name)
    return f"{name}m" if key.mode == "minor" else name


def written_key(score: stream.Score) -> str | None:
    """The key the score is written in: as it says, or else as it sounds."""
    first = score.flatten().getElementsByClass(m21key.KeySignature).first()
    if isinstance(first, m21key.Key):
        return key_name(first)
    try:
        heard = score.analyze("key")
    except Exception:  # nothing to analyze
        heard = None
    if first is None:
        return key_name(heard) if isinstance(heard, m21key.Key) else None
    # A key signature alone: major, unless it sounds like its relative minor
    return key_name(heard if isinstance(heard, m21key.Key) and heard.sharps == first.sharps else first)


def score_meta(score: stream.Score) -> ScanMeta:
    """The song's details, as the score gives them."""
    md = score.metadata
    flat = score.flatten()
    times = flat.getElementsByClass(meter.TimeSignature)
    marks = flat.getElementsByClass(tempo.MetronomeMark)
    bpm = marks[0].number if marks else None
    return ScanMeta(
        title=(md.bestTitle if md else None) or None,
        artists=[str(c) for c in (md.composers if md else ())],
        key=written_key(score),
        tempo=str(round(bpm)) if bpm else None,
        time=times[0].ratioString if times else None,
        copyright=[str(md.copyright)] if md and md.copyright else [],
    )


def score_chordpro(score: stream.Score) -> str | None:
    """A lead sheet's chord chart, in ChordPro: its lyrics, verse by verse,
    with each chord before the syllable it falls on. None when the score has
    no lyrics, or no chords."""
    part = next((p for p in score.parts if any(n.lyrics for n in p.flatten().notes)), None)
    if part is None:
        return None
    # Each chord with where it falls in the piece (an element's own offset
    # follows whichever stream last held it)
    chords = _chords_at(part.flatten()) or _chords_at(score.flatten())
    if not chords:
        return None

    measures = list(part.getElementsByClass(stream.Measure))
    # Lines end where the score starts a new system, or else every few bars
    starts = {
        i for i, m in enumerate(measures) if any(s.isNew for s in m.getElementsByClass(layout.SystemLayout))
    }
    if len(starts) < 2:
        starts = set(range(0, len(measures), BARS_PER_LINE))

    verses = sorted({lyric.number for n in part.flatten().notes for lyric in n.lyrics})
    sections = []
    for number in verses:
        lines, line = [], ""
        pending = list(chords)
        for index, measure in enumerate(measures):
            if index in starts and line.strip():
                lines.append(line.strip())
                line = ""
            for n in measure.notes:
                if isinstance(n, harmony.ChordSymbol):
                    continue
                at = measure.offset + n.offset
                lyric = next((lyr for lyr in n.lyrics if lyr.number == number), None)
                if lyric is None:
                    continue
                while pending and pending[0][0] <= at:
                    line += f"[{chord_name(pending.pop(0)[1])}]"
                line += lyric.text or ""
                if lyric.syllabic in (None, "single", "end"):
                    line += " "
        line += "".join(f"[{chord_name(c)}]" for _, c in pending)
        if line.strip():
            lines.append(line.strip())
        label = f"Verse {number}" if len(verses) > 1 else "Verse"
        sections.append("\n".join([f"{{start_of_verse: {label}}}", *lines, "{end_of_verse}"]))
    return "\n\n".join(sections)


def _chords_at(flat: stream.Stream) -> list[tuple[float, harmony.ChordSymbol]]:
    found = [(float(flat.elementOffset(c)), c) for c in flat.getElementsByClass(harmony.ChordSymbol)]
    return sorted(found, key=lambda pair: pair[0])


# Each kind of chord music21 knows, as charts write it after the root
_KINDS = {
    "major": "",
    "minor": "m",
    "augmented": "aug",
    "diminished": "dim",
    "dominant-seventh": "7",
    "major-seventh": "maj7",
    "minor-major-seventh": "m(maj7)",
    "minor-seventh": "m7",
    "augmented-major-seventh": "maj7#5",
    "augmented-seventh": "7#5",
    "half-diminished-seventh": "m7b5",
    "diminished-seventh": "dim7",
    "seventh-flat-five": "7b5",
    "major-sixth": "6",
    "minor-sixth": "m6",
    "major-ninth": "maj9",
    "dominant-ninth": "9",
    "minor-major-ninth": "m(maj9)",
    "minor-ninth": "m9",
    "augmented-major-ninth": "maj9#5",
    "augmented-dominant-ninth": "9#5",
    "half-diminished-ninth": "m9b5",
    "half-diminished-minor-ninth": "m7b5b9",
    "diminished-ninth": "dim9",
    "diminished-minor-ninth": "dim7b9",
    "dominant-11th": "11",
    "major-11th": "maj11",
    "minor-major-11th": "m(maj11)",
    "minor-11th": "m11",
    "augmented-major-11th": "maj11#5",
    "augmented-11th": "11#5",
    "half-diminished-11th": "m11b5",
    "diminished-11th": "dim11",
    "major-13th": "maj13",
    "dominant-13th": "13",
    "minor-major-13th": "m(maj13)",
    "minor-13th": "m13",
    "augmented-major-13th": "maj13#5",
    "augmented-dominant-13th": "13#5",
    "half-diminished-13th": "m13b5",
    "suspended-second": "sus2",
    "suspended-fourth": "sus4",
    "suspended-fourth-seventh": "7sus4",
    "power": "5",
    "pedal": "",
}
# Kinds with no seventh, to which a sharp or flat note is added as "addb9"
# (with a seventh, as "7b9"; a natural one is "add9" to either)
_TRIADS = {"major", "minor", "augmented", "diminished", "major-sixth", "minor-sixth", "power", "pedal"}
_ACCIDENTALS = {-2: "bb", -1: "b", 0: "", 1: "#", 2: "##"}


def chord_name(symbol: harmony.ChordSymbol) -> str:
    """A chord symbol as charts write it: "Bb", "Cadd9", "G7sus4", "D/F#",
    not music21's "B-", "C add 9", "Gsus add b7". Its kind and the notes
    added, altered or left out, not the text it was written with."""
    kind = symbol.chordKind
    root = symbol.root()
    if kind not in _KINDS or root is None:
        return re.sub(r"(^|/)([A-G])-", r"\1\2b", symbol.figure)
    suffix = _KINDS[kind]
    for change in symbol.getChordStepModifications():
        semitones = int(change.interval.semitones) if change.interval else 0
        accidental = _ACCIDENTALS.get(semitones, "")
        degree = change.degree
        if change.modType == "subtract":
            suffix += f"(no{degree})"
        elif change.modType == "add" and degree == 7 and kind.startswith("suspended-"):
            # A seventh before the suspension: "7sus4", "maj7sus2"
            suffix = ("7" if semitones < 0 else "maj7") + suffix
        elif change.modType == "add" and kind == "major" and (degree, semitones) == (2, 0):
            suffix += "2"
        elif change.modType == "add" and (not accidental or kind in _TRIADS or kind.startswith("suspended-")):
            suffix += f"add{accidental}{degree}"
        else:
            suffix += f"{accidental}{degree}"
    bass = symbol.bass()
    slash = f"/{_ascii(bass.name)}" if bass is not None and bass.name != root.name else ""
    return f"{_ascii(root.name)}{suffix}{slash}"


# --- Another key ---


def transpose(musicxml: str, key: str) -> str:
    """*musicxml* moved to *key* ("Bb", "B♭", "F#m"…): its notes, key
    signatures and chord symbols, by the nearer way up or down, spelled as
    *key* is."""
    score = load(musicxml)
    moved = _transposed(score, key)
    return musicxml if moved is score else to_musicxml(moved)


def _transposed(score: stream.Score, key: str) -> stream.Score:
    target = _tonic(key)
    source = written_key(score)
    if source is None or target is None:
        return score
    start = pitch.Pitch(_m21(_tonic(source) or "C"), octave=4)
    end = pitch.Pitch(_m21(target), octave=4)
    if end.ps - start.ps > 6:
        end.octave = 3
    elif start.ps - end.ps > 6:
        end.octave = 5
    if start.nameWithOctave == end.nameWithOctave:
        return score
    moved = score.transpose(interval.Interval(start, end))
    return moved if isinstance(moved, stream.Score) else score


def _tonic(key: str) -> str | None:
    """The tonic of a key as given ("B♭m" → "Bb"); None if it isn't one."""
    m = _KEY_RE.match(key.replace("♭", "b").replace("♯", "#"))
    return f"{m.group(1).upper()}{m.group(2)}" if m else None


def _m21(name: str) -> str:
    """A note's name as music21 writes it: "B-", "F#"."""
    return name[0] + name[1:].replace("b", "-")


def _ascii(name: str) -> str:
    return name[0] + name[1:].replace("-", "b")


# --- Drawing ---


@overload
def render(
    musicxml: str,
    key: str | None = None,
    *,
    format: Literal["svg"] = "svg",
    resources: str | None = None,
) -> list[str]: ...
@overload
def render(
    musicxml: str, key: str | None = None, *, format: Literal["pdf"], resources: str | None = None
) -> bytes: ...


def render(
    musicxml: str,
    key: str | None = None,
    *,
    format: Literal["svg", "pdf"] = "svg",
    resources: str | None = None,
) -> list[str] | bytes:
    """The score drawn, in *key* if given: a page of SVG each, or a PDF.

    *resources*: where verovio's fonts are (by default, resource_path())."""
    score = load(musicxml)
    if key:
        score = _transposed(score, key)
    _tempo_as_text(score)

    toolkit = verovio.toolkit(False)
    path = resources or resource_path()
    if not toolkit.setResourcePath(path):
        raise ScanError(f"verovio's fonts couldn't be found in {path}.")
    toolkit.setOptions(
        _PAGE | {"header": "none", "footer": "none", "breaks": "auto", "adjustPageHeight": format == "svg"}
    )
    if not toolkit.loadData(to_musicxml(score)):
        raise ScanError("This sheet music couldn't be drawn.")
    pages = [_plain_accidentals(toolkit.renderToSVG(page)) for page in range(1, toolkit.getPageCount() + 1)]
    return pages if format == "svg" else _pdf(pages)


def _plain_accidentals(svg: str) -> str:
    """Chord names' sharps and flats as "#" and "b", in with the letter
    before them (svglib draws each piece of text where its text starts)."""

    def plain(m: re.Match) -> str:
        text = _TEXT_ACCIDENTALS.get(m.group(3))
        return m.group(0) if text is None else f"{m.group(1)}{text}{m.group(2)}"

    return _MUSIC_FONT_TEXT.sub(plain, svg)


def _tempo_as_text(score: stream.Score) -> None:
    """Tempo marks as words ("72 bpm"): verovio draws a mark's note in its
    music font, which neither the PDF nor every SVG viewer has."""
    for mark in list(score.recurse().getElementsByClass(tempo.MetronomeMark)):
        site = mark.activeSite
        if site is None:
            continue
        words = expressions.TextExpression(f"{round(mark.number)} bpm" if mark.number else (mark.text or ""))
        words.placement = "above"  # pyright: ignore[reportAttributeAccessIssue]
        offset = mark.getOffsetBySite(site)
        site.remove(mark)
        if words.content:
            site.insert(offset, words)


def _pdf(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf, pagesize=A4)
    width, height = A4
    for svg in pages:
        drawing = svg2rlg(io.StringIO(svg))
        if drawing is None:
            continue
        zoom = width / drawing.width
        drawing.scale(zoom, zoom)
        renderPDF.draw(drawing, pdf, 0, height - drawing.height * zoom)
        pdf.showPage()
    pdf.save()
    return buf.getvalue()
