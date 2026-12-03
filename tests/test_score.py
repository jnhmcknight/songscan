"""Sheet music as MusicXML: tidying, reading, moving to another key, drawing."""

import re

import pytest
from music21 import harmony, key, note

from songscan import ScanError
from songscan import score as sc
from tests.conftest import LEAD_SHEET


def _chords(musicxml: str) -> list[str]:
    return [sc.chord_name(c) for c in sc.load(musicxml).flatten().getElementsByClass(harmony.ChordSymbol)]


def _notes(musicxml: str) -> list[str]:
    return [n.nameWithOctave for n in sc.load(musicxml).flatten().getElementsByClass(note.Note)]


def _harmony(
    step: str, kind: str, degrees: str = "", *, alter: int = 0, text: str = "", bass: str = ""
) -> str:
    """A chord symbol, in MusicXML."""
    root = f"<root-step>{step}</root-step>" + (f"<root-alter>{alter}</root-alter>" if alter else "")
    kind_text = f' text="{text}"' if text else ""
    return f"<harmony><root>{root}</root><kind{kind_text}>{kind}</kind>{bass}{degrees}</harmony>"


def _degree(value: int, alter: int, type_: str) -> str:
    return (
        f"<degree><degree-value>{value}</degree-value><degree-alter>{alter}</degree-alter>"
        f"<degree-type>{type_}</degree-type></degree>"
    )


def _piano(staff: str) -> str:
    """A bar for piano, with a chord and a dynamic on *staff* (none if "")."""

    def whole(step: str, octave: int, n: int) -> str:
        return (
            f"<note><pitch><step>{step}</step><octave>{octave}</octave></pitch><duration>4</duration>"
            f"<voice>{n}</voice><type>whole</type><staff>{n}</staff></note>"
        )

    return (
        '<?xml version="1.0"?><score-partwise version="4.0"><part-list><score-part id="P1">'
        '<part-name>Piano</part-name></score-part></part-list><part id="P1"><measure number="1">'
        "<attributes><divisions>1</divisions><key><fifths>0</fifths></key><time><beats>4</beats>"
        '<beat-type>4</beat-type></time><staves>2</staves><clef number="1"><sign>G</sign><line>2</line>'
        '</clef><clef number="2"><sign>F</sign><line>4</line></clef></attributes>'
        f'<direction placement="below"><direction-type><dynamics><mf/></dynamics></direction-type>{staff}'
        f'<sound dynamics="80"/></direction>'
        f"<harmony><root><root-step>C</root-step></root><kind>major</kind>{staff}</harmony>"
        f"{whole('C', 5, 1)}<backup><duration>4</duration></backup>{whole('C', 3, 2)}"
        "</measure></part></score-partwise>"
    )


def _sharps(musicxml: str) -> int:
    return sc.load(musicxml).flatten().getElementsByClass(key.KeySignature).first().sharps


class TestReading:
    def test_meta(self):
        meta = sc.score_meta(sc.load(LEAD_SHEET))
        assert (meta.title, meta.artists, meta.key, meta.tempo, meta.time) == (
            "Amazing Grace",
            ["John Newton"],
            "G",
            "72",
            "3/4",
        )

    def test_lead_sheet_chart(self):
        assert sc.score_chordpro(sc.load(LEAD_SHEET)) == (
            "{start_of_verse: Verse}\nA[G]mazing grace [C]how sweet [G]the [Em]sound\n{end_of_verse}"
        )

    def test_verses(self):
        score = sc.load(LEAD_SHEET)
        for n in score.flatten().getElementsByClass(note.Note):
            n.lyrics.append(note.Lyric(text="la", number=2))
        chart = sc.score_chordpro(sc.load(sc.to_musicxml(score)))
        assert "{start_of_verse: Verse 1}\nA[G]mazing" in chart
        assert "{start_of_verse: Verse 2}\nla [G]la la la [C]la la [G]la [Em]la\n{end_of_verse}" in chart

    def test_no_chords_no_chart(self):
        score = sc.load(LEAD_SHEET)
        for symbol in list(score.recurse().getElementsByClass(harmony.ChordSymbol)):
            symbol.activeSite.remove(symbol)
        assert sc.score_chordpro(sc.load(sc.to_musicxml(score))) is None

    def test_clean(self):
        cleaned = sc.clean(LEAD_SHEET)
        assert cleaned.startswith("<?xml")
        assert sc.clean(cleaned) == cleaned

    @pytest.mark.parametrize(
        "musicxml", ["", "<score-partwise", "<html></html>", '<?xml version="1.0"?><score-partwise/>']
    )
    def test_not_musicxml(self, musicxml):
        with pytest.raises(ScanError):
            sc.clean(musicxml)

    @pytest.mark.parametrize("staff", ["", "<staff>2</staff>"])
    def test_marks_once_on_a_piano(self, staff):
        # Without a <staff>, music21 would put the chord and the dynamic on
        # both of the piano's staves; with one, they stay where they are
        musicxml = _piano(staff)
        for written in (sc.clean(musicxml), sc.transpose(musicxml, "D")):
            assert (written.count("<harmony"), written.count("<dynamics")) == (1, 1)
        staves = [len(p.flatten().getElementsByClass(harmony.ChordSymbol)) for p in sc.load(musicxml).parts]
        assert staves == ([0, 1] if staff else [1, 0])
        svg = sc.render(musicxml)[0]
        assert (svg.count('class="harm"'), svg.count('class="dynam"')) == (1, 1)

    @pytest.mark.parametrize(
        ("harmony_xml", "name"),
        [
            (_harmony("C", "major"), "C"),
            (_harmony("B", "minor-seventh", alter=-1), "Bbm7"),
            (_harmony("C", "major-ninth"), "Cmaj9"),
            (_harmony("C", "diminished-seventh"), "Cdim7"),
            (_harmony("C", "half-diminished"), "Cm7b5"),
            (_harmony("C", "augmented"), "Caug"),
            (_harmony("C", "augmented-seventh"), "C7#5"),
            (_harmony("C", "major-minor"), "Cm(maj7)"),
            (_harmony("C", "suspended-fourth"), "Csus4"),
            (_harmony("C", "suspended-fourth", _degree(7, -1, "add")), "C7sus4"),
            (_harmony("C", "suspended-second", _degree(7, 0, "add")), "Cmaj7sus2"),
            (_harmony("C", "power", text="5"), "C5"),
            (_harmony("C", "major", _degree(9, 0, "add"), text="add9"), "Cadd9"),
            (_harmony("C", "minor", _degree(9, 0, "add")), "Cmadd9"),
            (_harmony("C", "major", _degree(2, 0, "add")), "C2"),
            (_harmony("C", "major", _degree(11, 1, "add")), "Cadd#11"),
            (_harmony("C", "dominant", _degree(9, -1, "add") + _degree(11, 1, "add")), "C7b9#11"),
            (_harmony("C", "dominant", _degree(13, 0, "add")), "C7add13"),
            (_harmony("C", "dominant", _degree(5, -1, "alter")), "C7b5"),
            (_harmony("C", "major", _degree(3, 0, "subtract")), "C(no3)"),
            (
                _harmony(
                    "D", "major", bass="<bass><bass-step>F</bass-step><bass-alter>1</bass-alter></bass>"
                ),
                "D/F#",
            ),
            (_harmony("C", "none"), "N.C."),
        ],
    )
    def test_chord_names(self, harmony_xml, name):
        musicxml = LEAD_SHEET.replace("<harmony", f"{harmony_xml}<harmony", 1)
        assert _chords(musicxml)[0] == name
        assert _chords(sc.clean(musicxml))[0] == name


class TestTranspose:
    def test_to_a_flat_key(self):
        moved = sc.transpose(LEAD_SHEET, "B♭")
        assert _chords(moved) == ["Bb", "Eb", "Bb", "Gm"]
        assert _sharps(moved) == -2
        assert _notes(moved)[:3] == ["F4", "B-4", "D5"]
        assert sc.score_meta(sc.load(moved)).key == "Bb"

    def test_to_a_sharp_key(self):
        moved = sc.transpose(LEAD_SHEET, "F#")
        assert _chords(moved) == ["F#", "B", "F#", "D#m"]
        assert _sharps(moved) == 6

    def test_the_nearer_way(self):
        assert _notes(sc.transpose(LEAD_SHEET, "D"))[0] == "A3"  # down a fourth, not up a fifth
        assert _notes(sc.transpose(LEAD_SHEET, "A"))[0] == "E4"  # up a tone

    def test_same_key(self):
        assert sc.transpose(LEAD_SHEET, "G") == LEAD_SHEET

    def test_not_a_key(self):
        assert sc.transpose(LEAD_SHEET, "nope") == LEAD_SHEET


class TestRender:
    def test_svg(self):
        (page,) = sc.render(LEAD_SHEET, "Bb")
        assert page.startswith("<svg")
        # Chord names and tempo in plain text, not verovio's music font
        assert re.search(r">Bb<", page)
        assert ">72 bpm<" in page
        assert not re.search(r'font-family="Leipzig"[^>]*>[--]<', page)

    def test_pdf(self):
        pdf = sc.render(LEAD_SHEET, format="pdf")
        assert pdf.startswith(b"%PDF")

    def test_on_a_thread_of_its_own(self):
        """verovio only knows where its fonts are on the thread that imported
        it: render says, wherever it is drawn (a web server's request)."""
        import threading

        pages = []
        thread = threading.Thread(target=lambda: pages.extend(sc.render(LEAD_SHEET, "Bb")))
        thread.start()
        thread.join(timeout=10)
        (page,) = pages
        assert page.startswith("<svg") and ">Bb<" in page

    def test_resources_given(self, tmp_path):
        with pytest.raises(ScanError, match="fonts couldn't be found"):
            sc.render(LEAD_SHEET, resources=str(tmp_path / "nowhere"))
        assert sc.render(LEAD_SHEET, resources=sc.resource_path())[0].startswith("<svg")

    def test_resources_from_the_environment(self, monkeypatch, tmp_path):
        monkeypatch.setenv(sc.RESOURCE_PATH_ENV, str(tmp_path / "nowhere"))
        assert sc.resource_path() == str(tmp_path / "nowhere")
        with pytest.raises(ScanError, match="fonts couldn't be found"):
            sc.render(LEAD_SHEET)
