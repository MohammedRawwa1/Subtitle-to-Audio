"""Preservation and regression tests for the fixed pipeline bugs.

These cover text/meaning/timing preservation, the eight reported defects, and
the new report validation sections. They need no TTS engine.
"""

import asyncio
import sys
import types

import pytest
from pydub import AudioSegment

import pipeline
import pipeline_core as pc
import subtitle_io as S
import tts_engines as te
from subtitle_io import Cue, LoadResult, apply_lexicon, load_subtitles, normalize_text


def write(tmp_path, name, body):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return str(path)


# --------------------------------------------------------------- preservation


def test_lexicon_changes_speech_not_original_text(tmp_path):
    path = write(tmp_path, "x.srt", "1\n00:00:00,000 --> 00:00:02,500\nThe SQL server is down.\n")
    result = load_subtitles(path)
    cue = result.cues[0]
    assert cue.raw_text == "The SQL server is down."
    assert cue.text == cue.raw_text
    assert cue.spoken == cue.raw_text

    cue.speech = apply_lexicon(cue.spoken, {"SQL": "sequel"})
    unit = pc.build_units([cue])[0]
    assert unit.text == "The SQL server is down."  # subtitle text unchanged
    assert unit.speak == "The sequel server is down."  # speech form changed
    assert cue.raw_text == "The SQL server is down."


def test_raw_markup_text_is_preserved_separately_from_normalized_text(tmp_path):
    body = "1\n00:00:00,000 --> 00:00:02,000\n<i>Raw</i> &amp; 50% text\n"
    cue = load_subtitles(write(tmp_path, "raw.srt", body)).cues[0]
    assert cue.raw_text == "<i>Raw</i> &amp; 50% text"
    assert cue.text == "Raw and 50 percent text"


def test_check_cue_coverage_reports_missing_and_duplicate():
    cues = [Cue(1, 0, 1000, "one"), Cue(2, 1000, 2000, "two")]
    units = pc.build_units([cues[0]])
    coverage = pc.check_cue_coverage(cues, units)
    assert coverage["missing"] == [2]
    assert not coverage["complete"]

    duplicate_units = pc.build_units([cues[0], cues[1], cues[1]], stitch=False)
    coverage = pc.check_cue_coverage(cues, duplicate_units)
    assert coverage["duplicates"] == [2]


# ------------------------------------------------------------- text protection


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Visit example.com now", "Visit example.com now"),
        ("Go to https://example.com/a.b?x=1.5.", "Go to https://example.com/a.b?x=1.5."),
        ("Open C:\\Users\\me now", "Open C:\\Users\\me now"),
        ("It costs 3.14 dollars", "It costs 3.14 dollars"),
        ("Email me at a.b@example.com today", "Email me at a.b@example.com today"),
        ("Use node.js and e.g. this", "Use node.js and for example this"),
        ("NOW!!", "NOW!!"),
        ("Wait... what?", "Wait... what?"),
    ],
)
def test_normalize_text_preserves_urls_paths_and_repeated_punctuation(raw, expected):
    assert normalize_text(raw) == expected


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("Use {braces} in code", "Use {braces} in code"),
        ("The set {1, 2} is small", "The set {1, 2} is small"),
        ('JSON: {"a": 1}', 'JSON: {"a": 1}'),
        ("{\\an8}Top", "Top"),
        ("{\\i1}Hi{\\i0}", "Hi"),
    ],
)
def test_literal_braces_survive_ass_overrides_are_stripped(raw, expected):
    assert normalize_text(raw) == expected


# --------------------------------------------------------------- timestamps


@pytest.mark.parametrize(
    "token",
    [
        "garbage 00:00:01,000 garbage",
        "xx00:00:01,000yy",
        "00:00:99,000",
        "00:99:00,000",
        "00:00:01,abc",
        "",
    ],
)
def test_parse_timestamp_rejects_junk_and_out_of_range(token):
    assert S.parse_timestamp_ms(token) is None


@pytest.mark.parametrize(
    "token, expected",
    [
        ("00:00:01,000", 1000),
        ("1:2:3,4", 3723400),
        ("01:02.500", 62500),
        ("0:00:01.50", 1500),
    ],
)
def test_parse_timestamp_accepts_valid_forms(token, expected):
    assert S.parse_timestamp_ms(token) == expected


# -------------------------------------------------------------------- formats


def test_ass_uses_the_declared_format_order_and_ignores_other_sections(tmp_path):
    body = (
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize\n"
        "Style: Default,Arial,20\n\n"
        "[Events]\n"
        "Format: Text, Start, End\n"
        "Dialogue: Hello, there,0:00:01.00,0:00:03.00\n"
    )
    result = load_subtitles(write(tmp_path, "custom.ass", body))
    assert result.fmt == "ass"
    assert len(result.cues) == 1
    cue = result.cues[0]
    assert (cue.start_ms, cue.end_ms) == (1000, 3000)
    assert cue.text == "Hello, there"


def test_ass_line_break_does_not_damage_windows_path(tmp_path):
    body = (
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:00:01.00,0:00:03.00,Default,,0,0,0,,Open C:\\new\\file now\\Nnext line\n"
    )
    result = load_subtitles(write(tmp_path, "path.ass", body))
    assert result.cues[0].text == "Open C:\\new\\file now next line"
    assert "C:\\new" in result.cues[0].raw_text


# ------------------------------------------------------------ timeline checks


def test_loader_reports_overlaps_gaps_and_out_of_order(tmp_path):
    body = (
        "1\n00:00:00,000 --> 00:00:01,000\nFirst\n\n"
        "2\n00:00:00,800 --> 00:00:02,000\nSecond overlaps\n\n"
        "3\n00:00:02,500 --> 00:00:03,000\nThird has a gap\n"
    )
    result = load_subtitles(write(tmp_path, "timeline.srt", body))
    assert result.overlaps == [(1, 2, 200)]
    assert result.gaps == [(2, 3, 500)]

    unordered = "1\n00:00:03,000 --> 00:00:04,000\nLater\n\n2\n00:00:00,000 --> 00:00:01,000\nEarlier\n"
    result = load_subtitles(write(tmp_path, "unordered.srt", unordered))
    assert result.out_of_order == 1
    assert [c.start_ms for c in result.cues] == [0, 3000]
    assert any("out-of-order" in note for note in result.repairs)


# --------------------------------------------------------- gender and language


@pytest.mark.parametrize(
    "text, expected",
    [
        ("The cat sat on the mat.", "neutral"),
        ("He is here with the others.", "male"),
        ("She is here.", "female"),
        ("The woman left.", "female"),
        ("The women left.", "female"),
    ],
)
def test_voice_gender_uses_whole_words(text, expected):
    assert te.detect_voice_gender(text) == expected


def test_latin_language_detection_and_auto_voice():
    assert te.detect_language("Bonjour, je suis ici avec vous.") == "fr"
    assert te.detect_language("Guten Tag, wie geht es Ihnen?") == "de"
    assert te.detect_language("Hola, ¿cómo estás?") == "es"
    assert te.detect_language("Hello there") is None
    chosen = te.pick_auto_voice("Bonjour, je suis ici avec vous.", "male")
    assert chosen == te.EDGE_VOICE_CHOICES["fr"]["male"][0]
    assert te.voice_language(chosen) == "fr"


# ----------------------------------------------------------- engine behaviour


def test_single_engine_chain_is_still_probed(tmp_path):
    calls = {"n": 0}

    class FakeEngine(te.TTSEngine):
        name = "edge_tts"
        needs_network = True

        def available(self):
            return True, "ok"

        async def render(self, text, voice, speed, out_path):
            calls["n"] += 1
            return False

    engine = FakeEngine()
    chain = asyncio.run(te.filter_reachable([engine], str(tmp_path)))
    assert calls["n"] == 1
    assert chain == [engine]  # a lone dead engine is kept as a last resort


def test_edge_prosody_options_reach_the_engine_and_cache_key(tmp_path, monkeypatch):
    calls = []

    class FakeCommunicate:
        def __init__(self, text, voice, rate=None, volume=None, pitch=None, proxy=None):
            calls.append({"volume": volume, "pitch": pitch})

        async def save(self, path):
            with open(path, "wb") as f:
                f.write(b"x")

    module = types.ModuleType("edge_tts")
    module.Communicate = FakeCommunicate
    monkeypatch.setitem(sys.modules, "edge_tts", module)

    engine = te.EdgeEngine(pitch="-5Hz", volume="-10%", retries=1)
    assert asyncio.run(engine.render_async("hello", "en-US-JennyNeural", 1.0, str(tmp_path / "a.mp3")))
    assert calls[-1] == {"volume": "-10%", "pitch": "-5Hz"}
    assert engine.cache_variant() != te.EdgeEngine().cache_variant()


def test_piper_render_streams_chunks_into_a_valid_wav(tmp_path, monkeypatch):
    class SynthesisConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class Voice:
        def __init__(self):
            self.config = types.SimpleNamespace(sample_rate=16000)

        def synthesize(self, text, syn_config=None):
            for _ in range(3):
                yield types.SimpleNamespace(audio_int16_bytes=b"\x00\x01" * 80)

    piper_mod = types.ModuleType("piper")
    config_mod = types.ModuleType("piper.config")
    config_mod.SynthesisConfig = SynthesisConfig
    piper_mod.config = config_mod

    class PiperVoice:
        @staticmethod
        def load(path):
            return Voice()

    piper_mod.PiperVoice = PiperVoice
    monkeypatch.setitem(sys.modules, "piper", piper_mod)
    monkeypatch.setitem(sys.modules, "piper.config", config_mod)
    monkeypatch.setattr(te.PiperEngine, "_local", te.threading.local())

    out = tmp_path / "stream.wav"
    engine = te.PiperEngine(model=str(tmp_path / "voice.onnx"))
    assert engine.render("hello there", str(tmp_path / "voice.onnx"), 1.0, str(out))
    audio = AudioSegment.from_wav(str(out))
    assert len(audio) == 15  # 3 chunks x 80 samples at 16 kHz = 15 ms
    assert not (tmp_path / "stream.wav.part").exists()


# ------------------------------------------------------------ report checks


def _basic_report(clipped_pct=0.0, lexicon=None):
    cue = Cue(
        index=1,
        start_ms=0,
        end_ms=2000,
        text="One line of speech.",
        raw_text="One line of speech.",
        speech="One line of speech.",
    )
    units = pc.build_units([cue])
    record = {
        "unit": 1,
        "cues": [1],
        "speaker": None,
        "start_ms": 0,
        "end_ms": 2000,
        "window_ms": 2000,
        "engine": "piper",
        "voice": "m",
        "speed": 1.0,
        "renders": 1,
        "cached": False,
        "fit": 1.0,
        "tags": [],
        "silent": False,
        "cut_ms": 0,
        "bleed_ms": 0,
        "overlap_trim_ms": 0,
        "stitched": False,
        "clipped_pct": clipped_pct,
    }
    loaded = LoadResult(cues=[cue], fmt="srt", encoding="utf-8", path="x.srt")
    return pipeline._build_report(
        loaded,
        units,
        [record],
        AudioSegment.silent(duration=2000),
        2000,
        "x.wav",
        "wav",
        chain=[],
        cache_store=te.RenderCache("cache_unused", enabled=False),
        export_info={"ok": True},
        voices={},
        lexicon=lexicon,
        fallback_used=set(),
        overlap="mix",
        overflow="cut",
        stitch=True,
        metrics=False,
        strict=True,
        music=None,
    )


def test_report_has_complete_preservation_and_no_clipping():
    report = _basic_report()
    assert report["preservation"]["complete"] is True
    assert report["preservation"]["cues_with_audio"] == 1
    assert report["preservation"]["raw_text_cues"] == 1
    assert report["audio_validation"]["units_with_clipping"] == 0
    assert report["strict"]["passed"] is True


def test_report_flags_clipping_in_validation_and_strict_gate():
    report = _basic_report(clipped_pct=5.0)
    assert report["clipped_units"]["count"] == 1
    assert report["audio_validation"]["units_with_clipping"] == 1
    assert report["strict"]["passed"] is False
    assert any("clipped" in reason for reason in report["strict"]["reasons"])
