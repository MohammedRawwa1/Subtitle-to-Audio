"""Voice system: language detection, filtering, gender, preview and fallback protection."""

import asyncio

import pipeline
import tts_engines as te


def test_voice_language_reads_edge_piper_and_sapi_names():
    assert te.voice_language("fr-FR-DeniseNeural") == "fr"
    assert te.voice_language("ar-AE-HamdanNeural") == "ar"
    assert te.voice_language("models/ar_JO-kareem-medium.onnx") == "ar"
    assert te.voice_language("en_US-lessac-medium.onnx") == "en"
    assert te.voice_language("HKEY_LOCAL_MACHINE\\Speech\\Voices\\Tokens\\TTS_MS_EN-US_ZIRA_11.0") == "en"
    assert te.voice_language("Microsoft Hedda Desktop - German (Germany)") == "de"
    assert te.voice_language("unknown-voice") is None
    assert te.voice_language("") is None


def test_voices_for_language_only_offers_matching_language():
    for language, choices in te.EDGE_VOICE_CHOICES.items():
        for gender in ("female", "male"):
            offered = te.voices_for_language(language, gender)
            assert offered == choices[gender]
            assert all(te.voice_language(voice) == language for voice in offered)
    assert te.voices_for_language("xx") == []
    assert te.voices_for_language(None, "male") == te.AUTO_VOICES["male"]


def test_gender_is_independent_of_language():
    for language in ("en", "ar", "fr", "de", "es", "ru", "ja"):
        female = te.pick_auto_voice("", "female", language=language)
        male = te.pick_auto_voice("", "male", language=language)
        assert te.voice_language(female) == language
        assert te.voice_language(male) == language
        assert female != male


def test_explicit_language_overrides_text_detection():
    assert te.pick_auto_voice("Hello there", "male", language="fr") == te.EDGE_VOICE_CHOICES["fr"]["male"][0]


def test_is_voice_compatible_rejects_other_languages():
    assert te.is_voice_compatible("fr-FR-DeniseNeural", "fr")
    assert not te.is_voice_compatible("en-US-JennyNeural", "fr")
    assert te.is_voice_compatible("unknown-voice", "fr")
    assert te.is_voice_compatible("en-US-JennyNeural", None)


def test_edge_engine_never_falls_back_to_another_language():
    engine = te.EdgeEngine(language="fr")
    assert engine.resolve_voice(None, "male") == te.EDGE_VOICE_CHOICES["fr"]["male"][0]
    # A hint for another language is ignored, not used.
    assert te.voice_language(engine.resolve_voice("en-US-JennyNeural", "female")) == "fr"
    # A hint in the right language is kept.
    assert engine.resolve_voice("fr-FR-HenriNeural", "male") == "fr-FR-HenriNeural"


def test_edge_engine_resolves_different_languages_per_cue():
    engine = te.EdgeEngine(language=None)
    assert engine.resolve_voice_for_language("en-US-GuyNeural", "male", "en") == "en-US-GuyNeural"
    assert engine.resolve_voice_for_language("en-US-GuyNeural", "male", "ar") == te.EDGE_VOICE_CHOICES["ar"]["male"][0]


def test_mixed_srt_cues_get_language_matched_voices():
    from subtitle_io import Cue

    cues = [
        Cue(1, 0, 1000, "The story continues."),
        Cue(2, 1100, 2000, "تكملة القصة."),
    ]
    units = pipeline.build_units(cues, language_of=lambda item: pipeline._cue_language(item.text, "ar"))
    engine = te.EdgeEngine(language=None)

    chosen = [pipeline._resolve_unit_voice(engine, unit, "en-US-GuyNeural", "male", [], False, []) for unit in units]
    assert chosen == ["en-US-GuyNeural", te.EDGE_VOICE_CHOICES["ar"]["male"][0]]


def test_piper_resolve_voice_ignores_another_language_model(tmp_path):
    good = tmp_path / "fr_FR-siwis-medium.onnx"
    other = tmp_path / "en_US-lessac-medium.onnx"
    for path in (good, other):
        path.write_bytes(b"x")
    engine = te.PiperEngine(model=str(good), language="fr")
    assert engine.resolve_voice(str(good)) == str(good.resolve())
    assert engine.resolve_voice(str(other)) == str(good)


def test_find_piper_models_never_offers_another_language_as_fallback(tmp_path, monkeypatch):
    for name in ("ar_JO-kareem-medium", "en_US-lessac-medium", "fr_FR-siwis-medium"):
        (tmp_path / f"{name}.onnx").write_bytes(b"x")
    monkeypatch.setattr(te, "PIPER_DEFAULT_DIR", str(tmp_path))
    monkeypatch.setattr(te.os.path, "expanduser", lambda path: str(tmp_path / "no-home"))

    ar_models = te.find_piper_models(prefer_lang="ar")
    assert len(ar_models) == 1 and "ar_JO" in ar_models[0]

    en_models = te.find_piper_models(prefer_lang="en")
    assert len(en_models) == 1 and "en_US" in en_models[0]

    # No model for the language: nothing is offered, instead of another language.
    assert te.find_piper_models(prefer_lang="ja") == []


def test_auto_speaker_pool_uses_subtitle_language_voices():
    pool = pipeline._edge_speaker_pool("fr")
    assert pool
    assert all(te.voice_language(voice) == "fr" for voice in pool)
    assert pool[0] != pool[1]  # alternating genders give speakers distinct voices


def test_voice_preview_uses_language_voice_and_writes_sample(tmp_path):
    srt = tmp_path / "fr.srt"
    srt.write_text("1\n00:00:00,000 --> 00:00:02,000\nBonjour, je suis ici avec vous.\n", encoding="utf-8")

    calls = []

    class FakeEngine:
        name = "piper"
        label = "fake piper"
        needs_network = False
        base_speed = 1.0
        max_speed = 1.3
        language = None

        def resolve_voice(self, voice_hint=None, gender=None):
            calls.append(("resolve", voice_hint, gender))
            return voice_hint or "voice"

        async def render_async(self, text, voice, speed, out_path):
            calls.append(("render", text, voice))
            with open(out_path, "wb") as f:
                f.write(b"RIFF-preview")
            return True

    engine = FakeEngine()

    def fake_build_chain(requested="auto", **kwargs):
        engine.language = kwargs.get("language")
        return [engine]

    original = pipeline.build_chain
    pipeline.build_chain = fake_build_chain
    try:
        target = asyncio.run(
            pipeline.generate_voice_preview(
                str(srt),
                engine="piper",
                piper_model=str(tmp_path / "fr_FR-siwis-medium.onnx"),
            )
        )
    finally:
        pipeline.build_chain = original

    assert target is not None
    assert target.endswith("fr.voice-preview.wav")
    assert (tmp_path / "fr.voice-preview.wav").exists()
    _, text, _ = calls[-1]
    assert text == pipeline.VOICE_PREVIEW_TEXT["fr"]


def test_adaptive_concurrency_stays_within_one_to_four():
    gate = pipeline.AdaptiveConcurrency(minimum=1, maximum=4, start=1)
    assert gate.limit == 1
    for _ in range(10):
        gate.record_success(1.0)
    assert gate.limit == 4 and gate.peak == 4
    gate.record_failure()
    assert gate.limit == 3
    for _ in range(5):
        gate.record_failure()
    assert gate.limit == 1


def test_adaptive_concurrency_backs_off_on_slow_renders():
    gate = pipeline.AdaptiveConcurrency(minimum=1, maximum=4, start=2)
    gate.record_success(1.0)
    gate.record_success(5.0)
    gate.record_success(5.0)
    assert gate.limit == 2


def test_adaptive_concurrency_limits_active_renders():
    async def run():
        gate = pipeline.AdaptiveConcurrency(minimum=2, maximum=2, start=2)
        active = 0
        peak = 0

        async def worker():
            nonlocal active, peak
            async with gate:
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0.02)
                active -= 1

        await asyncio.gather(*(worker() for _ in range(6)))
        return peak

    assert asyncio.run(run()) == 2
