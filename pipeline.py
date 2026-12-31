"""Pipeline orchestration.

Reads subtitles, groups them into render units, renders every unit through the TTS
engine chain (concurrently, with a persistent cache), places the results on the
subtitle timeline, exports the mix and reports what happened.

Rendering is concurrent; *placement and logging are strictly sequential*, so the
output timeline and the log never depend on which render happened to finish first.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import tempfile
import time

from pydub import AudioSegment
from pydub.silence import detect_nonsilent

from audio_post import (
    ATEMPO_MAX_RATIO,
    FORMATS,
    LOUDNESS_TARGET,
    compress_to_fit,
    export_audio,
    is_silent,
    level_segment,
    stretch_audio,
    trim_trailing_silence,
)
from pipeline_core import (
    CUT_EPSILON_MS,
    apply_overlap_policy,
    build_units,
    check_cue_coverage,
    decide_overflow,
    format_timestamp,
    solve_rate,
)
from subtitle_io import apply_lexicon, load_subtitles
from tts_engines import (
    PIPER_DETERMINISTIC_NOISE_W,
    RenderCache,
    build_chain,
    describe_engines,
    detect_language,
    filter_reachable,
    find_piper_models,
    first_guess_speed,
    load_rendered,
    parse_rate_pct,
    pick_auto_voice,
    voice_language,
    voices_for_language,
)
from voice_metrics import clipped_percent

__all__ = [
    "generate_audio",
    "generate_voice_preview",
    "measure_alignment",
    "AUTO_SPEAKER_POOL",
    "POSITION_TOLERANCE_MS",
    "AdaptiveConcurrency",
]

# Voices to rotate through when speaker labels are detected and no explicit map is
# given. piper is one model per file, so its pool comes from --speaker-voices.
AUTO_SPEAKER_POOL = {
    "edge_tts": ["en-US-JennyNeural", "en-US-GuyNeural", "en-US-AriaNeural", "en-US-BrianNeural"],
    "piper": [],
    "pyttsx3": [],
}

# A short sample spoken in the subtitle language, so a voice preview is realistic.
VOICE_PREVIEW_TEXT = {
    "en": "This is a preview of the selected voice.",
    "ar": "\u0647\u0630\u0647 \u0645\u0639\u0627\u064a\u0646\u0629 \u0644\u0644\u0635\u0648\u062a \u0627\u0644\u0645\u062e\u062a\u0627\u0631.",
    "fr": "Ceci est un aper\u00e7u de la voix s\u00e9lectionn\u00e9e.",
    "de": "Dies ist eine Vorschau der ausgew\u00e4hlten Stimme.",
    "es": "Esta es una muestra de la voz seleccionada.",
    "pt": "Esta \u00e9 uma amostra da voz selecionada.",
    "it": "Questa \u00e8 un'anteprima della voce selezionata.",
    "nl": "Dit is een voorbeeld van de gekozen stem.",
    "tr": "Bu, se\u00e7ilen sesin bir \u00f6nizlemesidir.",
    "ru": "\u042d\u0442\u043e \u043e\u0431\u0440\u0430\u0437\u0435\u0446 \u0432\u044b\u0431\u0440\u0430\u043d\u043d\u043e\u0433\u043e \u0433\u043e\u043b\u043e\u0441\u0430.",
    "zh": "\u8fd9\u662f\u6240\u9009\u8bed\u97f3\u7684\u8bd5\u542c\u7247\u6bb5\u3002",
    "ja": "\u3053\u308c\u306f\u9078\u629e\u3057\u305f\u97f3\u58f0\u306e\u30d7\u30ec\u30d3\u30e5\u30fc\u3067\u3059\u3002",
    "ko": "\uc120\ud0dd\ud55c \uc74c\uc131\uc758 \ubbf8\ub9ac \ub4e3\uae30\uc785\ub2c8\ub2e4.",
    "he": "\u05d6\u05d4\u05d5 \u05e7\u05d8\u05e2 \u05d4\u05d0\u05d6\u05e0\u05d4 \u05dc\u05e7\u05d5\u05dc \u05d4\u05e0\u05d1\u05d7\u05e8.",
    "el": "\u0391\u03c5\u03c4\u03cc \u03b5\u03af\u03bd\u03b1\u03b9 \u03ad\u03bd\u03b1 \u03b4\u03b5\u03af\u03b3\u03bc\u03b1 \u03c4\u03b7\u03c2 \u03b5\u03c0\u03b9\u03bb\u03b5\u03b3\u03bc\u03ad\u03bd\u03b7\u03c2 \u03c6\u03c9\u03bd\u03ae\u03c2.",
    "hi": "\u092f\u0939 \u091a\u0941\u0928\u0940 \u0917\u0908 \u0906\u0935\u093e\u091c\u093c \u0915\u093e \u090f\u0915 \u0928\u092e\u0942\u0928\u093e \u0939\u0948\u0964",
    "th": "\u0e19\u0e35\u0e48\u0e04\u0e37\u0e2d\u0e15\u0e31\u0e27\u0e2d\u0e22\u0e48\u0e32\u0e07\u0e40\u0e2a\u0e35\u0e22\u0e07\u0e17\u0e35\u0e48\u0e40\u0e25\u0e37\u0e2d\u0e01",
}

POSITION_TOLERANCE_MS = 150
CLIPPING_WARN_PCT = 0.05  # percent of samples in full-scale runs that signals distortion


class AdaptiveConcurrency:
    """Keep parallel renders between 1 and 4, based on what the engine does.

    Starts low. After a short run of healthy renders the limit goes up by one,
    up to 4. A failed render, or a render much slower than usual (contention),
    brings the limit back down. An explicit --concurrency fixes it instead.
    """

    def __init__(
        self, minimum: int = 1, maximum: int = 4, start: int = None, ramp_after: int = 2, slow_factor: float = 1.6
    ):
        self.minimum = max(1, int(minimum))
        self.maximum = max(self.minimum, int(maximum))
        initial = self.minimum if start is None else int(start)
        self.limit = max(self.minimum, min(self.maximum, initial))
        self.ramp_after = max(1, int(ramp_after))
        self.slow_factor = float(slow_factor)
        self.active = 0
        self.peak = self.limit
        self._streak = 0
        self._ewma = None
        self._condition = asyncio.Condition()

    async def __aenter__(self):
        async with self._condition:
            await self._condition.wait_for(lambda: self.active < self.limit)
            self.active += 1
        return self

    async def __aexit__(self, *exc_info):
        async with self._condition:
            self.active -= 1
            self._condition.notify_all()

    def record_success(self, elapsed: float) -> None:
        elapsed = max(0.0, float(elapsed))
        slow = self._ewma is not None and elapsed > self._ewma * self.slow_factor
        self._ewma = elapsed if self._ewma is None else 0.7 * self._ewma + 0.3 * elapsed
        if slow:
            self._streak = 0
            return
        self._streak += 1
        if self._streak >= self.ramp_after and self.limit < self.maximum:
            self.limit += 1
            self.peak = max(self.peak, self.limit)
            self._streak = 0

    def record_failure(self) -> None:
        self._streak = 0
        if self.limit > self.minimum:
            self.limit -= 1

    @property
    def stats(self) -> dict:
        return {
            "mode": "fixed" if self.minimum == self.maximum else "smart",
            "minimum": self.minimum,
            "maximum": self.maximum,
            "limit": self.limit,
            "peak": self.peak,
        }


def measure_alignment(
    output: AudioSegment, records, search_ms: int = 250, tolerance_ms: int = POSITION_TOLERANCE_MS
) -> dict:
    """Measure how well speech lands on the cue starts, honestly.

    Each unit looks for a speech onset within +/- `search_ms` of its start. Units
    with no onset nearby are counted as *missing* and excluded from the offset
    statistics rather than being matched to a distant neighbour, which is what made
    the old number flattering and useless.
    """
    onsets = [region[0] for region in detect_nonsilent(output, min_silence_len=200, silence_thresh=-45)]
    offsets, missing = [], 0
    for record in records:
        start = record["start_ms"]
        near = [onset for onset in onsets if abs(onset - start) <= search_ms]
        if near:
            offsets.append(min(near, key=lambda onset: abs(onset - start)) - start)
        else:
            missing += 1

    result = {
        "units_checked": len(records),
        "onsets_matched": len(offsets),
        "onsets_missing": missing,
        "search_window_ms": search_ms,
        "tolerance_ms": tolerance_ms,
        "within_150ms_pct": None,
        "median_abs_offset_ms": None,
        "mean_abs_offset_ms": None,
        "max_abs_offset_ms": None,
    }
    if offsets:
        abs_offsets = sorted(abs(o) for o in offsets)
        result.update(
            {
                "within_150ms_pct": round(
                    100.0 * sum(1 for o in abs_offsets if o <= tolerance_ms) / len(abs_offsets), 1
                ),
                "median_abs_offset_ms": abs_offsets[len(abs_offsets) // 2],
                "mean_abs_offset_ms": round(sum(abs_offsets) / len(abs_offsets), 1),
                "max_abs_offset_ms": max(abs_offsets),
            }
        )
    return result


def _edge_speaker_pool(language: str | None = None) -> list[str]:
    """Rotating voices for speakers: same language, alternating genders."""
    females = voices_for_language(language, "female")
    males = voices_for_language(language, "male")
    if not females and not males:
        return list(AUTO_SPEAKER_POOL.get("edge_tts") or [])
    pool = []
    for index in range(max(len(females), len(males))):
        if index < len(females):
            pool.append(females[index])
        if index < len(males):
            pool.append(males[index])
    return pool


_NON_LATIN_LANGUAGES = {"ar", "he", "ru", "el", "zh", "ja", "ko", "th", "hi"}


def _cue_language(text: str, file_language: str) -> str:
    """Choose a cue language, treating Latin text in a non-Latin file as English."""
    detected = detect_language(text)
    if detected:
        return detected.lower()
    if file_language in _NON_LATIN_LANGUAGES and any(char.isascii() and char.isalpha() for char in text):
        return "en"
    return file_language


def _resolve_unit_voice(engine, unit, hint, gender, piper_models, auto_speakers, speaker_order):
    """Resolve a voice for this utterance without crossing its detected language."""
    language = unit.language
    if engine.name == "edge_tts":
        hint_language = voice_language(hint) if hint else None
        if not hint or (hint_language and hint_language != language):
            if auto_speakers and unit.speaker and language:
                pool = _edge_speaker_pool(language)
                speaker_index = speaker_order.index(unit.speaker) if unit.speaker in speaker_order else 0
                hint = pool[speaker_index % len(pool)] if pool else None
            else:
                hint = pick_auto_voice(unit.speak or unit.text, gender, language=language)
        resolve = getattr(engine, "resolve_voice_for_language", None)
        return resolve(hint, gender, language) if resolve else engine.resolve_voice(hint, gender)

    if engine.name == "piper" and language and piper_models:
        matching_models = [model for model in piper_models if voice_language(model) == language]
        if not matching_models:
            return None
        if not hint or voice_language(hint) != language or not os.path.exists(hint):
            speaker_index = speaker_order.index(unit.speaker) if unit.speaker in speaker_order else 0
            hint = matching_models[speaker_index % len(matching_models)] if auto_speakers else matching_models[0]
        resolve = getattr(engine, "resolve_voice_for_language", None)
        return resolve(hint, gender, language) if resolve else engine.resolve_voice(hint, gender)

    if engine.name == "pyttsx3":
        resolve = getattr(engine, "resolve_voice_for_language", None)
        return resolve(hint, gender, language) if resolve else engine.resolve_voice(hint, gender)
    return engine.resolve_voice(hint, gender)


def _speaker_voice_map(
    units,
    engine_name: str,
    default_voice: str,
    speaker_voices: dict,
    auto_speakers: bool,
    piper_models=(),
    language: str = None,
) -> dict:
    """Assign a voice to every speaker label, in order of first appearance."""
    order = []
    for unit in units:
        if unit.speaker and unit.speaker not in order:
            order.append(unit.speaker)
    if not order:
        return {}

    if engine_name == "edge_tts":
        # Only voices of the subtitle language are offered to speakers.
        pool = _edge_speaker_pool(language)
    else:
        pool = list(AUTO_SPEAKER_POOL.get(engine_name) or [])
    if engine_name == "piper":
        # Every installed voice model is a distinct offline voice.
        pool = list(piper_models)
    elif engine_name == "pyttsx3":
        pool = ["__gender__"]  # pyttsx3 picks its voice from the gender hint
    pool = pool or [default_voice or None]

    mapping = {}
    for index, name in enumerate(order):
        if speaker_voices and name in speaker_voices:
            mapping[name] = speaker_voices[name]
        elif auto_speakers:
            mapping[name] = pool[index % len(pool)]
        else:
            mapping[name] = default_voice or None
    if auto_speakers and engine_name == "piper" and len(piper_models) < 2 and not speaker_voices:
        print(
            "  note: only one piper voice model is installed, so every speaker shares it; "
            "add more models (scripts/download_voice.py en_US-ryan-medium) or pass "
            "--speaker-voices NAME=model.onnx"
        )
    return mapping


async def _fit_with_engine(
    engine, unit, voice: str, *, tolerance: float, fit_attempts: int, cache: RenderCache, tmpdir: str, index: int
):
    """Render one unit with one engine, fitting the speaking rate to its window.

    Returns a dict with the chosen audio, or None if every attempt failed. Cache
    hits still measure the real audio, so a cached run is identical to a fresh one.
    """
    text = unit.speak or unit.text
    window_ms = unit.window_ms
    if not text or window_ms <= 0:
        return None

    speed = first_guess_speed(engine, text, window_ms)
    records = []
    cached_hit = False

    variant = engine.cache_variant()
    for attempt in range(max(1, int(fit_attempts))):
        key = cache.key(engine.name, voice, speed, text, variant)
        suffix = ".mp3" if engine.name == "edge_tts" else ".wav"
        path = cache.get(key)
        if path is not None:
            cached_hit = True
        else:
            cache.record_miss()
            out_path = os.path.join(tmpdir, f"u{index:05d}_a{attempt}{suffix}")
            if not await engine.render_async(text, voice, speed, out_path):
                return None
            path = cache.put(key, out_path)

        try:
            audio = trim_trailing_silence(load_rendered(path))
        except Exception as e:
            if not cached_hit:
                print(f"  failed to read rendered audio: {e}")
                return None
            # A corrupt cache entry must never fail a line: drop it and render for real.
            print(f"  cached render unreadable ({e}); rendering it again")
            cache.invalidate(key)
            cache.record_miss()
            out_path = os.path.join(tmpdir, f"u{index:05d}_a{attempt}_refetch{suffix}")
            if not await engine.render_async(text, voice, speed, out_path):
                return None
            path = cache.put(key, out_path)
            cached_hit = False
            try:
                audio = trim_trailing_silence(load_rendered(path))
            except Exception as e2:
                print(f"  failed to read rendered audio: {e2}")
                return None

        records.append((speed, len(audio), audio))
        nxt = solve_rate([(r[0], r[1]) for r in records], window_ms, tolerance, engine.max_speed)
        if nxt is None:
            break
        speed = nxt

    fit_threshold = window_ms * (1.0 + max(0.0, tolerance))
    fitting = [r for r in records if r[1] <= fit_threshold]
    chosen = min(fitting, key=lambda r: r[0]) if fitting else max(records, key=lambda r: r[0])
    return {
        "audio": chosen[2],
        "speed": chosen[0],
        "renders": len(records),
        "engine": engine.name,
        "voice": voice,
        "cached": cached_hit,
    }


async def generate_audio(
    path: str,
    *,
    output_dir: str | None = None,
    preview: int = None,
    voice: str | None = None,
    gender: str = "female",
    output_format: str = "m4a",
    base_rate_percent: str = "+0%",
    max_rate_percent: int = 30,
    pyttsx3_rate_wpm: int = 165,
    max_pyttsx3_wpm: int = 280,
    max_speed: float = 1.25,
    allow_stretch: bool = True,
    tolerance: float = 0.05,
    fit_attempts: int = 3,
    engine: str = "auto",
    engine_retries: int = 2,
    piper_model: str = None,
    edge_proxy: str = None,
    pitch: str = "+0Hz",
    volume: str = "+0%",
    piper_noise: float = None,
    piper_noise_w: float = None,
    deterministic: bool = False,
    cache: bool = True,
    cache_dir: str = None,
    concurrency: int = None,
    fallback_after: int = 1,
    overflow: str = "cut",
    max_compress: float = ATEMPO_MAX_RATIO,
    stitch: bool = True,
    overlap: str = "mix",
    normalize: bool = True,
    level: bool = True,
    loudnorm: bool = True,
    music: str = None,
    music_volume: float = 0.25,
    metrics: bool = False,
    report_path: str = None,
    lexicon: dict | None = None,
    speaker_voices: dict | None = None,
    auto_speakers: bool = False,
    strict: bool = False,
) -> dict | None:
    """Render `path` to audio in `output_format`; returns the quality report."""
    base_rate_pct = parse_rate_pct(base_rate_percent)
    base_speed = max(0.1, 1.0 + base_rate_pct / 100.0)
    speed_ceiling = max(base_speed, 1.0 + max(max_rate_percent, base_rate_pct) / 100.0)

    print(f"Generating audio for {path}")
    print(
        f"Rate fitting: base {base_rate_percent}  |  "
        f"safety atempo: {'off' if not allow_stretch else f'max {max_speed:.2f}x'}"
    )
    print(
        f"Overflow: {overflow}  |  overlap: {overlap}  |  "
        f"stitching: {'on' if stitch else 'off'}  |  "
        f"text normalization: {'on' if normalize else 'off'}  |  "
        f"leveling: {'on' if level else 'off'}"
    )
    print(
        f"Loudness: {'EBU R128 two-pass' if loudnorm else 'off'}"
        + (f"  |  music bed: {music} @ {music_volume:.2f}" if music else "")
    )
    # --deterministic turns piper's duration noise off, which is the only thing that
    # makes a re-run of a stochastic engine come out the same. It costs the rhythm
    # variation that noise provides, so it is a choice, not a default.
    if deterministic and piper_noise_w is None:
        piper_noise_w = PIPER_DETERMINISTIC_NOISE_W
    byte_identical = piper_noise_w == PIPER_DETERMINISTIC_NOISE_W and piper_noise == 0.0
    print(
        "Reproducibility: "
        + (
            "byte-identical (piper noise_w 0, noise 0)"
            if byte_identical
            else "repeatable timing (piper noise_w 0)"
            if piper_noise_w == PIPER_DETERMINISTIC_NOISE_W
            else "off (piper's rhythm noise is on, so line lengths vary by a few percent)"
        )
    )

    try:
        loaded = load_subtitles(path, normalize=normalize)
    except FileNotFoundError:
        print(f"No such subtitle file: {path}")
        return None
    except ValueError as e:
        print(f"Cannot read subtitles: {e}")
        return None
    except OSError as e:
        # Permission denied, a directory, a share that went away: still a clean exit.
        print(f"Cannot read {path}: {e}")
        return None

    if output_dir is not None:
        try:
            os.makedirs(output_dir, exist_ok=True)
        except OSError as e:
            print(f"Cannot create output directory {output_dir}: {e}")
            return None

    preview_cues = None
    if preview:
        preview_cues = max(1, int(preview))
        loaded.cues = loaded.cues[:preview_cues]
        print(f"Preview: speaking the first {len(loaded.cues)} cue(s) so this can be checked in seconds")

    if lexicon:
        # Apply pronunciation overrides to the speech form only. The original
        # subtitle text (Cue.raw_text) and normalized display text (Cue.text)
        # stay untouched.
        for cue in loaded.cues:
            cue.speech = apply_lexicon(cue.speech or cue.text, lexicon)
        print(f"Pronunciation overrides applied: {len(lexicon)} entries")

    total_duration_ms = loaded.total_duration_ms
    print(f"Found {len(loaded.cues)} subtitle cues read as .{loaded.fmt} ({loaded.encoding})")
    for note in loaded.repairs:
        print(f"  repaired: {note}")
    if loaded.overlaps:
        print(f"  timeline: {len(loaded.overlaps)} overlapping cue pair(s)")
    if loaded.gaps:
        longest = max(gap[2] for gap in loaded.gaps)
        print(f"  timeline: {len(loaded.gaps)} gap(s), longest {longest} ms")
    if loaded.out_of_order:
        print(f"  timeline: {loaded.out_of_order} out-of-order cue boundary(ies) reordered")

    # Detect a file-level default for ambiguous Latin text, then use cue-level
    # detection for mixed-language subtitles.
    joined_text = " ".join(cue.text for cue in loaded.cues)
    lang_hint = detect_language(joined_text)
    language = (lang_hint or "en").lower()
    print(f"Subtitle language: {language} ({'detected from the text' if lang_hint else 'default English'})")
    cue_languages = {_cue_language(cue.text, language) for cue in loaded.cues}
    mixed_languages = len(cue_languages) > 1
    if mixed_languages:
        print(f"Multiple subtitle languages: {', '.join(sorted(cue_languages))}; selecting voices per cue")
    chain_language = None if mixed_languages else language
    piper_models = find_piper_models(piper_model, prefer_lang=chain_language)
    default_piper = piper_models[0] if piper_models else piper_model
    if default_piper and len(piper_models) > 1:
        if mixed_languages:
            print(f"Piper voices: {len(piper_models)} installed; matching models will be selected per cue")
        else:
            print(
                f"Piper voice: {os.path.basename(default_piper)} "
                f"(matches the {language} text; {len(piper_models)} installed)"
            )
    try:
        chain = build_chain(
            engine,
            base_speed=base_speed,
            max_speed=speed_ceiling,
            edge_retries=engine_retries,
            piper_model=default_piper,
            base_wpm=pyttsx3_rate_wpm,
            max_wpm=max_pyttsx3_wpm,
            edge_proxy=edge_proxy,
            edge_pitch=pitch,
            edge_volume=volume,
            piper_noise=piper_noise,
            piper_noise_w=piper_noise_w,
            language=chain_language,
        )
    except (RuntimeError, ValueError) as e:
        print(f"Cannot start a TTS engine: {e}")
        return None
    print(f"Engines, best first: {describe_engines(chain)}")

    # An imported online engine is not necessarily a reachable one: prove it once
    # before the run, so a blocked endpoint costs nothing and is not mistaken for
    # a quality regression later.
    probe_dir = tempfile.mkdtemp(prefix="subtitle_tts_probe_")
    try:
        chain = await filter_reachable(chain, probe_dir)
    finally:
        shutil.rmtree(probe_dir, ignore_errors=True)
    print(f"Engines in use: {describe_engines(chain)}")
    print(
        "Rate ceilings: "
        + ", ".join(f"{engine.name} {engine.max_speed:.2f}x" for engine in chain)
        + f"  (--max-rate {max_rate_percent:+d}% applies to edge_tts)"
    )

    # Parallelism only pays off for engines that wait on the network. piper is CPU
    # bound and onnxruntime already uses every core (measured: 4 and 8 concurrent
    # renders are no faster, and 8 is slower). Without --concurrency the gate is
    # smart: it moves between 1 and 4 based on how renders behave.
    if concurrency:
        limit = max(1, int(concurrency))
        concurrency_gate = AdaptiveConcurrency(minimum=limit, maximum=limit, start=limit)
        print(f"Rendering: {limit} line(s) in parallel (fixed)")
    else:
        start = 2 if chain[0].needs_network else 1
        concurrency_gate = AdaptiveConcurrency(minimum=1, maximum=4, start=start)
        print(
            f"Rendering: smart concurrency {concurrency_gate.minimum}-{concurrency_gate.maximum}, "
            f"starting at {concurrency_gate.limit} line(s) in parallel"
        )

    if voice:
        voice_lang = voice_language(voice)
        if voice_lang and voice_lang not in cue_languages:
            print(
                f"  warning: voice {voice} speaks '{voice_lang}', which is not present in the subtitles; "
                "choosing voices automatically"
            )
            voice = None
    if voice is None and not mixed_languages:
        if chain and chain[0].name == "edge_tts":
            voice = pick_auto_voice(joined_text, gender, language=language)
            print(f"Auto-picked edge_tts voice: {voice} ({language}, {gender})")
    elif voice is None and chain and chain[0].name == "edge_tts":
        print(f"Auto-selecting edge_tts voices per cue ({gender})")

    if speaker_voices:
        compatible = {}
        for speaker, hint in speaker_voices.items():
            hint_lang = voice_language(hint)
            if hint_lang and hint_lang not in cue_languages:
                print(
                    f"  note: --speaker-voices {speaker}={hint} is for '{hint_lang}', which is not present "
                    "in the subtitles; using a matching voice instead"
                )
                continue
            compatible[speaker] = hint
        speaker_voices = compatible

    known_speakers = {name.upper() for name in speaker_voices} if speaker_voices else None
    units = build_units(
        loaded.cues,
        stitch=stitch,
        known_speakers=known_speakers,
        auto_speakers=auto_speakers,
        language_of=lambda cue: _cue_language(cue.text, language),
    )
    units, overlap_tags = apply_overlap_policy(units, overlap, total_duration_ms)
    if not units:
        print("Nothing to speak: these subtitles produced no render units")
        return None
    coverage = check_cue_coverage(loaded.cues, units)
    if not coverage["complete"]:
        print(
            "  warning: cue coverage is incomplete: "
            f"missing={coverage['missing']} duplicates={coverage['duplicates']} extra={coverage['extra']}"
        )
    stitched_groups = sum(1 for u in units if u.stitched)
    if stitched_groups:
        print(f"Stitched {stitched_groups} multi-cue sentence(s) into a single phrase")
    print(f"Render units: {len(units)}")

    # One stable speaker -> voice map per engine, so a mid-run fallback keeps
    # every speaker's voice consistent instead of reusing another engine's hint.
    speaker_maps = {
        engine_obj.name: _speaker_voice_map(
            units,
            engine_obj.name,
            voice,
            speaker_voices or {},
            auto_speakers,
            piper_models=piper_models or (),
            language=chain_language,
        )
        for engine_obj in chain
    }
    voices = speaker_maps[chain[0].name]
    speaker_order = list(voices)
    piper_model = default_piper or piper_model
    for name, hint in voices.items():
        print(f"  speaker {name} -> {hint or chain[0].name + ' default'}")
    if speaker_voices:
        unknown = sorted(set(speaker_voices) - set(voices))
        if unknown:
            print(f"  note: --speaker-voices names never seen in the subtitles: {', '.join(unknown)}")

    print(
        f"Target total duration: {total_duration_ms / 1000:.1f}s "
        f"({total_duration_ms // 60000}m {(total_duration_ms % 60000) // 1000}s)"
    )

    cache_store = RenderCache(cache_dir, enabled=cache)
    if cache_store.enabled:
        print(f"Render cache: {cache_store.directory}")
    disabled: set[str] = set()
    failures: dict[str, int] = {e.name: 0 for e in chain}
    fallback_used: set[str] = set()
    engine_condition = asyncio.Condition()
    active_renders = {e.name: 0 for e in chain}

    async def render_unit(index: int, unit):
        async with concurrency_gate:
            try:
                for engine_obj in chain:
                    engine_name = engine_obj.name
                    mapping = speaker_maps.get(engine_name, voices)
                    hint = mapping.get(unit.speaker) if unit.speaker else voice
                    if hint == "__gender__":
                        hint = None  # pyttsx3 picks its voice from the gender hint alone
                    async with engine_condition:
                        if engine_name in disabled:
                            if engine_obj.needs_network:
                                await engine_condition.wait_for(lambda name=engine_name: active_renders[name] == 0)
                            continue
                        active_renders[engine_name] += 1

                    voice_id = _resolve_unit_voice(
                        engine_obj,
                        unit,
                        hint,
                        gender,
                        piper_models or (),
                        auto_speakers,
                        speaker_order,
                    )
                    if voice_id is None:
                        async with engine_condition:
                            active_renders[engine_name] -= 1
                            engine_condition.notify_all()
                        print(f"  skipping {engine_name}: no {unit.language} Piper model is installed")
                        continue
                    result = None
                    completed = False
                    tripped = False
                    started = time.monotonic()
                    try:
                        result = await _fit_with_engine(
                            engine_obj,
                            unit,
                            voice_id,
                            tolerance=tolerance,
                            fit_attempts=fit_attempts,
                            cache=cache_store,
                            tmpdir=tmpdir,
                            index=index,
                        )
                        completed = True
                        if result is not None:
                            concurrency_gate.record_success(time.monotonic() - started)
                        else:
                            concurrency_gate.record_failure()
                    finally:
                        async with engine_condition:
                            active_renders[engine_name] -= 1
                            if completed:
                                if result is not None:
                                    failures[engine_name] = 0
                                else:
                                    failures[engine_name] += 1
                                    if (
                                        failures[engine_name] >= max(1, fallback_after)
                                        and len(chain) > 1
                                        and engine_name not in disabled
                                    ):
                                        disabled.add(engine_name)
                                        tripped = True
                            engine_condition.notify_all()

                    if result is not None:
                        if engine_obj is not chain[0]:
                            fallback_used.add(engine_obj.name)
                        result["unit"] = index
                        return result
                    if tripped:
                        remaining = [e.name for e in chain if e.name not in disabled]
                        print(
                            f"  {engine_name} failed {failures[engine_name]}x; "
                            f"falling back to {remaining[0] if remaining else 'nothing'}"
                        )
                    if engine_name in disabled and engine_obj.needs_network:
                        async with engine_condition:
                            await engine_condition.wait_for(lambda name=engine_name: active_renders[name] == 0)
                return None
            except Exception as e:
                # One bad line must never take the run down with it.
                concurrency_gate.record_failure()
                print(f"  unit {index + 1} failed unexpectedly: {type(e).__name__}: {str(e)[:160]}")
                return None

    with tempfile.TemporaryDirectory() as tmpdir:
        gathered = await asyncio.gather(*(render_unit(i, u) for i, u in enumerate(units)), return_exceptions=True)
        results = []
        for index, outcome in enumerate(gathered):
            if isinstance(outcome, BaseException):
                print(f"  unit {index + 1} failed unexpectedly: {type(outcome).__name__}: {str(outcome)[:160]}")
                results.append(None)
            else:
                results.append(outcome)

        # ---- placement: strictly sequential, in subtitle order ----
        output = AudioSegment.silent(duration=max(1, total_duration_ms))
        records = []
        for i, unit in enumerate(units):
            result = results[i]
            if result is None:
                print(f"  [{i + 1}/{len(units)}] TTS failed on every engine, skipping unit")
                continue

            start_ms = unit.start_ms
            window_ms = unit.window_ms
            audio = result["audio"]
            engine_name = result["engine"]
            voice_id = result["voice"]
            if level:
                audio = level_segment(audio)

            # An engine that cannot speak the text (wrong-language voice, or SAPI with
            # that language absent) returns a valid but silent file. Say so instead of
            # silently placing nothing on the timeline.
            silent = is_silent(audio)
            if silent:
                print(
                    f"  [{i + 1}/{len(units)}] the engine returned silence for this line "
                    f"(voice cannot speak this text?)"
                )

            speech_ms = len(audio)
            safety_applied = False
            if speech_ms > window_ms and allow_stretch and max_speed is not None:
                stretched = stretch_audio(audio, window_ms, max_speed=max_speed)
                safety_applied = len(stretched) < speech_ms
                audio = stretched
                speech_ms = len(audio)

            clipped = bled = overlap_trimmed = 0
            compress_ratio = None
            action = decide_overflow(speech_ms - window_ms, overflow)
            if action == "compress":
                compressed = compress_to_fit(audio, window_ms, max_ratio=max_compress)
                if 0 < len(compressed) < speech_ms:
                    compress_ratio = speech_ms / len(compressed)
                audio = compressed
                speech_ms = len(audio)
                if speech_ms - window_ms > CUT_EPSILON_MS:
                    clipped = int(round(speech_ms - window_ms))
                    audio, speech_ms = audio[:window_ms], window_ms
            elif action == "cut":
                clipped = int(round(speech_ms - window_ms))
                audio, speech_ms = audio[:window_ms], window_ms
            elif action == "bleed":
                bled = int(round(speech_ms - window_ms))
            elif speech_ms < window_ms:
                audio = audio + AudioSegment.silent(duration=int(window_ms - speech_ms))
                speech_ms = len(audio)

            if unit.limit_ms is not None and speech_ms > unit.limit_ms + CUT_EPSILON_MS:
                overlap_trimmed = int(round(speech_ms - unit.limit_ms))
                audio, speech_ms = audio[: unit.limit_ms], unit.limit_ms

            clipped_pct = clipped_percent(audio)
            output = output.overlay(audio, position=int(start_ms))

            fit_ratio = (speech_ms / window_ms) if window_ms else 0.0
            tags = []
            if silent:
                tags.append("SILENT")
            if unit.stitched:
                tags.append(f"STITCH({len(unit.cues)})")
            if unit.speaker:
                tags.append(f"SPEAKER({unit.speaker})")
            if result["renders"] > 1:
                tags.append("rate-fit")
            if safety_applied:
                tags.append("safety-atempo")
            if compress_ratio:
                tags.append(f"COMPRESS(x{compress_ratio:.2f})")
            if bled:
                tags.append(f"BLEED(+{bled}ms)")
            if clipped:
                tags.append(f"TRUNCATED(-{clipped}ms)")
            if overlap_trimmed:
                tags.append(f"OVERLAP-TRIM(-{overlap_trimmed}ms)")
            if i in overlap_tags and not (overlap_trimmed or bled or clipped):
                tags.append(overlap_tags[i])
            if result["cached"]:
                tags.append("cached")
            if clipped_pct >= CLIPPING_WARN_PCT:
                tags.append("CLIPPING")
            tag = (" " + " ".join(tags)) if tags else ""

            rate_label = f"{result['speed']:.2f}x"
            print(
                f"  [{i + 1}/{len(units)}] {format_timestamp(start_ms)} -> "
                f"{format_timestamp(unit.end_ms)} | {engine_name:9s} {rate_label:>7s} | "
                f'fit {fit_ratio:.2f}x{tag:18s} | "{(unit.speak or unit.text)[:55]}"'
            )

            records.append(
                {
                    "unit": i + 1,
                    "cues": [c.index for c in unit.cues],
                    "speaker": unit.speaker,
                    "start_ms": int(start_ms),
                    "end_ms": int(unit.end_ms),
                    "window_ms": int(window_ms),
                    "engine": engine_name,
                    "language": unit.language,
                    "voice": voice_id,
                    "speed": round(result["speed"], 4),
                    "renders": result["renders"],
                    "cached": result["cached"],
                    "fit": round(fit_ratio, 4),
                    "tags": tags,
                    "silent": silent,
                    "cut_ms": clipped,
                    "bleed_ms": bled,
                    "overlap_trim_ms": overlap_trimmed,
                    "stitched": unit.stitched,
                    "clipped_pct": clipped_pct,
                    "raw_texts": [getattr(c, "raw_text", "") or c.text for c in unit.cues],
                    "spoken_text": unit.speak,
                }
            )
    if len(output) < total_duration_ms:
        output = output + AudioSegment.silent(duration=total_duration_ms - len(output))

    stem = os.path.splitext(path)[0]
    output_stem = os.path.splitext(os.path.basename(path))[0] if output_dir is not None else stem
    output_name = (
        f"{output_stem}.preview{FORMATS[output_format]['ext']}"
        if preview_cues
        else f"{output_stem}{FORMATS[output_format]['ext']}"
    )
    output_path = os.path.join(output_dir, output_name) if output_dir is not None else output_name
    export_info = export_audio(
        output,
        output_path,
        output_format,
        loudnorm=loudnorm,
        music=music,
        music_volume=music_volume,
    )

    if export_info.get("ok") and os.path.exists(output_path):
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"\nAudio exported to: {output_path}")
        print(f"Format: {FORMATS[output_format]['description']}  |  File size: {size_mb:.1f} MB")
    else:
        # The report still matters here: it says what the run produced and why the
        # file is missing, instead of dying on a stat() of a file that is not there.
        print(f"\nError: the mix could not be written to {output_path}")
    print(f"Final duration: {len(output) / 1000:.1f}s ({len(output) // 60000}m {(len(output) % 60000) // 1000}s)")
    print(
        f"Target duration: {total_duration_ms / 1000:.1f}s "
        f"({total_duration_ms // 60000}m {(total_duration_ms % 60000) // 1000}s)"
    )
    if export_info.get("loudnorm"):
        measured = export_info.get("measured") or {}
        detail = (
            f"measured {measured['input_i']:.1f} LUFS -> target {LOUDNESS_TARGET['I']:.0f} LUFS"
            if measured
            else "single pass"
        )
        print(f"Loudness: EBU R128 {'two-pass' if export_info.get('two_pass') else 'one-pass'} ({detail})")

    report = _build_report(
        loaded,
        units,
        records,
        output,
        total_duration_ms,
        output_path,
        output_format,
        chain=chain,
        cache_store=cache_store,
        export_info=export_info,
        voices=voices,
        lexicon=lexicon,
        fallback_used=fallback_used,
        overlap=overlap,
        overflow=overflow,
        stitch=stitch,
        metrics=metrics,
        strict=strict,
        music=music,
        preview_cues=preview_cues,
        piper_noise=piper_noise,
        piper_noise_w=piper_noise_w,
        byte_identical=byte_identical,
        pitch=pitch,
        volume=volume,
        language=language,
        concurrency=concurrency_gate.stats,
    )
    _print_report(report)
    print(
        f"Concurrency: {concurrency_gate.stats['mode']} {concurrency_gate.limit} in parallel "
        f"(peak {concurrency_gate.peak}, range {concurrency_gate.minimum}-{concurrency_gate.maximum})"
    )
    if report_path:
        try:
            _write_report(report_path, report)
            print(f"  report              : {report_path}")
        except OSError as e:
            print(f"  (could not write report: {e})")
    if cache_store.enabled:
        print(f"Render cache kept: {cache_store.directory}")
    print("=" * 64)
    return report


async def generate_voice_preview(
    path: str = None,
    *,
    engine: str = "auto",
    voice: str = None,
    gender: str = "female",
    piper_model: str = None,
    sample_text: str = None,
    output_dir: str = None,
    edge_proxy: str = None,
    pitch: str = "+0Hz",
    volume: str = "+0%",
    piper_noise: float = None,
    piper_noise_w: float = None,
) -> str | None:
    """Speak one short sample with the voice a full run would use, then stop.

    The language comes from the subtitle text when a file is given. The voice,
    engine and fallback chain are resolved the same way as in a real run, so what
    you hear is what the long job will use.
    """
    subtitle_text = ""
    if path:
        try:
            loaded = load_subtitles(path, normalize=True)
        except (FileNotFoundError, ValueError, OSError) as e:
            print(f"Cannot read subtitles: {e}")
            return None
        subtitle_text = " ".join(cue.text for cue in loaded.cues)

    language = (detect_language(subtitle_text) or "en").lower()
    print(f"Voice preview: language {language}")

    if voice:
        voice_lang = voice_language(voice)
        if voice_lang and voice_lang != language:
            print(
                f"  warning: voice {voice} speaks '{voice_lang}', the subtitles are '{language}'; "
                f"choosing a {language} voice instead"
            )
            voice = None
    if voice is None:
        voice = pick_auto_voice(subtitle_text, gender, language=language)

    piper_models = find_piper_models(piper_model, prefer_lang=language)
    default_piper = piper_models[0] if piper_models else piper_model
    try:
        chain = build_chain(
            engine,
            piper_model=default_piper,
            edge_proxy=edge_proxy,
            edge_pitch=pitch,
            edge_volume=volume,
            piper_noise=piper_noise,
            piper_noise_w=piper_noise_w,
            language=language,
            verbose=False,
        )
    except (RuntimeError, ValueError) as e:
        print(f"Cannot start a TTS engine: {e}")
        return None

    text = sample_text or VOICE_PREVIEW_TEXT.get(language) or VOICE_PREVIEW_TEXT["en"]
    stem = os.path.splitext(os.path.basename(path))[0] if path else "voice"
    directory = output_dir or (os.path.dirname(os.path.abspath(path)) if path else os.getcwd())
    failed = []
    with tempfile.TemporaryDirectory() as tmpdir:
        for engine_obj in chain:
            if engine_obj.name == "edge_tts":
                chosen = engine_obj.resolve_voice(voice, gender)
            elif engine_obj.name == "piper":
                chosen = engine_obj.resolve_voice(default_piper, gender)
            else:
                chosen = engine_obj.resolve_voice(None, gender)
            ext = ".mp3" if engine_obj.name == "edge_tts" else ".wav"
            tmp_path = os.path.join(tmpdir, f"preview_{engine_obj.name}{ext}")
            if not await engine_obj.render_async(text, chosen, engine_obj.base_speed, tmp_path):
                failed.append(engine_obj.name)
                continue
            target = os.path.join(directory, f"{stem}.voice-preview{ext}")
            try:
                os.makedirs(directory, exist_ok=True)
                shutil.copyfile(tmp_path, target)
            except OSError as e:
                print(f"Cannot write voice preview: {e}")
                return None
            print(f"Voice preview ({engine_obj.name}, voice: {chosen or 'default'}): {target}")
            print(f'  sample: "{text}"')
            return target
    print(f"Voice preview failed on: {', '.join(failed) or 'no usable engine'}")
    return None


def _write_report(path: str, report: dict) -> None:
    """Write the JSON report through a staging file + rename.

    A report is a result someone may diff or gate on, so a crash mid-write must not
    leave a truncated JSON file that looks like a real one.
    """
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    staging = f"{path}.{os.getpid()}.part"
    try:
        with open(staging, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        os.replace(staging, path)
    finally:
        if os.path.exists(staging):
            with contextlib.suppress(OSError):
                os.remove(staging)


def _build_report(
    loaded,
    units,
    records,
    output,
    total_duration_ms,
    output_path,
    output_format,
    *,
    chain,
    cache_store,
    export_info,
    voices,
    lexicon,
    fallback_used,
    overlap,
    overflow,
    stitch,
    metrics,
    strict,
    music,
    preview_cues=None,
    piper_noise=None,
    piper_noise_w=None,
    byte_identical=False,
    pitch="+0Hz",
    volume="+0%",
    language=None,
    concurrency=None,
) -> dict:
    fits = [r["fit"] for r in records] or [0.0]
    cuts = [(r["unit"], r["cut_ms"]) for r in records if r["cut_ms"]]
    bleeds = [(r["unit"], r["bleed_ms"]) for r in records if r["bleed_ms"]]
    overlap_trims = [(r["unit"], r["overlap_trim_ms"]) for r in records if r["overlap_trim_ms"]]
    silent_units = [(r["unit"], r["voice"]) for r in records if r["silent"]]
    clipped_units = [
        (r["unit"], round(float(r.get("clipped_pct", 0.0)), 4))
        for r in records
        if float(r.get("clipped_pct", 0.0)) >= CLIPPING_WARN_PCT
    ]
    source_ids = [c.index for c in loaded.cues]
    unit_ids = [c.index for unit in units for c in unit.cues]
    spoken_ids = [cue_id for r in records for cue_id in r["cues"]]
    missing_audio = sorted(set(source_ids) - set(spoken_ids))
    duplicate_audio = sorted({i for i in spoken_ids if spoken_ids.count(i) > 1})
    preservation = {
        "source_cues": len(source_ids),
        "cues_in_units": len(unit_ids),
        "cues_with_audio": len(set(spoken_ids)),
        "missing_audio": missing_audio,
        "duplicate_audio": duplicate_audio,
        "raw_text_cues": sum(1 for c in loaded.cues if getattr(c, "raw_text", "")),
        "complete": not missing_audio and not duplicate_audio and set(source_ids) == set(unit_ids),
    }
    audio_validation = {
        "units_checked": len(records),
        "units_with_clipping": len(clipped_units),
        "max_clipped_pct": max((float(r.get("clipped_pct", 0.0)) for r in records), default=0.0),
        "clipping_threshold_pct": CLIPPING_WARN_PCT,
        "silent_units": len(silent_units),
    }
    duration_delta = len(output) - total_duration_ms

    report = {
        "input": os.path.basename(loaded.path or ""),
        "format_in": loaded.fmt,
        "encoding": loaded.encoding,
        "cues": len(loaded.cues),
        "repaired": loaded.repairs,
        "output": output_path,
        "format_out": output_format,
        "export_ok": bool(export_info.get("ok")),
        "target_ms": total_duration_ms,
        "final_ms": len(output),
        "duration_delta_ms": duration_delta,
        "units": len(records),
        "stitched_units": sum(1 for r in records if r["stitched"]),
        "renders": sum(r["renders"] for r in records),
        "rate_fitted": sum(1 for r in records if "rate-fit" in r["tags"]),
        "safety_atempo": sum(1 for r in records if "safety-atempo" in r["tags"]),
        "compressed": sum(1 for r in records if any(t.startswith("COMPRESS") for t in r["tags"])),
        "silent_units": {"count": len(silent_units), "units": silent_units},
        "preservation": preservation,
        "audio_validation": audio_validation,
        "clipped_units": {"count": len(clipped_units), "units": clipped_units},
        "cuts": {"count": len(cuts), "total_ms": sum(c for _, c in cuts), "units": cuts},
        "bleeds": {"count": len(bleeds), "total_ms": sum(b for _, b in bleeds), "units": bleeds},
        "overlap_trims": {"count": len(overlap_trims), "units": overlap_trims},
        "fit": {"min": min(fits), "mean": round(sum(fits) / len(fits), 4), "max": max(fits)},
        "language": language,
        "concurrency": concurrency or {},
        "engines": [e.name for e in chain],
        "fallback_engines": sorted(fallback_used),
        "speaker_voices": voices,
        "lexicon_entries": len(lexicon or {}),
        "cache": cache_store.stats,
        "loudness": {
            "enabled": bool(export_info.get("loudnorm")),
            "two_pass": bool(export_info.get("two_pass")),
            "measured": export_info.get("measured"),
        },
        "music": music,
        "prosody": {"pitch": pitch, "volume": volume},
        "policies": {"overflow": overflow, "overlap": overlap, "stitch": stitch},
        "preview_cues": preview_cues,
        "piper": {
            "noise": piper_noise,
            "noise_w": piper_noise_w,
            "deterministic": piper_noise_w == PIPER_DETERMINISTIC_NOISE_W,
            "byte_identical": byte_identical,
        },
        "alignment": None,
        "sources": {name: sum(1 for r in records if r["engine"] == name) for name in ("edge_tts", "piper", "pyttsx3")},
        "units_detail": records,
    }

    if metrics:
        report["alignment"] = measure_alignment(output, records)

    reasons = []
    if report["cuts"]["count"]:
        reasons.append(f"{report['cuts']['count']} material cut(s)")
    if report["bleeds"]["count"]:
        reasons.append(f"{report['bleeds']['count']} line(s) bled past their cue")
    if fallback_used:
        reasons.append(f"degraded to {', '.join(sorted(fallback_used))}")
    if abs(duration_delta) > 60:
        reasons.append(f"duration off by {duration_delta} ms")
    if len(records) != len(units):
        reasons.append(f"{len(units) - len(records)} unit(s) produced no audio")
    if missing_audio:
        reasons.append(f"{len(missing_audio)} cue(s) produced no audio")
    if duplicate_audio:
        reasons.append(f"{len(duplicate_audio)} cue(s) produced audio more than once")
    if set(source_ids) != set(unit_ids):
        reasons.append("not every subtitle cue was placed into a render unit")
    if clipped_units:
        reasons.append(f"{len(clipped_units)} unit(s) clipped")
    if silent_units:
        reasons.append(f"{len(silent_units)} unit(s) came back silent (the voice cannot speak that text?)")
    if not report["export_ok"]:
        reasons.append(f"the mix could not be written to {output_path}")
    alignment = report.get("alignment")
    if alignment and alignment.get("within_150ms_pct") is not None and alignment["within_150ms_pct"] < 90:
        reasons.append(f"alignment {alignment['within_150ms_pct']}% within 150 ms")
    report["strict"] = {"requested": strict, "passed": not reasons, "reasons": reasons}
    return report


def _print_report(report: dict) -> None:
    fits = report["fit"]
    print("\n" + "=" * 64)
    print("QUALITY REPORT")
    print(f"  render units        : {report['units']} ({report['stitched_units']} stitched from several cues)")
    print(f"  cues covered        : {sum(len(r['cues']) for r in report['units_detail'])} of {report['cues']}")
    preservation = report.get("preservation") or {}
    if preservation:
        status = "complete" if preservation.get("complete") else "INCOMPLETE"
        print(
            f"  preservation        : {preservation.get('cues_with_audio', 0)} of "
            f"{preservation.get('source_cues', 0)} cues spoken ({status}; "
            f"{preservation.get('raw_text_cues', 0)} original texts kept)"
        )
    validation = report.get("audio_validation") or {}
    if validation:
        print(
            f"  audio validation    : {validation.get('units_with_clipping', 0)} clipped, "
            f"{validation.get('silent_units', 0)} silent"
        )
    if report.get("language"):
        print(f"  language            : {report['language']}")
    print(f"  engines             : {', '.join(report['engines'])}")
    if report["fallback_engines"]:
        print(f"  fell back to        : {', '.join(report['fallback_engines'])}")
    print(
        f"  TTS renders         : {report['renders']} "
        f"({report['rate_fitted']} rate-fitted, {report['safety_atempo']} safety-atempo, "
        f"{report['compressed']} compressed)"
    )
    cache = report["cache"]
    if cache.get("enabled"):
        print(f"  cache               : {cache['hits']} hit / {cache['misses']} miss")
    print(f"  fit ratio           : min {fits['min']:.2f}x  mean {fits['mean']:.2f}x  max {fits['max']:.2f}x")
    print(
        f"  material cuts       : {report['cuts']['count']}"
        + (f" ({report['cuts']['total_ms']} ms total)" if report["cuts"]["count"] else "")
    )
    if report["bleeds"]["count"]:
        print(f"  bleeding into next  : {report['bleeds']['count']} ({report['bleeds']['total_ms']} ms total)")
    if report["overlap_trims"]["count"]:
        print(f"  overlap trims       : {report['overlap_trims']['count']}")
    if report["silent_units"]["count"]:
        print(f"  silent renders      : {report['silent_units']['count']} (check the voice can speak this language)")
    if report["speaker_voices"]:
        print(f"  speaker voices      : {len(report['speaker_voices'])}")
    if report["lexicon_entries"]:
        print(f"  pronunciation rules : {report['lexicon_entries']}")
    piper = report.get("piper") or {}
    if piper.get("byte_identical"):
        print("  reproducibility     : byte-identical renders")
    elif piper.get("deterministic"):
        print("  reproducibility     : repeatable timing (piper noise_w 0)")
    if report["loudness"]["enabled"]:
        print(f"  loudness            : EBU R128 {'two-pass' if report['loudness']['two_pass'] else 'one-pass'}")
    alignment = report.get("alignment")
    if alignment:
        if alignment["onsets_matched"]:
            print(
                f"  alignment           : {alignment['within_150ms_pct']}% within 150 ms "
                f"(median {alignment['median_abs_offset_ms']} ms / max {alignment['max_abs_offset_ms']} ms "
                f"over {alignment['onsets_matched']} units with a detected onset)"
            )
        if alignment["onsets_missing"]:
            print(
                f"  no onset detected   : {alignment['onsets_missing']} units "
                f"(short/quiet lines; excluded from the offsets above)"
            )
    print(f"  final vs target     : {report['final_ms']} ms vs {report['target_ms']} ms")
    if report["repaired"]:
        print(f"  input repairs       : {len(report['repaired'])}")
    if report["strict"]["requested"]:
        verdict = "PASSED" if report["strict"]["passed"] else "FAILED"
        print(
            f"  strict gate         : {verdict}"
            + ("" if report["strict"]["passed"] else f" ({'; '.join(report['strict']['reasons'])})")
        )
