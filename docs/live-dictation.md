# How live dictation works

Live dictation types text at each pause while you keep talking, then corrects the last few
seconds in place. This document covers how audio is recorded, how the typed text is
corrected, and how MAI-Transcribe-2.5 is called through OpenRouter. For usage and spoken
commands, see the [README](../README.md#live-dictation).

```
mic, 48 kHz, 50 ms blocks
  -> LiveSegmenter     cuts a chunk at each pause
  -> LiveController    one worker thread
       fast pass       transcribe the new chunk, type it
       correction      transcribe the whole window again, rewrite what differs
  -> output target     achat socket, WezTerm pane, or keyboard
```

| File | Role |
|---|---|
| `whisper_dictate.py` | Opens the microphone, connects the parts (`start_live`), chooses the model |
| `live_segmenter.py` | Detects speech and pauses |
| `live_session.py` | Tracks typed text and calculates each edit |
| `live_controller.py` | Runs the passes in order, handles spoken commands |
| `live_output.py`, `live_achat.py` | Apply an edit to the focused window |
| `asr_openrouter.py`, `asr_models.py` | OpenRouter client and model ids |

## Recording

Audio is captured with `sounddevice` as mono float32 at 48 kHz. That is the native rate of
EasyEffects, so the input is not resampled while recording. Each model call converts its own
copy with `scipy.signal.resample_poly`: 24 kHz for hosted models (`api_sample_rate`), 16 kHz
for local models and the GPU server.

Speech detection compares RMS volume with `silence_threshold`; there is no neural VAD.

- **10 ms attack.** A block counts as speech if any 10 ms slice reaches the threshold.
  Averaging a whole block hid quiet leading consonants, and they were cut off.
- **300 ms pre-roll.** Each chunk includes the audio from just before speech was detected
  (`live_preroll_ms`).
- **Chunk boundaries.** A chunk ends after 600 ms of silence, or at 8 s if you don't pause.
  Chunks with less than 200 ms of speech are dropped.
- **Block copies.** `sounddevice` reuses its buffer, so every block is copied.
- **Playback.** While a recording is being played back, the segmenter receives silence, so
  the playback is not dictated.

One-shot recording uses the same 10 ms attack in a simpler gate (`SilenceGate`). It drops
silence after 500 ms and restores the last 40 ms when speech resumes.

## Typing and correcting

1. **Fast pass.** The new chunk is transcribed alone and typed immediately. Case and spacing
   are adjusted to the text before the cursor.
2. **Correction pass.** If no other chunk is waiting, the whole window (up to 12 s of audio)
   is transcribed again. The result is compared with what was typed, and everything after
   their common prefix is backspaced and retyped. A correction that needs more than 80
   backspaces is skipped.
3. **Commit.** Committed text is never changed by a correction. The window is committed when
   it is full, after a 1.2 s pause, when focus moves, and after a spoken command.

All of this runs on one thread, so edits are applied in order and a correction cannot be
overtaken by newer text.

How safely an edit can be applied depends on the target:

- **achat:** each edit carries the line's revision number and is rejected if you changed the
  line in the meantime.
- **Other WezTerm panes:** the text before the cursor is read from the screen for context, but
  corrections are plain backspaces.
- **Other windows:** the line cannot be read at all, and corrections are plain backspaces.

Outside achat, typing by hand in the same window during a session can therefore lose text.

## MAI-Transcribe-2.5 through OpenRouter

Select `mai-transcribe-2.5` in the Model menu. The key comes from `$OPENROUTER_API_KEY`, or
else `openrouter_api_key` in `config.json`. Each call is one `POST` to
`https://openrouter.ai/api/v1/audio/transcriptions`, with a 16-bit WAV as base64:

```json
{
  "model": "microsoft/mai-transcribe-2.5",
  "input_audio": {"data": "<base64 WAV>", "format": "wav"},
  "language": "en",
  "provider": {"options": {"azure": {"phraseList": {"phrases": ["kubectl", "rebase"]}}}}
}
```

We use the `text` field of the response and log `usage.cost`. The endpoint has no documented
streaming mode; the live effect comes entirely from sending short chunks.

**Vocabulary, not a prompt.** `gpt-transcribe` receives our full prompt, including earlier
dictated text. MAI receives only the terms on `Vocabulary:` lines: the context pack, spoken
command words, ticket keys and the `vocabulary` setting. It therefore never sees the
preceding text. The correction pass makes up for part of that, because it hears the whole
window at once.

**Corrections need remote mode.** A hosted model bypasses the GPU server, but corrections and
fallback models are only used in live mode when `remote_server.enabled` is true. With remote
mode off, MAI types each chunk once, never corrects it, and a failed chunk is lost.

**Failures (remote mode on).** Calls time out after 10 s. If the fast pass fails, the chunk goes through
`fallback_models` in order: `gpt-transcribe`, local Qwen, then Whisper `base`. MAI is then
treated as unavailable, with corrections off, until the next background check (every 120 s
by default). For hosted models that check only confirms that an API key is set.

**Cost.** Billing is per second of audio, and corrections send the same audio again. A
session therefore costs more than its speaking time suggests. Set `live_corrections` to
`false` to send each chunk only once.

## To check

We moved from `mai-transcribe-2` to 2.5 by changing the model id and kept the Azure
`phraseList` option. As of 2026-12-15, OpenRouter's
[page for 2.5](https://openrouter.ai/microsoft/mai-transcribe-2.5) documents keyword hints as
a top-level `keyterms` array (up to 1000 terms) and does not mention `phraseList`. We have
not tested whether `phraseList` still has any effect on 2.5.
