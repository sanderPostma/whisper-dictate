# How Transcribe works

Transcribe records your microphone and the computer's sound output together, for meetings and
other long recordings, and turns them into one text file. It starts and stops from the tray
menu and has no time limit. This document covers how the audio is recorded, how it is turned
into text, and how MAI-Transcribe-2.5 is called through OpenRouter.

```
microphone (sounddevice) --+
                           +--> every 25 s: mix --> queue --> one worker --> model
speakers (parec) ----------+                                                   |
                                        save dialog <-- temporary text file <--+
```

The session code is in `whisper_dictate.py`, from `start_transcribe_session` to
`_finish_transcript`. The OpenRouter client is in `asr_openrouter.py`, with the model ids in
`asr_models.py`.

## Recording

Both sources are captured as mono float32 at `sample_rate` (48 kHz by default):

- **Microphone:** a `sounddevice` input stream on the default input.
- **Speakers:** every PulseAudio/PipeWire output has a "monitor" source that carries what it
  plays. `pactl get-default-sink` gives the current output, and `parec` records its monitor.
  This works with any app, including calls in a browser.

Every 25 s (`transcribe_chunk_seconds`) both buffers are emptied and mixed: the shorter one is
padded with silence, the two are added together, and the result is clipped to the valid range.
Chunks shorter than 0.5 s or almost silent (RMS below 0.001) are skipped. There is no other
silence detection.

Consequences of this approach:

- **No speaker labels.** You and the others end up in one mono signal.
- **Echo.** Without headphones, the microphone also picks up the speakers, so the same speech
  is in the mix twice.
- **Fixed cuts.** Chunks do not overlap and are not cut at pauses, so a word on a boundary can
  be split.
- **Small offset.** Speaker audio is read one second at a time, so it can be up to about a
  second out of step with the microphone. The last second of it can be lost on stop.
- **Output device.** The monitor is chosen at the start. Switching to another output, such as
  a headset, during a session is not followed.

## From audio to text

One worker transcribes the chunks in order and adds each result to a temporary text file, so a
slow model delays the text but never the recording. Each chunk is sent once. Unlike live
dictation, there is no correction pass, and text replacements are not applied.

On stop, the app waits for every queued chunk before it offers to save. "Discard" deletes the
temporary file; closing the dialog keeps it and shows its path. Only text is written to disk,
so the audio of a failed chunk cannot be recovered. The number of failed chunks is reported at
the end.

## MAI-Transcribe-2.5 through OpenRouter

Select `mai-transcribe-2.5` in the Model menu. The key comes from `$OPENROUTER_API_KEY`, or
else `openrouter_api_key` in `config.json`. Each chunk is converted to 24 kHz
(`api_sample_rate`), encoded as a 16-bit WAV (about 1.2 MB for 25 s) and sent in one `POST` to
`https://openrouter.ai/api/v1/audio/transcriptions`:

```json
{
  "model": "microsoft/mai-transcribe-2.5",
  "input_audio": {"data": "<base64 WAV>", "format": "wav"},
  "language": "en",
  "provider": {"options": {"azure": {"phraseList": {"phrases": ["kubectl", "rebase"]}}}}
}
```

We use the `text` field of the response and log `usage.cost`.

- **Language:** the language selected in the tray is sent with every chunk.
- **Vocabulary:** MAI gets a list of terms instead of a prompt: the context pack, spoken
  command words, ticket keys and the `vocabulary` setting. It does not see the text of earlier
  chunks.
- **Failures:** with `remote_server.enabled` on, a failed chunk goes through `fallback_models`
  (`gpt-transcribe`, local Qwen, then Whisper `base`), and the next chunk tries MAI again. With
  it off there is no fallback and the chunk is lost. MAI itself never uses the GPU server.
- **Cost:** OpenRouter lists $0.10 per hour of audio (2026-12-15).
- **Privacy:** the mix includes the other people in a call, and it is sent to OpenRouter and
  Azure.

## Transcribe File

**Transcribe File...** is a separate function for existing audio and video. With
`remote_server.enabled` on, `ffmpeg` decodes the file and it is sent to the selected model in
**one** request; the text is saved next to the source file. With it off, the local `whisper`
command runs instead. That command does not know hosted models, so MAI needs the setting on.

## To check

These points come from the code and from OpenRouter's documentation; none has been tested.

- **Vocabulary field.** We kept the Azure `phraseList` option when moving from
  `mai-transcribe-2` to 2.5. OpenRouter's
  [page for 2.5](https://openrouter.ai/microsoft/mai-transcribe-2.5) documents a top-level
  `keyterms` array instead, so our terms may be ignored.
- **Long files.** OpenRouter's
  [speech-to-text guide](https://openrouter.ai/docs/guides/overview/multimodal/stt) gives a
  25 MB upload limit for providers such as Azure, and a 60 s processing timeout. At our rate
  25 MB is about 8 minutes, so Transcribe File may fail on longer files with MAI. Sessions are
  not affected, because they send 25 s at a time.
