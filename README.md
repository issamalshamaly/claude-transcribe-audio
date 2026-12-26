# transcribe-audio

Claude cannot listen to audio files. This Claude Code skill gives it ears: paste the path of a voice
note, a call or a meeting, and Claude turns it into text on your own computer and gets on with what you
asked.

- **Private.** Recordings are transcribed locally with [faster-whisper](https://github.com/SYSTRAN/faster-whisper). The recording is never uploaded. The text goes to Claude, like anything else in your conversation.
- **Free.** No API key and no account.
- **Good with Arabic**, dialects included, plus English and about 100 other languages, detected per file.
- **Gets names right more often.** Claude passes the names in your project as hints.
- **Does not drop speech silently.** When Whisper skips a stretch, the script redoes it, and says so if it still cannot.
- **Made for WhatsApp notes.** Give it a folder and the notes come out in the order they were sent.

## Install

```
claude plugin marketplace add issamalshamaly/claude-transcribe-audio
claude plugin install transcribe-audio@transcribe-audio-marketplace
```

To give it to everyone who works on one repository, copy `plugins/transcribe-audio/skills/transcribe-audio`
into that repository's `.claude/skills/` and commit it.

## Use

Paste a path, in any language:

> /home/me/Downloads/WhatsApp Ptt 2026-12-21 at 1.18.01 PM.ogg do what he asks

The first time, Claude asks before it downloads the speech engine and model: about 2 GB, or 5.5 GB with
an NVIDIA GPU. After that it works offline.

The script also runs without Claude:

```
python3 plugins/transcribe-audio/skills/transcribe-audio/scripts/transcribe.py notes/ --out texts/
```

## What it needs

Python 3.9 or newer, or [uv](https://docs.astral.sh/uv/). ffmpeg is not needed.

| Computer | Runs on | Model | State |
| --- | --- | --- | --- |
| Linux with an NVIDIA GPU | GPU | large-v3 | tested: a one-minute voice note in about 10 seconds; 44 Arabic notes (53 minutes in all) in 8 minutes (laptop RTX 4060) |
| Linux without one | CPU | large-v3-turbo | tested: about real time on a 24-thread laptop CPU |
| macOS, Windows | CPU | large-v3-turbo | should work, not tested yet |

It runs in Claude Code on your computer, not in the claude.ai chat.

## Limits

The text is a guess. Names and numbers are where it goes wrong, so check them before you rely on them.
It does not tell speakers apart.

## Remove

Uninstall the plugin, then delete `~/.local/share/transcribe-audio` and the `Systran` and
`mobiuslabsgmbh` folders in `~/.cache/huggingface/hub`.

MIT license.
