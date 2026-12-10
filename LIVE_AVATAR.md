# Live avatar branch (`live-avatar`)

This branch extends Avatar-Forever inference toward a live, conversational avatar: the model generates its own speech from text, the prompt can change while the video is being generated (for example listening → speaking → listening), and the hand-off at each prompt switch is repaired so the avatar starts speaking on cue.

Everything is opt-in. Without the new flags, `inference.py` behaves as on `main` (audio-driven generation).

## What the branch adds

| Flag | What it does |
| --- | --- |
| `--generate-audio` | Generate speech jointly with the video from the prompt, instead of driving the video with `--audio-path`. Pass exactly one of the two. |
| `--prompt-schedule FILE` | JSON list of `{"start": seconds, "prompt": text}`. Each autoregressive (AR) chunk uses the prompt active at its midpoint. Overrides `--prompt`. |
| `--switch-renoise-video S` | At every chunk where the prompt changes, re-noise the previous chunk's video to strength `S` (0–1) and redo it under the new prompt. |
| `--switch-renoise-audio S` | The same for the generated audio. Requires `--generate-audio`. |
| `--switch-renoise-extra-history` | While redoing the previous chunk, keep the chunk before it as frozen context. |
| `--[no-]switch-renoise-write-back` | Keep the redone chunk in the output (default), or use it only as context for the new chunk. |
| `--profile-json FILE` | Write per-step wall time and VRAM (model loading, prompt encoding, every chunk, VAE decode, mp4 writing) to a JSON file. |

It also fixes `inference.py` on `main`, which failed at startup because the pipeline requires a `loras` argument, and adds `uv.lock` for reproducible installs.

## Setup

Get the branch, either as a fresh clone or in an existing clone of the original repository:

```bash
git clone -b live-avatar https://github.com/Ohagage/avatarforever.git
# or, in an existing clone:
git remote add fork https://github.com/Ohagage/avatarforever.git
git fetch fork && git switch -c live-avatar fork/live-avatar
```

Then install and download the weights exactly as in the [README](README.md#inference):

```bash
uv sync --all-packages
# checkpoints/avatarforever-ltx-2.3-22b.safetensors
# checkpoints/gemma-3-12b-it-qat-q4_0-unquantized/
```

All examples below run from the repository root and use these two common arguments:

```bash
CKPT="--distilled-checkpoint-path checkpoints/avatarforever-ltx-2.3-22b.safetensors \
      --gemma-root checkpoints/gemma-3-12b-it-qat-q4_0-unquantized"
```

`--num-frames` must be `8n+1` at 25 fps: `505` is 20.2 s, `753` is 30.1 s, `1505` is 60.2 s.

## Examples

### 1. Audio-driven, as on `main`

```bash
uv run python inference.py $CKPT \
  --audio-path /path/to/speech.wav \
  --first-frame-condition-image-path /path/to/avatar.png \
  --output-path outputs/audio_driven.mp4
```

### 2. Generated speech from a single prompt

Put the spoken line in quotes inside the prompt, and describe the voice:

```bash
uv run python inference.py $CKPT \
  --generate-audio \
  --first-frame-condition-image-path /path/to/avatar.png \
  --prompt 'A woman sits in a bright living room and faces the camera. She says in a warm, clear voice: "Hi! Thanks for joining me today." Accurate lip synchronization, quiet room ambience, no music.' \
  --num-frames 249 --fast-infer \
  --output-path outputs/generated_speech.mp4
```

### 3. Listen → speak → listen, with switch re-noise (recommended)

[`examples/live_avatar/listen_speak_listen.json`](examples/live_avatar/listen_speak_listen.json) keeps the avatar silent for 5 s, has it say one line, then silent again. Replace the scene description in each prompt with one that matches your image.

```bash
uv run python inference.py $CKPT \
  --generate-audio \
  --first-frame-condition-image-path /path/to/avatar.png \
  --prompt-schedule examples/live_avatar/listen_speak_listen.json \
  --switch-renoise-video 1.0 --switch-renoise-audio 1.0 \
  --switch-renoise-extra-history --switch-renoise-write-back \
  --num-frames 505 --fast-infer --seed 7 \
  --output-path outputs/listen_speak_listen.mp4
```

These are the settings we use for every scheduled run. Without switch re-noise, the frozen silent history keeps the avatar quiet for most of a speaking prompt.

### 4. One minute with several switches

The same command scales to long runs; only the schedule and the length change:

```bash
uv run python inference.py $CKPT \
  --generate-audio \
  --first-frame-condition-image-path /path/to/avatar.png \
  --prompt-schedule my_60s_schedule.json \
  --switch-renoise-video 1.0 --switch-renoise-audio 1.0 \
  --switch-renoise-extra-history --switch-renoise-write-back \
  --num-frames 1505 --fast-infer --seed 1 \
  --output-path outputs/long_60s.mp4
```

On one NVIDIA GB200, a 60.2 s video with 8 prompt switches took about 80–90 s end to end in our runs, including model loading and decoding.

### 5. Profile a run

Add `--profile-json` to any command. It synchronizes CUDA around each step, so use it for measuring, not for production runs.

```bash
uv run python inference.py $CKPT ... --profile-json outputs/profile.json
```

Each entry in `steps` has `name`, `section` (`initial`, `generation`, `decode`), `seconds`, and allocated, peak and device VRAM in GiB. Chunk steps also record whether the chunk was re-noised.

## Writing a prompt schedule

```json
[
  {"start": 0, "prompt": "... She is silent and listening ... She does not speak. Quiet ambience only."},
  {"start": 5, "prompt": "... She says in a warm voice: \"Hello and welcome.\" Accurate lip synchronization ..."},
  {"start": 13, "prompt": "... She is silent and listening ..."}
]
```

- The first entry must start at 0, and start times must strictly increase.
- Generation runs in chunks of 1.28 s (32 frames). Chunk 0 covers 0–1.0 s, and chunk `k ≥ 1` starts at `1.0 + 1.28·(k−1)` s. Each chunk takes the prompt active at its midpoint, so a switch lands on the nearest chunk boundary.
- Repeat the full scene and identity description in every prompt and change only the action. All our tests used prompts written this way.
- Give each line enough time. In our tests, a 10 s speaking slot held a line of about 25 words.
- With `--fast-infer`, the text encoder stays loaded and each new prompt is encoded when its first chunk starts, as it would be in a live stream.

## How switch re-noise works

Each chunk is generated while attending to a frozen anchor (chunk 0) and the previous chunk. At a listen-to-speak switch, that previous chunk is silent and fully denoised, so the model continues the silence. At every chunk `k` where the prompt changes, switch re-noise:

1. noises chunk `k−1` to `strength × σ₀` (video and audio separately);
2. denoises chunks `k−1` and `k` together under the new prompt, with the anchor, and with chunk `k−2` as frozen context when `--switch-renoise-extra-history` is set;
3. keeps the redone `k−1` in the output when write-back is on.

We compared 12 combinations of strength, modality, extra history and write-back. Only full strength on both audio and video, with extra history and write-back, gave the whole spoken line on cue with no visible jump. Because chunk `k−1` is redone under the new prompt, speech starts up to one chunk (about 0.1–1.4 s) before the scheduled time.

## What we observed

From a 60 s test with two new avatars, 3 seeds each and 8 switches per run, using the recommended settings:

- **Identity holds.** No identity drift or blur over 60 s in any run. The face in the last 10 s matches the first frame as closely as in the first 10 s.
- **Speech can drop out.** For one of the two voices, the generated audio went silent for 20–37 s in 2 of 3 seeds and came back later. Check the audio of long runs.
- **Endings.** In 2 of 3 seeds for one avatar, the picture faded to black after the closing line ("Anyway, thanks for listening"): briefly in one seed, until the end in the other. The closing phrase may cue the fade; this was not tested.
- **Framing.** In one run, the avatar walked out of the shot for about 3 s during a silent part and came back as the same person.
- **ForeverCache** (`--ar-history-feature-cache`) gave no speedup on GB200: inference there is limited by CPU kernel launches, not GPU compute. It stays off by default and is disabled automatically on re-noised chunks.

## Commits on this branch

1. `Add uv.lock for reproducible installs`
2. `inference.py: pass the required loras argument to the pipeline`
3. `Add --generate-audio: generate speech jointly with the video`
4. `Add --prompt-schedule: switch prompts per AR chunk`
5. `Add switch re-noise at prompt-switch chunks`
6. `Add --profile-json: per-step wall time and VRAM profiler`
7. `Add LIVE_AVATAR.md and an example prompt schedule`
