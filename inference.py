from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import torch

from ltx_core.model.video_vae import get_video_chunks_number
from ltx_pipelines import ARA2VidDistilledPipeline
from ltx_pipelines.utils.media_io import encode_video
from ltx_pipelines.utils.step_timer import StepTimer, set_step_timer, timed_step
from util import (
    build_first_frame_images,
    build_tiling_config,
    encode_first_frame_channel_condition,
    load_prompt_schedule,
    optional_int,
    resolve_output_path,
    unit_interval,
    valid_num_frames,
)

DEFAULT_PROMPT = (
    "Natural audio-driven speaking motion with accurate lip synchronization, smooth and continuous facial "
    "animation, subtle head movement, natural blinking, gentle breathing, and relaxed upper-body motion. "
    "Expressions and gestures should respond naturally to the rhythm, tone, and emotion of the speech while "
    "remaining restrained and realistic.\n\n"
    "Maintain strong temporal consistency across all frames. Keep facial appearance, identity, pose, body "
    "structure, clothing details, lighting, and background stable throughout the video. Avoid sudden motion "
    "changes, excessive gestures, unnatural expression shifts, frame-to-frame appearance variation, flickering, "
    "jitter, ghosting, texture instability, temporal artifacts, or deformation. All motion should be coherent, "
    "fluid, stable, and naturally driven by the audio."
)

# Previous scene-specific default prompt: A friendly young professional sits in a softly lit home office in a
# medium close-up shot, facing the camera with natural eye contact. Realistic conversational video-call framing,
# subtle head motion, natural blinking, soft facial expressions, clear lip sync, gentle breathing, and small
# relaxed hand gestures while speaking.


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AvatarForever one-stage autoregressive A2V inference.")

    model = parser.add_argument_group("model")
    model.add_argument("--distilled-checkpoint-path", type=Path, required=True)
    model.add_argument("--gemma-root", type=Path, required=True)

    generation = parser.add_argument_group("generation")
    generation.add_argument(
        "--audio-path",
        type=Path,
        default=None,
        help="Driving speech audio. Required unless --generate-audio is set.",
    )
    generation.add_argument(
        "--generate-audio",
        action="store_true",
        help="Generate speech jointly with the video from --prompt instead of conditioning on --audio-path.",
    )
    generation.add_argument("--prompt", default=DEFAULT_PROMPT)
    generation.add_argument(
        "--prompt-schedule",
        type=Path,
        default=None,
        help='JSON list of {"start": seconds, "prompt": text}; switches prompts per AR chunk. Overrides --prompt.',
    )
    generation.add_argument(
        "--switch-renoise-video",
        type=unit_interval,
        default=0.0,
        help="At each prompt-switch chunk, re-noise the previous chunk's video to this strength (0-1) and redo it.",
    )
    generation.add_argument(
        "--switch-renoise-audio",
        type=unit_interval,
        default=0.0,
        help="Same as --switch-renoise-video for the generated audio. Requires --generate-audio.",
    )
    generation.add_argument(
        "--switch-renoise-extra-history",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="On switch chunks, also keep chunk k-2 as frozen context for the re-noised chunk k-1.",
    )
    generation.add_argument(
        "--switch-renoise-write-back",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep the re-denoised chunk k-1 in the output (--no-... uses it only as context for chunk k).",
    )
    generation.add_argument("--seed", type=int, default=42)
    generation.add_argument("--height", type=int, default=512)
    generation.add_argument("--width", type=int, default=768)
    generation.add_argument(
        "--num-frames",
        type=valid_num_frames,
        default=2001,
        help="Output frame count. Must follow 8n+1; default: %(default)s.",
    )
    generation.add_argument("--frame-rate", type=float, default=25.0)
    generation.add_argument(
        "--stage1-sigmas",
        type=float,
        nargs="+",
        default=(1.0, 0.98125, 0.909375, 0.421875, 0.0),
    )
    generation.add_argument("--fast-infer", action=argparse.BooleanOptionalAction, default=False)

    autoregressive = parser.add_argument_group("autoregressive")
    autoregressive.add_argument("--ar-video-chunk-size", type=int, default=4)
    autoregressive.add_argument("--ar-history-chunk-count", type=optional_int, default=1)
    autoregressive.add_argument("--ar-sink-first-chunk", action=argparse.BooleanOptionalAction, default=True)
    autoregressive.add_argument("--ar-relative-positions", action=argparse.BooleanOptionalAction, default=True)
    autoregressive.add_argument("--ar-history-feature-cache", action=argparse.BooleanOptionalAction, default=False)
    autoregressive.add_argument(
        "--first-frame-prefix-condition",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Reuse chunk-0 video latent and aligned audio tokens as a dynamic AR condition.",
    )
    autoregressive.add_argument(
        "--first-frame-condition-position",
        choices=("prepend", "append"),
        default="prepend",
    )

    first_frame = parser.add_argument_group("first-frame conditioning")
    first_frame.add_argument("--first-frame-condition-image-path", type=Path, default=None)
    first_frame.add_argument("--first-frame-image-strength", type=float, default=1.0)
    first_frame.add_argument("--first-frame-image-crf", type=int, default=0)
    first_frame.add_argument(
        "--first-frame-channel-condition",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the supplied first frame, or derive the channel condition from generated chunk 0.",
    )
    first_frame.add_argument(
        "--first-frame-channel-condition-mode",
        choices=("add", "gated"),
        default="gated",
    )
    first_frame.add_argument(
        "--first-frame-channel-condition-init",
        choices=("zero", "xavier", "kaiming"),
        default="zero",
    )

    tiling = parser.add_argument_group("VAE tiling")
    tiling.add_argument("--spatial-tile-size", type=int, default=512)
    tiling.add_argument("--spatial-tile-overlap", type=int, default=64)
    tiling.add_argument("--temporal-tile-size", type=int, default=256)
    tiling.add_argument("--temporal-tile-overlap", type=int, default=8)

    output = parser.add_argument_group("output")
    output.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "videos")
    output.add_argument("--output-path", type=Path, default=None)
    output.add_argument(
        "--profile-json",
        type=Path,
        default=None,
        help="Write per-step wall time and VRAM (synchronizing CUDA around each step) to this JSON file.",
    )
    output.add_argument("--video-crf", type=int, default=12, help="x264 CRF (0-51; lower is higher quality).")
    output.add_argument(
        "--video-preset",
        choices=("ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow"),
        default="fast",
        help="Optional x264 encoding preset. Slower presets improve compression efficiency.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.generate_audio == (args.audio_path is not None):
        parser.error("Pass exactly one of --audio-path or --generate-audio.")
    prompt_schedule = None
    if args.prompt_schedule is not None:
        try:
            prompt_schedule = load_prompt_schedule(args.prompt_schedule)
        except (OSError, ValueError) as exc:
            parser.error(f"--prompt-schedule: {exc}")
        if prompt_schedule[0][0] != 0:
            parser.error("--prompt-schedule: the first entry must start at 0.")
    if (args.switch_renoise_video > 0 or args.switch_renoise_audio > 0) and prompt_schedule is None:
        parser.error("--switch-renoise-* requires --prompt-schedule.")
    if args.switch_renoise_audio > 0 and not args.generate_audio:
        parser.error("--switch-renoise-audio requires --generate-audio.")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    if args.generate_audio and prompt_schedule is None and args.prompt == DEFAULT_PROMPT:
        logging.warning(
            "--generate-audio with the default prompt: it describes motion only, so no speech content is specified. "
            'Pass --prompt with the spoken line in quotes, e.g. \'She says warmly: "Hey everyone..."\'.'
        )

    step_timer = StepTimer(torch.device("cuda")) if args.profile_json is not None else None
    set_step_timer(step_timer)

    with timed_step("set up model builders", "initial"):
        pipeline = ARA2VidDistilledPipeline(
            distilled_checkpoint_path=str(args.distilled_checkpoint_path),
            spatial_upsampler_path=None,
            gemma_root=str(args.gemma_root),
            loras=[],
        )
    images = build_first_frame_images(
        args.first_frame_condition_image_path,
        strength=args.first_frame_image_strength,
        crf=args.first_frame_image_crf,
    )
    with timed_step("load first-frame image (own VAE encoder)", "initial"):
        first_frame_channel_condition_latent = encode_first_frame_channel_condition(
            pipeline,
            image_path=args.first_frame_condition_image_path,
            enabled=args.first_frame_channel_condition,
            height=args.height,
            width=args.width,
            crf=args.first_frame_image_crf,
        )
    derive_channel_condition_from_first_chunk = (
        args.first_frame_channel_condition and first_frame_channel_condition_latent is None
    )
    tiling_config = build_tiling_config(args)
    video_chunks_number = get_video_chunks_number(args.num_frames, tiling_config)
    output_path = resolve_output_path(args)

    start_time = time.time()
    with torch.inference_mode():
        video, audio = pipeline(
            prompt=prompt_schedule[0][1] if prompt_schedule else args.prompt,
            seed=args.seed,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            frame_rate=args.frame_rate,
            images=images,
            audio_path=None if args.generate_audio else str(args.audio_path),
            audio_start_time=0.0,
            audio_max_duration=args.num_frames / args.frame_rate,
            generate_audio=args.generate_audio,
            prompt_schedule=prompt_schedule,
            switch_renoise_video=args.switch_renoise_video,
            switch_renoise_audio=args.switch_renoise_audio,
            switch_renoise_extra_history=args.switch_renoise_extra_history,
            switch_renoise_write_back=args.switch_renoise_write_back,
            tiling_config=tiling_config,
            enhance_prompt=False,
            stage_mode="one-stage",
            stage1_sigmas=args.stage1_sigmas,
            ar_video_chunk_size=args.ar_video_chunk_size,
            ar_history_chunk_count=args.ar_history_chunk_count,
            ar_sink_first_chunk=args.ar_sink_first_chunk,
            ar_relative_positions=args.ar_relative_positions,
            ar_history_feature_cache=args.ar_history_feature_cache,
            ar_first_frame_prefix_condition=args.first_frame_prefix_condition,
            ar_first_frame_condition_position=args.first_frame_condition_position,
            first_frame_channel_condition_latent=first_frame_channel_condition_latent,
            first_frame_channel_condition_init=args.first_frame_channel_condition_init,
            first_frame_channel_condition_mode=args.first_frame_channel_condition_mode,
            ar_first_frame_channel_condition_from_first_chunk=derive_channel_condition_from_first_chunk,
            ar_channel_condition_current_chunk_only=args.first_frame_channel_condition,
            fast_infer=args.fast_infer,
        )

        if step_timer is not None:
            # Decoding is lazy inside encode_video; run it first so VAE decode and mp4 writing are timed apart.
            with timed_step("decode video (VAE)", "decode"):
                video = iter(list(video))
        with timed_step("write mp4 (CPU x264)", "decode"):
            encode_video(
                video=video,
                fps=args.frame_rate,
                audio=audio,
                output_path=str(output_path),
                video_chunks_number=video_chunks_number,
                crf=args.video_crf,
                preset=args.video_preset,
            )

    generation_seconds = time.time() - start_time
    logging.info("Generation finished in %.2fs (%d frames).", generation_seconds, args.num_frames)
    logging.info("Saved video to %s", output_path)
    if step_timer is not None:
        step_timer.write_json(
            args.profile_json,
            num_frames=args.num_frames,
            frame_rate=args.frame_rate,
            height=args.height,
            width=args.width,
            seed=args.seed,
            fast_infer=args.fast_infer,
            history_feature_cache=args.ar_history_feature_cache,
            prompt_schedule=[{"start": start, "prompt": text} for start, text in prompt_schedule or ()],
        )
        set_step_timer(None)
        logging.info("Saved step profile to %s", args.profile_json)


if __name__ == "__main__":
    main()
