# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

AdVideo Creator v1.0 — a Claude-orchestrated CLI pipeline for creating social media video ads (5-30s), built on MCP (Model Context Protocol). Claude is the brain (writes scripts, grades them, orchestrates tools), the MCP server provides the hands (media generation).

## Commands

```bash
uv sync                        # Install dependencies
uv run python main.py          # Run the CLI client (connects to server)
uv run mcp dev server.py       # Launch MCP Inspector web UI for development
uv run mcp run server.py       # Run server standalone
```

## Architecture

- **main.py** — Entry point, calls `client.main()`
- **server.py** — FastMCP server with project management tools, image generation tools, voice/audio tools, video tools, brand/template tools, cache tools, system tools, config resources, and prompt templates
- **client.py** — Claude-powered conversation loop with tool routing, `/commands`, conversation persistence, asset caching display, session resume, error recovery (`/retry`), shell-escaped path handling for `/import` commands, and Anthropic prompt caching (`cache_control: ephemeral` on system prompt for ~90% token savings on rounds 2-20)
- **grading_engine.py** — Quality gate grading engines. `ImageGrader` evaluates scene images (CLIP similarity + Claude Vision escalation + safe-zone compliance, 5-criteria rubric). `VoiceoverGrader` evaluates voiceover quality (Whisper + pydub, 5-criteria rubric) with language-aware grading: per-language WPM ranges (`LANGUAGE_WPM_RANGES` — e.g. Arabic 100-140, Chinese/Japanese 80-120), Arabic text normalization for transcription comparison (strips tashkeel, normalizes hamza, removes tatweel), and language hints passed to Whisper for accurate transcription. `MusicGrader` evaluates background music (librosa BPM + pydub loudness/loop quality, 4-criteria rubric; mood NOT auto-classified). `ConsistencyGrader` evaluates cross-asset consistency (color palette k-means + BPM-pacing + energy-brightness heuristics, 4-criteria rubric). `CompositionGrader` evaluates composed video quality (ffprobe + pydub, 5-criteria rubric).
- **brand_engine.py** — Brand profile management. `BrandProfileManager` stores/loads brand profiles at `~/.advideo/brand_profiles/<name>.json` with tone, forbidden phrases, color palette, preferred voice/style, and template preferences.
- **image_engine.py** — Image generation with two backends: Replicate API (Flux Schnell, ~1-2s/image) and local Stable Diffusion XL (fallback). Auto-selects based on `REPLICATE_API_TOKEN` env var. API backends generate at native platform resolution (1080x1920 for 9:16, etc.); local SDXL generates at model-optimal resolution (768x1344) and relies on upscaling.
- **audio_engine.py** — Voice generation with two backends: Replicate (premium multilingual via `minimax/speech-02-hd`) and OpenAI TTS API (default fallback). Auto-selects based on `REPLICATE_API_TOKEN` env var (priority: Replicate > OpenAI). Replicate exposes voice settings (`emotion`, `pitch`, `volume`, `speed`, `language_boost`) for expressive ad delivery. Word-level timestamps use `vaibhavs10/incredibly-fast-whisper` on Replicate (keeps pipeline Replicate-only); falls back to OpenAI Whisper API → faster-whisper local → proportional estimation. Also includes programmatic background music with crossfade-smooth looping. **Multilingual support:** `language` parameter selects appropriate voice defaults (`LANGUAGE_VOICE_MAP_OPENAI` / `LANGUAGE_VOICE_MAP_REPLICATE`) and auto-derives `language_boost` from `LANGUAGE_BOOST_MAP_REPLICATE` for the minimax model, and passes language hints to Whisper for accurate transcription.
- **stock_engine.py** — `StockVideoEngine` integrates Pexels Video API for stock footage. Search and download HD clips for establishing shots, lifestyle footage, backgrounds. Requires `PEXELS_API_KEY`. Rate-limited (200 req/hour free tier).
- **video_engine.py** — Video composition (MoviePy) and platform export (FFmpeg). `VideoComposer` handles scene compositing with transitions, text overlays, Ken Burns effects (5 styles + random) for static images, direct video clip playback for stock footage, audio mixing with automatic voiceover ducking. Post-transition duration check ensures video always covers the full voiceover (extends last scene if transition overlaps shrink total duration). `VideoExporter` handles platform-specific encoding with hardware acceleration detection (NVENC, VideoToolbox, VAAPI) and automatic software fallback. **Multilingual support:** `language` parameter on `compose()` and `add_subtitles()` enables RTL text rendering (Arabic, Hebrew, Farsi, Urdu) via Pillow's native HarfBuzz backend (`direction='rtl'`), dual-script font selection (Arial Unicode / Noto Sans for mixed Arabic+English text), auto font-size reduction for overflow, and bundled Noto Sans Arabic font in `fonts/`.
- **progress.py** — `ProgressReporter` utility for CLI progress indicators (spinners, step counters)

The client connects to the MCP server via stdio, discovers all tools, converts them to Claude tool_use format, and sends them alongside conversation messages to the Anthropic API. Claude decides which tools to call; the client executes them against the MCP server and feeds results back.

### MCP Tools

**Project Management:** create_project, get_project_status, list_projects, delete_project, duplicate_project, save_script, load_script, cleanup_project
**Variants:** create_variant, list_variants, compare_variants
**Image Generation:** generate_scene_image, generate_all_scene_images (batch), upscale_image (Real-ESRGAN AI upscaling via Replicate, Lanczos fallback), list_project_images
**Stock Video:** search_stock_video, use_stock_video
**Asset Import:** import_image, import_audio, import_video_clip
**Voice & Audio:** generate_voiceover (supports OpenAI tts-1/tts-1-hd and Replicate minimax/speech-02-hd | minimax/speech-02-turbo, with voice_backend override, Replicate voice settings — emotion/pitch/volume/language_boost — and `language` parameter for multilingual support), generate_scene_voiceover (with `language` parameter), list_voices (shows active backend + both when available, optional `language` filter), generate_background_music, list_project_audio
**Video:** compose_video (supports image_path OR video_path per scene, ken_burns_style + duck_music + `language` params for RTL text overlays), add_subtitles (with `language` parameter for RTL/font support), add_watermark, export_video (generates .meta.json), export_captions, get_thumbnail
**Brand & Templates:** save_brand_profile, load_brand_profile, list_brand_profiles, delete_brand_profile, get_ad_template
**Quality Gates:** evaluate_scene_image, evaluate_voiceover (with `language` parameter for language-aware WPM targets and Arabic text normalization), evaluate_background_music, evaluate_asset_consistency, evaluate_composition
**Cache:** get_cache_status, clear_project_cache
**System:** check_system, install_model

### MCP Resources

- `info://server` — Server version (v1.0.0)
- `info://system` — Live system capabilities
- `config://platforms` — Platform specs (resolution, aspect ratio, codec)
- `config://image-styles` — Stable Diffusion style presets
- `config://transitions` — Video transition types
- `config://grading-rubric` — Marketing effectiveness scoring rubric
- `config://image-models` — Available image generation models and download info
- `config://voices` — TTS voices with descriptions and recommendations (Replicate + OpenAI when both available)
- `config://languages` — Supported languages with codes, names, RTL flag, recommended voices per backend, font, and Whisper code
- `config://export-presets` — Platform export presets (resolution, codec, bitrate)
- `config://pricing` — Per-operation cost estimates for API-based generation tools
- `config://brand-profile` — Currently loaded brand profile (or empty if none)
- `config://ad-templates` — 8 proven ad frameworks with scene structures

### MCP Prompts

- `ad_creator_system` — Comprehensive system prompt with full grading rubric, script format, platform tips, cost transparency, brand/template awareness, and 15-step workflow
- `script_grader` — Grade a script on 6 marketing criteria (returns structured JSON)
- `suggest_improvements` — Targeted rewrites focusing on the lowest-scoring criteria
- `ad_script_brief` — Creative brief template (selling points, emotional triggers, CTA, tone)
- `scene_to_image_prompt` — Scene-to-Stable-Diffusion prompt converter with platform-aware safe-zone framing
- `suggest_voice` — Analyze script tone/audience/platform to recommend best TTS voice (Replicate or OpenAI)
- `final_review` — Quality checklist for video composition plans before rendering
- `asset_grader` — Quality gate instructions for asset generation phase (retry rules, drift prevention, pipeline order)

### Client Commands

```
Project:
  /new                    Start a new video ad project
  /quickstart             Guided setup — answer 4 questions to create an ad
  /status [project_id]    Show project status
  /projects               List all projects
  /switch <project_id>    Switch to a different project
  /delete <project_id>    Delete a project (with confirmation)

Brand:
  /brand list             List saved brand profiles
  /brand load <name>      Load a brand profile for the session
  /brand show             Display the active brand profile

Script:
  /script show            Display latest saved script
  /script versions        List all script versions
  /script load <N>        Load a specific script version

Assets:
  /images                 List generated images for current project
  /regenerate [project_id] Regenerate scene images
  /voices                 List available TTS voices (Replicate + OpenAI)
  /audio                  List audio files for current project
  /import image <path>    Import an image into a project scene
  /import audio <path>    Import audio (voiceover or music)
  /import video <path>    Import a video clip into a project scene

Variants:
  /variants               Ask Claude to generate A/B variants of the script
  /variants list          List all variants of the current project
  /variants compare       Compare scripts across all variants side-by-side

Video:
  /preview                Show text-based storyboard of current script
  /compose                Ask Claude to compose video from current assets
  /export <platform|all>  Export video for platform (tiktok/instagram_reel/youtube/all)
  /captions <srt|vtt>     Export captions as SRT or VTT file

System:
  /system                 Check system capabilities
  /install <model>        Check model availability
  /tools                  List MCP tools
  /resources              List MCP resources
  /cache status           Show cached assets for current project
  /cache clear            Clear asset cache (force regeneration)

Session:
  /retry                  Retry the last failed tool call
  /history                Show recent conversation exchanges
  /history size           Show conversation file size and exchange count
  /history clear          Clear conversation history
  /help                   Show commands
  /quit                   Exit
```

### Script Engine Workflow

Claude follows a 15-step workflow when creating ads:
1. Understand the brief (ask questions if needed); check for active brand profile
1.5. Select an ad template — suggest 2-3 from the template library based on the brief
2. Create a project (`create_project` tool)
3. Write the script as structured JSON (scenes follow template structure if selected)
4. Self-grade using the 6-criteria rubric (hook, emotion, CTA, audience, pacing, memorability)
5. Iterate if score < 8.0/10 (up to 3 times, fixing weakest criteria)
6. Present the best version for user approval
7. Save on approval (`save_script` tool)
8. Generate scene visuals — for generic scenes (establishing shots, lifestyle), search stock video (`search_stock_video` + `use_stock_video`); for product-specific scenes, generate images (`generate_scene_image`). Run quality gate on images (`evaluate_scene_image`): CLIP similarity, safe-zone, framing, tech quality. Pass: 7.0/10, 2 retries. Stock video scenes use `video_path` in timeline (no Ken Burns).
9. Generate voiceover (`generate_voiceover` tool) — uses Replicate (minimax/speech-02-hd, premium multilingual) if available, otherwise OpenAI TTS. Word-level timestamps come from Replicate's `vaibhavs10/incredibly-fast-whisper`, falling back to OpenAI Whisper API → faster-whisper local → proportional estimation. Run quality gate (`evaluate_voiceover`): checks transcription accuracy, pacing, duration fit, scene alignment. Pass threshold: 7.5/10, up to 2 retries with adaptive text shortening
10. Generate background music (`generate_background_music` tool) — then run quality gate (`evaluate_background_music`): checks duration, tempo, loop quality, mix compatibility. Pass threshold: 7.0/10. Mood is NOT auto-classified — present to user for confirmation.
11. Run cross-asset consistency check (`evaluate_asset_consistency` tool) — checks visual coherence, pacing alignment, music-visual fit. Pass threshold: 6.5/10. On failure, regenerate only outlier assets.
12. Compose video from all assets (`compose_video` tool) — then run quality gate (`evaluate_composition`): checks duration, audio completeness/balance, resolution/framerate, subtitles. Pass threshold: 7.5/10
13. Optionally add subtitles (`add_subtitles` tool) — word-highlight or sentence mode, using real Whisper-derived word timestamps for accurate sync
14. Export for target platform (`export_video` tool) — correct resolution, codec, bitrate
15. Deliver final summary with export file paths and sizes

### Brand Profiles

Brand profiles persist across sessions at `~/.advideo/brand_profiles/`. When a brand profile is loaded, Claude uses its tone, forbidden phrases, preferred voice/style, and template preferences to guide all creative decisions. Profiles include:
- Brand name, tone, target demographics
- Forbidden phrases (Claude avoids these in scripts)
- Color palette, logo path
- Preferred/forbidden ad templates
- Preferred TTS voice (Replicate or OpenAI) and image style

### Ad Templates

8 proven ad frameworks available as MCP resources:
- **Problem-Agitate-Solve** — Hook with pain point, amplify, reveal solution
- **Before/After** — Show transformation
- **Testimonial** — Social proof format
- **Product Demo** — Feature showcase
- **Trend Hijack** — Ride a current trend
- **Countdown/Urgency** — Limited time offer
- **Storytelling** — Mini narrative arc
- **UGC Style** — Raw/authentic feel

### Asset Caching

Assets (scene images, voiceover, background music) are cached by input hash in `project.json`. When regenerating with the same parameters, the cached version is returned instantly. Imported assets are tracked with an `"imported": true` flag and are not overwritten by regeneration commands unless explicitly requested. Use `/cache status` to view and `/cache clear` to force regeneration.

### Conversation Persistence

Conversation history is saved to `projects/<id>/conversation.json` after each exchange. On startup, the client detects the most recent session and offers to resume.

### Error Recovery

- Tool failures are fed back to Claude with context so it can recover
- After 3 consecutive tool failures, Claude is instructed to ask the user for guidance
- Anthropic API errors (rate limit, overloaded) retry with exponential backoff (up to 4 retries)
- `/retry` command re-executes the last failed tool call with the same parameters
- All exceptions are caught — the CLI never crashes

### Tool Round Limit

- `MAX_TOOL_ROUNDS = 20` limits consecutive tool calls per user message
- At round 17-18, Claude receives a system warning to wrap up
- At round 20, the user sees a visible warning that the limit was reached

## Environment

Requires `ANTHROPIC_API_KEY` in a `.env` file (see `.env.example`).

Optional: Set `REPLICATE_API_TOKEN` to use Replicate API for fast image generation (Flux Schnell, ~1-2s/image, ~$0.003/image) and AI upscaling (Real-ESRGAN, ~$0.01/image). Without it, image gen falls back to local Stable Diffusion XL and upscaling uses Lanczos resampling.

Recommended: Set `REPLICATE_API_TOKEN` to enable premium multilingual voice generation via `minimax/speech-02-hd` (~$0.10/min, production-grade Arabic/Chinese/Hindi/etc). When set, Replicate becomes the default voice backend. A typical 15s ad voiceover costs ~$0.025. Recommended voices: Friendly_Person (neutral default), Wise_Woman (authoritative female), Deep_Voice_Man (authoritative male, strong Arabic), Calm_Woman (luxury/wellness), Inspirational_girl (young/social), Elegant_Man (luxury/fashion), Imposing_Manner (dramatic), Lively_Girl (upbeat). Voice settings: `emotion` (auto/neutral/happy/sad/angry/…), `pitch` (-12 to 12 semitones), `volume` (0-10), `speed` (0.5-2.0), `language_boost` (auto-derived from `language`). The same `REPLICATE_API_TOKEN` also powers `vaibhavs10/incredibly-fast-whisper` for word-level timestamps, so the whole voice pipeline runs on Replicate alone.

Optional: Set `OPENAI_API_KEY` to enable OpenAI TTS as a fallback voice backend (used when Replicate is unset, or when callers pass `voice_backend="openai"`). Cost is ~$0.015/1K chars (tts-1) or ~$0.030/1K chars (tts-1-hd). A typical 15s ad voiceover costs ~$0.003-0.005. Available voices: alloy, ash, ballad, coral, echo, fable, onyx, nova, sage, shimmer. OpenAI Whisper is also used as the fallback word-timestamp source when Replicate fast-whisper fails or isn't available. Voice backend priority: Replicate > OpenAI TTS.

Optional: Set `PEXELS_API_KEY` to enable stock video search and download from Pexels (free, 200 requests/hour). Get a key at https://www.pexels.com/api/. Stock video clips replace static Ken Burns images for establishing shots and generic scenes.

Optional: Set `CLAUDE_MODEL` to override the default Claude model (default: `claude-sonnet-4-20250514`). Set `CLAUDE_MAX_TOKENS` (default: 8096) and `CLAUDE_TEMPERATURE` (default: 1.0) to tune API behavior. Use `claude-haiku-4-5-20251001` for cheaper iteration during drafting.

**Prompt caching** is enabled by default — the system prompt uses Anthropic's `cache_control: ephemeral` so rounds 2-20 in a tool-use session pay only 10% of normal input cost for the cached system prompt. No configuration needed.

## System Requirements

- **Python 3.12+** required
- **FFmpeg** is required for video composition and export. Install with: `brew install ffmpeg` (Mac) or `sudo apt install ffmpeg` (Linux).
- **uv** for package management
- **Arabic/RTL text** uses Pillow's native HarfBuzz backend (`direction='rtl'`). Requires a dual-script font (Arial Unicode on macOS, Noto Sans on Linux) for mixed Arabic+English overlays. Bundled `fonts/NotoSansArabic-Bold.ttf` as fallback for Arabic-only text.

## Troubleshooting

- **"ANTHROPIC_API_KEY not found"** — Create a `.env` file with your key (see `.env.example`)
- **Image generation slow** — Set `REPLICATE_API_TOKEN` for fast API-based generation, or ensure GPU is available for local generation
- **"FFmpeg not found"** — Install FFmpeg: `brew install ffmpeg` (Mac) or `sudo apt install ffmpeg` (Linux)
- **Voice generation fails** — Ensure `REPLICATE_API_TOKEN` or `OPENAI_API_KEY` is set in `.env`
- **Cached assets stale** — Run `/cache clear` to force regeneration
- **Tool call failed** — Use `/retry` to re-execute the last failed tool call

## Conventions

- Python 3.12+ required
- Package management via `uv`
- Section comments use format: `# ── Section Name ─────`
- Type hints on all function signatures
- Docstrings on all tool/resource/prompt functions (used by MCP as descriptions)
- Use Annotated type hints for tool parameter descriptions
