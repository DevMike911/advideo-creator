# AdVideo Creator

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![MCP](https://img.shields.io/badge/protocol-MCP-purple.svg)](https://modelcontextprotocol.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A Claude-powered CLI pipeline for creating social media video ads (5–30s), built on the [Model Context Protocol (MCP)](https://modelcontextprotocol.io/).

Claude acts as the brain — writing scripts, grading them on marketing effectiveness, and orchestrating the full production pipeline. The MCP server provides the hands — image generation, voice synthesis, stock footage, video composition, quality grading, and platform-specific export.

**One prompt in, finished video ad out.**

```
You: Create a 15 second TikTok ad for artisan coffee beans targeting young professionals

Claude: [writes script → grades 8.5/10 → generates images → voiceover → music → quality gates → composes video → exports]

✓ Exported: exports/tiktok_1080x1920.mp4 (4.2 MB)
```

---

## Features

- **AI Script Writing** — Claude writes structured ad scripts using 8 proven templates (PAS, Before/After, Testimonial, etc.), then self-grades on 6 marketing criteria and iterates until the script scores 8.0/10+
- **Multi-Backend Image Generation** — Replicate Flux Schnell (~1-2s), HuggingFace Inference API (free), or local Stable Diffusion XL fallback. Native platform resolution (1080×1920 for TikTok/Reels)
- **Voice Synthesis** — Replicate `minimax/speech-02-hd` (premium multilingual — Arabic, Chinese, Hindi, etc.) or OpenAI TTS, with automatic word-level timestamps via Replicate `vaibhavs10/incredibly-fast-whisper` (OpenAI Whisper as fallback)
- **Stock Video** — Pexels integration for real footage in establishing shots and lifestyle scenes
- **5 Quality Gates** — Every generated asset is automatically graded (images, voiceover, music, cross-asset consistency, final composition) with retry on failure
- **Video Composition** — Ken Burns effects, transitions, text overlays, audio ducking, subtitle burn-in
- **Multilingual Support** — Arabic RTL text rendering, per-language voice selection, language-aware grading with WPM targets
- **Brand Profiles** — Persistent brand identity (tone, colors, voice, templates) that guides all creative decisions
- **A/B Variants** — Generate multiple script variations for testing
- **Platform Export** — Hardware-accelerated encoding (NVENC, VideoToolbox, VAAPI) with platform-specific presets
- **Asset Import** — Bring your own images, audio, or video clips with auto-conversion
- **Cost Transparency** — Claude shows cost estimates before generating, with tiered API fallbacks

---

## Prerequisites

- **Python 3.12+**
- **[uv](https://docs.astral.sh/uv/)** package manager
- **[FFmpeg](https://ffmpeg.org/)** — required for video composition and export
  - macOS: `brew install ffmpeg`
  - Linux: `sudo apt install ffmpeg`
  - Windows: [Download from ffmpeg.org](https://ffmpeg.org/download.html)
- **Anthropic API key** — [console.anthropic.com](https://console.anthropic.com/)

---

## Installation

```bash
git clone https://github.com/UrNas/advideo-creator.git
cd advideo-creator
uv sync
```

Set up your API keys:

```bash
cp .env.example .env
```

Edit `.env` and add your keys:

```bash
# Required — powers the Claude orchestrator
ANTHROPIC_API_KEY=sk-ant-...

# Strongly recommended — powers BOTH image gen (Flux Schnell, ~$0.003/image) and
# premium multilingual voice (minimax/speech-02-hd, ~$0.10/min) + word timestamps
# (vaibhavs10/incredibly-fast-whisper). Becomes the default voice backend when set.
REPLICATE_API_TOKEN=r8_...

# Optional — OpenAI TTS (fallback voice backend) + Whisper (fallback for timestamps)
OPENAI_API_KEY=sk-...

# Optional — free cloud image generation
HF_API_TOKEN=hf_...

# Optional — stock video footage (free, 200 req/hour)
PEXELS_API_KEY=...
```

> **Minimum setup:** Only `ANTHROPIC_API_KEY` is required. Add more keys to unlock more capabilities. See `.env.example` for the full list with descriptions.

---

## Quick Start

```bash
uv run python main.py
```

You'll see:

```
==================================================
  AdVideo Creator
  Social media video ads powered by Claude
==================================================

Connected to MCP server with 45 tools and 12 resources.
Type a message to start, or /help for commands.

You: _
```

Type a natural language message and Claude handles the rest:

```
You: I want to create a 15 second TikTok ad for artisan coffee beans targeting young professionals
```

Or use the guided quickstart:

```
You: /quickstart
```

---

## How It Works

### The Pipeline

Claude follows a 15-step graded pipeline from brief to export:

```
Brief → Template → Project → Script → Grade → Iterate → Save
  → Images (Gate 1) → Voiceover (Gate 2) → Music (Gate 3)
  → Consistency (Gate 4) → Compose (Gate 5)
  → Subtitles → Export → Deliver
```

At each quality gate, assets are automatically graded. If they fail, Claude retries with targeted fixes — never drifting from the original creative direction.

### Architecture

```
┌─────────────────────────────────────────────────┐
│                  USER (CLI)                      │
│        Natural language or /commands             │
└───────────────────┬─────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────┐
│             CLAUDE (Orchestrator)                │
│  • Understands intent, writes scripts           │
│  • Grades on marketing effectiveness            │
│  • Orchestrates 15-step pipeline                │
│  • Decides which tools to call and when         │
│  Powered by: Anthropic API + Tool Use           │
└───────────────────┬─────────────────────────────┘
                    │ tool calls (MCP protocol)
                    ▼
┌─────────────────────────────────────────────────┐
│       MCP SERVER (45 tools, 12 resources)       │
└───────────────────┬─────────────────────────────┘
                    │
    ┌───────┬───────┼───────┬──────────┐
    ▼       ▼       ▼       ▼          ▼
┌───────┐┌───────┐┌───────┐┌───────┐┌────────┐
│ IMAGE ││ VOICE ││ VIDEO ││ STOCK ││GRADING │
│       ││       ││       ││       ││        │
│Replic.││Eleven ││MoviePy││Pexels ││ CLIP   │
│HF API ││Labs   ││FFmpeg ││Video  ││Whisper │
│Local  ││OpenAI ││HW acc.││API    ││librosa │
│SDXL   ││TTS    ││       ││       ││pydub   │
└───────┘└───────┘└───────┘└───────┘└────────┘
```

---

## Slash Commands

Commands starting with `/` bypass Claude and execute directly.

| Command | Description |
|---|---|
| **Project** | |
| `/new` | Start a new video ad project |
| `/quickstart` | Guided setup — answer 4 questions to create an ad |
| `/status` | Show current project status |
| `/projects` | List all projects |
| `/switch <id>` | Switch to a different project |
| `/delete <id>` | Delete a project |
| **Brand** | |
| `/brand list` | List saved brand profiles |
| `/brand load <name>` | Load a brand profile |
| `/brand show` | Display the active brand profile |
| **Script** | |
| `/script show` | Display the latest script |
| `/script versions` | List all saved script versions |
| `/script load <N>` | Load a specific script version |
| **Assets** | |
| `/images` | List generated images |
| `/regenerate [id]` | Regenerate scene images |
| `/voices` | List available TTS voices |
| `/audio` | List audio files |
| `/import image <path>` | Import an image into a scene |
| `/import audio <path>` | Import audio (voiceover or music) |
| `/import video <path>` | Import a video clip |
| **Variants** | |
| `/variants` | Generate A/B variants of the script |
| `/variants list` | List all variants |
| `/variants compare` | Compare scripts side-by-side |
| **Video** | |
| `/preview` | Text-based storyboard preview (zero cost) |
| `/compose` | Compose video from current assets |
| `/export <platform\|all>` | Export for platform (tiktok/instagram_reel/youtube/all) |
| `/captions <srt\|vtt>` | Export captions file |
| **System** | |
| `/system` | Check system capabilities (GPU, FFmpeg, HW encoders) |
| `/tools` | List all MCP tools |
| `/resources` | List all MCP resources |
| `/cache clear` | Clear asset cache |
| `/retry` | Retry the last failed tool call |
| `/help` | Show all commands |

---

## Ad Templates

8 proven ad frameworks built in:

| Template | Best For |
|---|---|
| Problem-Agitate-Solve | Products solving a clear pain point |
| Before/After | Transformation stories |
| Testimonial | Social proof |
| Product Demo | Feature showcase |
| Trend Hijack | Riding current trends |
| Countdown/Urgency | Limited time offers |
| Storytelling | Mini narrative arc |
| UGC Style | Raw/authentic feel |

---

## Quality Gates

Every generated asset is automatically graded and retried if it fails:

| Gate | What It Checks | Pass | Max Retries |
|---|---|---|---|
| Scene Image | CLIP similarity, safe-zone compliance, framing | 7.0/10 | 2 |
| Voiceover | Transcription accuracy, pacing, timing | 7.5/10 | 2 |
| Background Music | BPM, duration match, loop quality | 7.0/10 | 1 |
| Consistency | Color palette, pacing, energy across assets | 6.5/10 | selective |
| Composition | Duration, audio balance, platform specs | 7.5/10 | 1 |

---

## Platform Export

Hardware-accelerated encoding with automatic software fallback:

| Platform | Resolution | Aspect Ratio | Bitrate |
|---|---|---|---|
| TikTok | 1080×1920 | 9:16 | 8 Mbps |
| Instagram Reel | 1080×1920 | 9:16 | 8 Mbps |
| Instagram Feed | 1080×1080 | 1:1 | 8 Mbps |
| YouTube | 1920×1080 | 16:9 | 12 Mbps |

Each export generates a companion `.meta.json` with title, description, hashtags, and caption.

---

## Image Generation Backends

| Backend | Speed | Cost | Resolution | Setup |
|---|---|---|---|---|
| Replicate (Flux Schnell) | ~1-2s | ~$0.003/image | Native (1080×1920) | `REPLICATE_API_TOKEN` |
| HuggingFace Inference | ~3-5s | Free | Native (1080×1920) | `HF_API_TOKEN` |
| Local SDXL | 10s-5min | Free (GPU) | 768×1344 + upscale | Automatic fallback |

---

## Multilingual Support

Full pipeline support for non-English ads:

- **Arabic RTL rendering** — Pillow HarfBuzz backend with Noto Sans Arabic font, automatic text reshaping
- **Per-language voice defaults** — Appropriate voice selection for each language
- **Replicate multilingual TTS** — `minimax/speech-02-hd` with `language_boost` auto-derived per language (e.g. `"Arabic"`, `"Chinese"`) for natural pronunciation
- **Language-aware grading** — Per-language WPM ranges, Arabic text normalization for transcription comparison

```
You: Create a 15 second TikTok ad for a learning platform in Arabic
```

---

## Project Structure

```
advideo-creator/
├── main.py              # Entry point
├── server.py            # MCP server — 45 tools, 12 resources, 8 prompts
├── client.py            # Claude conversation loop + slash commands
├── image_engine.py      # Replicate / HuggingFace / local SDXL
├── audio_engine.py      # Replicate (minimax) / OpenAI TTS + background music
├── video_engine.py      # Video composition (MoviePy) + export (FFmpeg)
├── stock_engine.py      # Pexels Video API integration
├── brand_engine.py      # Brand profile management
├── grading_engine.py    # 5 quality gate graders
├── progress.py          # CLI progress indicators
├── utils.py             # Shared utilities
├── fonts/               # Bundled fonts (Noto Sans Arabic)
├── assets/              # Bundled assets (music)
├── pyproject.toml       # Dependencies
└── .env.example         # API key template
```

---

## MCP Server Reference

### Tools (45)

| Category | Tools |
|---|---|
| **Project** | `create_project`, `get_project_status`, `list_projects`, `delete_project`, `duplicate_project`, `save_script`, `load_script`, `cleanup_project` |
| **Variants** | `create_variant`, `list_variants`, `compare_variants` |
| **Image** | `generate_scene_image`, `generate_all_scene_images`, `upscale_image`, `list_project_images` |
| **Stock Video** | `search_stock_video`, `use_stock_video` |
| **Import** | `import_image`, `import_audio`, `import_video_clip` |
| **Voice & Audio** | `generate_voiceover`, `generate_scene_voiceover`, `list_voices`, `generate_background_music`, `list_project_audio` |
| **Video** | `compose_video`, `add_subtitles`, `add_watermark`, `export_video`, `export_captions`, `get_thumbnail` |
| **Brand** | `save_brand_profile`, `load_brand_profile`, `list_brand_profiles`, `delete_brand_profile` |
| **Templates** | `get_ad_template` |
| **Quality Gates** | `evaluate_scene_image`, `evaluate_voiceover`, `evaluate_background_music`, `evaluate_asset_consistency`, `evaluate_composition` |
| **Cache** | `get_cache_status`, `clear_project_cache` |
| **System** | `check_system`, `install_model` |

### Resources (12)

| URI | Description |
|---|---|
| `info://server` | Server version and description |
| `info://system` | Live system capabilities (GPU, models, disk) |
| `config://platforms` | Platform specs (resolution, aspect ratio, codec) |
| `config://image-styles` | Style presets (photorealistic, cartoon, flat-design, watercolor) |
| `config://transitions` | Transition types + Ken Burns styles |
| `config://grading-rubric` | Marketing effectiveness scoring rubric |
| `config://image-models` | Available image generation backends |
| `config://voices` | TTS voices with descriptions |
| `config://export-presets` | Platform export presets |
| `config://pricing` | Per-operation cost estimates |
| `config://brand-profile` | Currently loaded brand profile |
| `config://ad-templates` | 8 ad frameworks with scene structures |

### Prompts (8)

| Prompt | Description |
|---|---|
| `ad_creator_system` | Full system prompt with 15-step workflow and grading |
| `script_grader` | Grade script on 6 marketing criteria |
| `suggest_improvements` | Targeted rewrites for lowest-scoring criteria |
| `ad_script_brief` | Creative brief template |
| `scene_to_image_prompt` | Scene description to image generation prompt |
| `suggest_voice` | Recommend best voice for script tone |
| `final_review` | Quality checklist before rendering |
| `asset_grader` | Quality gate pipeline instructions |

---

## Development

### MCP Inspector

Browse and test the server without Claude:

```bash
uv run mcp dev server.py
```

### Run Server Standalone

```bash
uv run mcp run server.py
```

### Claude Desktop Integration

Add to your Claude Desktop config (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "advideo-creator": {
      "command": "uv",
      "args": ["run", "python", "server.py"],
      "cwd": "/path/to/advideo-creator"
    }
  }
}
```

---

## Troubleshooting

| Issue | Solution |
|---|---|
| `ANTHROPIC_API_KEY not found` | Create `.env` with your key (see `.env.example`) |
| Image generation slow | Set `REPLICATE_API_TOKEN` or `HF_API_TOKEN` for cloud generation |
| FFmpeg not found | Install FFmpeg (see Prerequisites) |
| Voice generation fails | Set `REPLICATE_API_TOKEN` or `OPENAI_API_KEY` in `.env` |
| Stock video unavailable | Set `PEXELS_API_KEY` (free at [pexels.com/api](https://pexels.com/api)) |
| Tool call failed | Use `/retry` to re-execute the last failed tool |
| Cached assets stale | Run `/cache clear` to force regeneration |

---

## Cost Estimates

Per ad (15s, 4 scenes):

| Configuration | Estimated Cost |
|---|---|
| Anthropic only (no images/voice) | ~$0.01 |
| + OpenAI TTS voiceover | ~$0.02 |
| + Replicate images | ~$0.03 |
| + Replicate minimax voice | ~$0.04 |
| Full pipeline (all premium) | ~$0.10–$0.15 |

Claude shows cost estimates before each generation step.

---

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Make your changes
4. Test with `uv run python main.py`
5. Submit a pull request

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

## Acknowledgments

Built with [Anthropic Claude](https://anthropic.com), [Model Context Protocol](https://modelcontextprotocol.io/), [Replicate](https://replicate.com/) (minimax/speech-02-hd, incredibly-fast-whisper, Flux Schnell), [OpenAI](https://openai.com/), [Pexels](https://pexels.com/), and [FFmpeg](https://ffmpeg.org/).
