"""AdVideo MCP Client — Claude-powered conversation loop with MCP tool routing."""

import asyncio
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import anthropic
from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from prompt_toolkit import PromptSession


# ── Constants ───────────────────────────────────────────────────────────────
load_dotenv()
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514")
CLAUDE_MAX_TOKENS = int(os.getenv("CLAUDE_MAX_TOKENS", "8096"))
CLAUDE_TEMPERATURE = float(os.getenv("CLAUDE_TEMPERATURE", "1.0"))
MAX_TOOL_ROUNDS = 20  # Safety limit for tool-use loops
MAX_RETRIES = 4       # Max retries on overloaded/rate-limit errors
RETRY_BASE_DELAY = 3  # Base delay in seconds (doubles each retry)
MAX_CONSECUTIVE_TOOL_FAILURES = 3

# ── ANSI Color Codes ───────────────────────────────────────────────────────
C_RESET = "\033[0m"
C_GRAY = "\033[90m"
C_RED = "\033[31m"
C_GREEN = "\033[32m"
C_YELLOW = "\033[33m"
C_CYAN = "\033[36m"
C_BOLD = "\033[1m"
C_DIM = "\033[2m"
C_MAGENTA = "\033[35m"


# ── MCP Tool → Claude Tool Conversion ──────────────────────────────────────
def mcp_tools_to_claude_format(mcp_tools: list) -> list[dict]:
    """Convert MCP tool definitions to Anthropic Claude tool_use format."""
    claude_tools = []
    for tool in mcp_tools:
        claude_tools.append({
            "name": tool.name,
            "description": tool.description or "",
            "input_schema": tool.inputSchema,
        })
    return claude_tools


# ── Display Helpers ─────────────────────────────────────────────────────────
def print_thinking(message: str = "Thinking...") -> None:
    """Print a thinking/loading indicator."""
    print(f"{C_GRAY}{message}{C_RESET}", flush=True)


def print_tool_call(tool_name: str) -> None:
    """Print a tool call indicator."""
    print(f"{C_YELLOW}[Calling tool: {tool_name}]{C_RESET}", flush=True)


def print_claude(text: str) -> None:
    """Print Claude's response, detecting and formatting script/grading JSON."""
    formatted = _try_format_special_output(text)
    if formatted:
        print(f"\n{C_CYAN}Claude:{C_RESET}")
        print(formatted)
    else:
        print(f"\n{C_CYAN}Claude:{C_RESET} {text}")


def print_error(text: str) -> None:
    """Print an error message."""
    print(f"{C_RED}Error: {text}{C_RESET}")


def print_result(text: str) -> None:
    """Print a formatted result."""
    print(f"{C_GREEN}{text}{C_RESET}")


def print_welcome(tool_count: int, resource_count: int) -> None:
    """Print the welcome banner."""
    print(f"""
{C_CYAN}╔══════════════════════════════════════════════════╗
║   AdVideo Creator                                ║
║   Social media video ads powered by Claude       ║
╚══════════════════════════════════════════════════╝{C_RESET}
{C_DIM}Connected: {tool_count} tools, {resource_count} resources{C_RESET}
Type a message to start, {C_BOLD}/new{C_RESET} to begin a project, or {C_BOLD}/help{C_RESET} for commands.
""")


# ── Script & Grading Display Formatting ────────────────────────────────────
def _try_format_special_output(text: str) -> str | None:
    """Detect script JSON or grading JSON in Claude's text and format it nicely.
    Returns formatted string or None if no special formatting applies."""
    # Try to extract JSON blocks from the text
    json_blocks = re.findall(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', text)

    for block in json_blocks:
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue

        # Detect script JSON (has "scenes" key)
        if "scenes" in data and isinstance(data["scenes"], list):
            formatted_script = _format_script(data)
            # Replace the JSON block in text with formatted version
            remaining = re.sub(r'```(?:json)?\s*\{[\s\S]*?\}\s*```', '', text, count=1).strip()
            parts = []
            if remaining:
                parts.append(remaining)
            parts.append(formatted_script)
            return "\n".join(parts)

        # Detect grading JSON (has "total_score" and "scores" keys)
        if "total_score" in data and "scores" in data:
            formatted_grade = _format_scorecard(data)
            remaining = re.sub(r'```(?:json)?\s*\{[\s\S]*?\}\s*```', '', text, count=1).strip()
            parts = []
            if remaining:
                parts.append(remaining)
            parts.append(formatted_grade)
            return "\n".join(parts)

    return None


def _format_script(script: dict) -> str:
    """Format a script JSON into a readable timeline view."""
    lines = []
    version = script.get("version", "?")
    platform = script.get("platform", "?")
    duration = script.get("duration_seconds", "?")
    audience = script.get("target_audience", "")
    tone = script.get("tone", "")

    lines.append(f"\n  {C_BOLD}Script v{version}{C_RESET} — {platform} | {duration}s | {tone}")
    if audience:
        lines.append(f"  {C_DIM}Audience: {audience}{C_RESET}")
    lines.append("")

    for scene in script.get("scenes", []):
        idx = scene.get("index", "?")
        start = scene.get("start_time", 0)
        end = scene.get("end_time", 0)
        scene_type = scene.get("type", "?").upper()
        voiceover = scene.get("voiceover_text", "")
        visual = scene.get("visual_description", "")
        overlay = scene.get("text_overlay")
        transition = scene.get("transition_in", "cut")

        # Format time as M:SS
        start_fmt = f"{int(start // 60)}:{start % 60:04.1f}"
        end_fmt = f"{int(end // 60)}:{end % 60:04.1f}"

        lines.append(f"  {C_YELLOW}[Scene {idx} — {start_fmt}-{end_fmt}] {scene_type}{C_RESET}")
        if voiceover:
            lines.append(f"    Voiceover: \"{voiceover}\"")
        if visual:
            lines.append(f"    {C_DIM}Visual: {visual}{C_RESET}")
        if overlay:
            lines.append(f"    {C_GREEN}Text overlay: \"{overlay}\"{C_RESET}")
        lines.append(f"    {C_DIM}Transition: {transition}{C_RESET}")
        lines.append("")

    return "\n".join(lines)


def _format_scorecard(grading: dict) -> str:
    """Format a grading JSON into a readable scorecard."""
    lines = []
    version = grading.get("version", "?")
    total = grading.get("total_score", 0)
    approved = grading.get("approved", False)
    scores = grading.get("scores", {})
    weaknesses = grading.get("weaknesses", [])

    # Status indicator
    status = f"{C_GREEN}APPROVED{C_RESET}" if approved else f"{C_RED}NEEDS WORK{C_RESET}"
    lines.append(f"\n  {C_BOLD}Script v{version} — Score: {total}/10 {status}{C_RESET}")

    # Score bar
    score_parts = []
    label_map = {
        "hook_strength": "Hook",
        "emotional_appeal": "Emotion",
        "cta_clarity": "CTA",
        "audience_targeting": "Audience",
        "pacing_flow": "Pacing",
        "memorability": "Memorable",
    }
    for key, label in label_map.items():
        if key in scores:
            s = scores[key]
            score_val = s.get("score", s) if isinstance(s, dict) else s
            color = C_GREEN if score_val >= 8 else C_YELLOW if score_val >= 6 else C_RED
            score_parts.append(f"{label}: {color}{score_val}/10{C_RESET}")

    # Two rows of scores
    if len(score_parts) >= 6:
        lines.append(f"  {score_parts[0]}  |  {score_parts[1]}  |  {score_parts[2]}")
        lines.append(f"  {score_parts[3]}  |  {score_parts[4]}  |  {score_parts[5]}")
    else:
        lines.append("  " + "  |  ".join(score_parts))

    # Detailed feedback
    for key, label in label_map.items():
        if key in scores and isinstance(scores[key], dict):
            feedback = scores[key].get("feedback", "")
            if feedback:
                score_val = scores[key].get("score", 0)
                color = C_GREEN if score_val >= 8 else C_YELLOW if score_val >= 6 else C_RED
                lines.append(f"    {color}{label} ({score_val}){C_RESET}: {feedback}")

    # Weaknesses
    if weaknesses:
        lines.append(f"\n  {C_RED}Weaknesses:{C_RESET}")
        for w in weaknesses:
            lines.append(f"    - {w}")

    lines.append("")
    return "\n".join(lines)


def _format_script_for_display(script_text: str) -> None:
    """Parse script JSON and print formatted timeline."""
    try:
        script = json.loads(script_text)
        print(_format_script(script))
    except json.JSONDecodeError:
        print(script_text)


# ── Conversation Persistence ──────────────────────────────────────────────
def _find_active_project() -> str | None:
    """Find the most recently modified project ID, if any."""
    from pathlib import Path
    projects_dir = Path("projects")
    if not projects_dir.exists():
        return None
    candidates = []
    for entry in projects_dir.iterdir():
        conv = entry / "conversation.json"
        pj = entry / "project.json"
        if pj.exists() and conv.exists():
            candidates.append((entry.name, conv.stat().st_mtime))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[1], reverse=True)
    return candidates[0][0]


_HISTORY_VERBATIM_EXCHANGES = 20  # Keep last N exchanges in full


def _trim_conversation(history: list[dict]) -> list[dict]:
    """Apply sliding window trimming to conversation history.

    Keeps the last _HISTORY_VERBATIM_EXCHANGES user/assistant pairs verbatim.
    For older exchanges, strips Claude's explanatory text and keeps only tool
    calls and their results, reducing size by ~60% for long sessions.
    """
    if not history:
        return history

    # Find exchange boundaries (each user message starts a new exchange)
    exchange_starts = [i for i, m in enumerate(history) if m.get("role") == "user"]
    if len(exchange_starts) <= _HISTORY_VERBATIM_EXCHANGES:
        return history  # Nothing to trim

    # Split: old exchanges to trim, recent to keep verbatim
    cutoff_idx = exchange_starts[-_HISTORY_VERBATIM_EXCHANGES]
    old_part = history[:cutoff_idx]
    recent_part = history[cutoff_idx:]

    # Trim old exchanges: keep user messages and tool-related content only
    trimmed = []
    for msg in old_part:
        if msg.get("role") == "user":
            trimmed.append(msg)
        elif msg.get("role") == "assistant":
            content = msg.get("content", [])
            if isinstance(content, list):
                # Keep only tool_use blocks, drop text blocks
                tool_blocks = [b for b in content if isinstance(b, dict) and b.get("type") == "tool_use"]
                if tool_blocks:
                    trimmed.append({"role": "assistant", "content": tool_blocks})
            # Drop pure-text assistant messages in old exchanges
        elif msg.get("role") == "tool":
            # Keep tool results (needed for context)
            trimmed.append(msg)

    return trimmed + recent_part


def _save_conversation(project_id: str, history: list[dict]) -> None:
    """Save conversation history to the project directory with sliding window trimming."""
    from pathlib import Path
    conv_path = Path("projects") / project_id / "conversation.json"
    conv_path.parent.mkdir(parents=True, exist_ok=True)
    trimmed = _trim_conversation(history)
    conv_path.write_text(json.dumps(trimmed, indent=2, default=str))


def _load_conversation(project_id: str) -> list[dict]:
    """Load conversation history from a project directory."""
    from pathlib import Path
    conv_path = Path("projects") / project_id / "conversation.json"
    if conv_path.exists():
        try:
            return json.loads(conv_path.read_text())
        except (json.JSONDecodeError, OSError):
            return []
    return []


# ── Slash Command Handler ──────────────────────────────────────────────────
async def handle_slash_command(
    command: str,
    session: ClientSession,
    mcp_tools: list,
    resources: list,
    prompt_session_ref: PromptSession | None = None,
    active_project_id: str | None = None,
    conversation_history: list[dict] | None = None,
) -> tuple[bool, str | None, str | None]:
    """Handle /commands. Returns (should_continue, message_for_claude, new_active_project_id).
    new_active_project_id is returned when /switch or /delete changes the active project.
    A value of None means no change; use the sentinel _CLEAR_PROJECT to unset."""
    parts = command.strip().split(None, 2)
    cmd = parts[0].lower()
    arg1 = parts[1] if len(parts) > 1 else ""
    arg2 = parts[2] if len(parts) > 2 else ""

    if cmd == "/help":
        print(f"""
{C_BOLD}Available commands:{C_RESET}

  {C_CYAN}Project:{C_RESET}
    /new                 Start a new video ad project
    /quickstart          Guided setup — answer 4 questions to create an ad
    /status [project_id] Show project status
    /projects            List all projects
    /switch <project_id> Switch to a different project
    /delete <project_id> Delete a project (with confirmation)

  {C_CYAN}Brand:{C_RESET}
    /brand list          List saved brand profiles
    /brand load <name>   Load a brand profile for the session
    /brand show          Display the active brand profile

  {C_CYAN}Script:{C_RESET}
    /script show         Display the latest script
    /script versions     List all saved script versions
    /script load <N>     Load a specific script version

  {C_CYAN}Assets:{C_RESET}
    /images              List generated images for current project
    /regenerate [id]     Regenerate scene images
    /voices              List available OpenAI TTS voices
    /audio               List audio files for current project
    /import image <path> [scene] Import an image into a project scene
    /import audio <path> [type]  Import audio (voiceover or music)
    /import video <path> [scene] Import a video clip into a project scene

  {C_CYAN}Variants:{C_RESET}
    /variants            Ask Claude to generate A/B variants of the script
    /variants list       List all variants of the current project
    /variants compare    Compare scripts across all variants side-by-side

  {C_CYAN}Video:{C_RESET}
    /preview             Show text-based storyboard of current script
    /compose             Ask Claude to compose video from current assets
    /export <platform>   Export video (tiktok/instagram_reel/youtube/all)
    /captions <srt|vtt>  Export captions as SRT or VTT file

  {C_CYAN}System:{C_RESET}
    /system              Check system capabilities
    /install <model>     Check model availability
    /tools               List all MCP tools
    /resources           List all MCP resources
    /cache status        Show cached assets for current project
    /cache clear         Clear asset cache (force regeneration)

  {C_CYAN}Autonomous Optimizer (Meta Ads):{C_RESET}
    /meta status              Show Meta Ads engine config + budget caps
    /meta insights [preset]   Pull insights (default last_7d) — diagnose winners/losers
    /meta diagnose [preset]   Classify ads + show recommendations
    /meta decisions [N]       Show last N decisions (audit trail)
    /competitors <query>      Search Meta Ad Library for competitor ads
    /competitors analyze <q>  Search + Vision-analyze + cluster competitor themes
    /optimizer status         Show optimizer state (last brief, last run)
    /optimizer run [phase]    Run one cycle (read|publish|scale, default read)
    /optimizer brief          Show the latest creative brief
    /optimizer runs           Show recent cycle runs

  {C_CYAN}Session:{C_RESET}
    /retry               Retry the last failed tool call
    /history             Show recent conversation exchanges
    /history size        Show conversation file size and exchange count
    /history clear       Clear conversation history
    /help                Show this help
    /quit                Exit

Or just type naturally to talk to Claude.""")
        return True, None, None

    if cmd == "/quit":
        print("Goodbye!")
        return False, None, None

    if cmd == "/new":
        return True, "I want to create a new video ad project. Ask me about the product, target audience, platform, and duration.", None

    if cmd == "/quickstart":
        # Guided setup flow
        try:
            print(f"\n  {C_BOLD}Quick Start — Let's create a video ad!{C_RESET}\n")
            print(f"  {C_CYAN}What product/service is this ad for?{C_RESET}")
            product = (await prompt_session_ref.prompt_async("  > ")).strip()
            if not product:
                print("  Cancelled.")
                return True, None, None
            print(f"  {C_CYAN}Target audience?{C_RESET}")
            audience = (await prompt_session_ref.prompt_async("  > ")).strip()
            if not audience:
                audience = "general audience"
            print(f"\n  Platforms: {C_DIM}tiktok, instagram_reel, instagram_feed, youtube{C_RESET}")
            print(f"  {C_CYAN}Which platform?{C_RESET} [tiktok]")
            platform = (await prompt_session_ref.prompt_async("  > ")).strip().lower()
            if not platform:
                platform = "tiktok"
            print(f"\n  Durations: {C_DIM}5, 10, 15, 30 seconds{C_RESET}")
            print(f"  {C_CYAN}Duration?{C_RESET} [15]")
            duration = (await prompt_session_ref.prompt_async("  > ")).strip()
            if not duration:
                duration = "15"
        except (EOFError, KeyboardInterrupt):
            print("\n  Cancelled.")
            return True, None, None

        msg = (
            f"Create a {duration}-second {platform} video ad for: {product}. "
            f"Target audience: {audience}. "
            f"Go through the full workflow — create the project, write a script, grade it, "
            f"and iterate until it scores 8+. Then ask me to approve before proceeding."
        )
        return True, msg, None

    if cmd == "/tools":
        print("\nAvailable MCP tools:")
        for tool in mcp_tools:
            print(f"  - {tool.name}: {tool.description}")
        return True, None, None

    if cmd == "/resources":
        print("\nAvailable MCP resources:")
        for resource in resources:
            print(f"  - {resource.uri}: {resource.name}")
        return True, None, None

    if cmd == "/status":
        if not arg1:
            result = await session.call_tool("list_projects", {})
            projects = json.loads(result.content[0].text)
            if not projects:
                print("No projects found. Use /new or ask Claude to create one!")
            else:
                for p in projects:
                    print(f"  {p['project_id']} ({p['platform']}) — stage: {p['stage']}")
        else:
            try:
                result = await session.call_tool("get_project_status", {"project_id": arg1})
                status = json.loads(result.content[0].text)
                print(f"\n  Project: {status['name']}")
                print(f"  Platform: {status['platform']} | Duration: {status['duration_seconds']}s")
                print(f"  Stage: {status['stage']}")
                print(f"  Scripts: {status['script_versions']} | Images: {status['images_count']}")
                print(f"  Audio: {status['audio_files']} | Videos: {status['video_files']}")
                print(f"  Exports: {status['exports_count']}")
            except Exception as e:
                print_error(str(e))
        return True, None, None

    if cmd == "/projects":
        result = await session.call_tool("list_projects", {})
        projects = json.loads(result.content[0].text)
        if not projects:
            print("No projects found.")
        else:
            print("\nProjects:")
            for p in projects:
                print(f"  {p['project_id']} — {p['name']} ({p['platform']}, {p['stage']})")
        return True, None, None

    if cmd == "/switch":
        if not arg1:
            print("Usage: /switch <project_id>")
            return True, None, None
        # Verify the project exists
        try:
            result = await session.call_tool("get_project_status", {"project_id": arg1})
            status = json.loads(result.content[0].text)
            print(f"  {C_GREEN}Switched to project: {arg1} ({status['platform']}, {status['duration_seconds']}s){C_RESET}")
            return True, None, arg1
        except Exception as e:
            print_error(f"Project '{arg1}' not found: {e}")
            return True, None, None

    if cmd == "/delete":
        if not arg1:
            print("Usage: /delete <project_id>")
            return True, None, None
        # Confirmation prompt
        try:
            print(f"  {C_RED}Delete project '{arg1}' and all its assets?{C_RESET}")
            confirm = (await prompt_session_ref.prompt_async(
                "  Confirm (yes/no): "
            )).strip().lower()
            if confirm not in ("yes", "y"):
                print("  Cancelled.")
                return True, None, None
        except (EOFError, KeyboardInterrupt):
            print("\n  Cancelled.")
            return True, None, None
        try:
            result = await session.call_tool("delete_project", {"project_id": arg1})
            info = json.loads(result.content[0].text)
            if "error" in info:
                print_error(info["error"])
            else:
                print(f"  {C_GREEN}Deleted project: {arg1}{C_RESET}")
                # Clear active project if it was the deleted one
                if active_project_id == arg1:
                    return True, None, "__cleared__"
        except Exception as e:
            print_error(str(e))
        return True, None, None

    if cmd == "/brand":
        subcmd = arg1.lower() if arg1 else ""

        if subcmd == "list":
            result = await session.call_tool("list_brand_profiles", {})
            profiles = json.loads(result.content[0].text)
            if not profiles:
                print("  No brand profiles saved. Ask Claude to create one, or use save_brand_profile.")
            else:
                print(f"\n  {C_BOLD}Brand Profiles:{C_RESET}\n")
                for p in profiles:
                    voice_tag = f" | voice: {p['preferred_voice']}" if p.get("preferred_voice") else ""
                    style_tag = f" | style: {p['preferred_style']}" if p.get("preferred_style") else ""
                    print(f"    {C_CYAN}{p['brand_name']}{C_RESET} — {p.get('tone', 'no tone set')}{voice_tag}{style_tag}")
            return True, None, None

        if subcmd == "load":
            brand_name = arg2
            if not brand_name:
                print("Usage: /brand load <name>")
                return True, None, None
            result = await session.call_tool("load_brand_profile", {"brand_name": brand_name})
            data = json.loads(result.content[0].text)
            if "error" in data:
                print_error(data["error"])
            else:
                print(f"  {C_GREEN}Loaded brand profile: {data['brand_name']}{C_RESET}")
                if data.get("tone"):
                    print(f"  Tone: {data['tone']}")
                if data.get("preferred_voice"):
                    print(f"  Voice: {data['preferred_voice']}")
                if data.get("preferred_style"):
                    print(f"  Style: {data['preferred_style']}")
            return True, None, None

        if subcmd == "show":
            result = await session.read_resource("config://brand-profile")
            data = json.loads(result.contents[0].text if hasattr(result, 'contents') else result[0].text)
            if data.get("status") == "no_active_brand_profile":
                print("  No brand profile loaded. Use /brand load <name> first.")
            else:
                print(f"\n  {C_BOLD}Active Brand: {data.get('brand_name', '?')}{C_RESET}\n")
                if data.get("tone"):
                    print(f"    Tone: {data['tone']}")
                if data.get("target_demographics"):
                    print(f"    Demographics: {data['target_demographics']}")
                if data.get("preferred_voice"):
                    print(f"    Preferred voice: {data['preferred_voice']}")
                if data.get("preferred_style"):
                    print(f"    Preferred style: {data['preferred_style']}")
                if data.get("color_palette"):
                    colors = " ".join(data["color_palette"])
                    print(f"    Colors: {colors}")
                if data.get("forbidden_phrases"):
                    print(f"    Forbidden: {', '.join(data['forbidden_phrases'])}")
                if data.get("preferred_templates"):
                    print(f"    Templates: {', '.join(data['preferred_templates'])}")
                if data.get("forbidden_templates"):
                    print(f"    Avoid templates: {', '.join(data['forbidden_templates'])}")
            return True, None, None

        print("Usage: /brand list | /brand load <name> | /brand show")
        return True, None, None

    if cmd == "/import":
        if not active_project_id:
            print_error("No active project. Use /new to create one first.")
            return True, None, None

        subcmd = arg1.lower() if arg1 else ""
        if subcmd not in ("image", "audio", "video"):
            print(f"Usage: /import image <path> [scene_number]\n       /import audio <path> [voiceover|music]\n       /import video <path> [scene_number]")
            return True, None, None

        # Parse remaining args: path and optional extra param
        remaining = " ".join(parts[2:]) if len(parts) > 2 else ""
        if not remaining:
            print_error(f"Please provide a file path: /import {subcmd} <path>")
            return True, None, None

        # Split path from optional trailing param — handle quoted paths
        if remaining.startswith('"'):
            end_quote = remaining.find('"', 1)
            if end_quote > 0:
                file_path = remaining[1:end_quote]
                extra = remaining[end_quote + 1:].strip()
            else:
                file_path = remaining.strip('"')
                extra = ""
        else:
            path_parts = remaining.rsplit(" ", 1)
            if len(path_parts) == 2 and (path_parts[1].isdigit() or path_parts[1] in ("voiceover", "music")):
                file_path = path_parts[0]
                extra = path_parts[1]
            else:
                file_path = remaining
                extra = ""

        # Strip shell escape backslashes (e.g. "Mobile\ Documents" → "Mobile Documents")
        # and expand ~ to home directory
        file_path = file_path.replace("\\ ", " ").replace("\\~", "~")
        file_path = os.path.expanduser(file_path)

        if subcmd == "image":
            scene_num = int(extra) if extra.isdigit() else 1
            print(f"  Importing image for scene {scene_num}...")
            result = await session.call_tool("import_image", {
                "project_id": active_project_id,
                "source_path": file_path,
                "scene_number": scene_num,
            })
            data = json.loads(result.content[0].text)
            if "error" in data:
                print_error(data["error"])
            else:
                print(f"  {C_GREEN}Image imported:{C_RESET} {data['image_path']}")
                print(f"  Resolution: {data['resolution']} | Crop: {data['crop_mode']}")
            return True, None, None

        if subcmd == "audio":
            audio_type = extra if extra in ("voiceover", "music") else "voiceover"
            print(f"  Importing {audio_type} audio...")
            result = await session.call_tool("import_audio", {
                "project_id": active_project_id,
                "source_path": file_path,
                "audio_type": audio_type,
            })
            data = json.loads(result.content[0].text)
            if "error" in data:
                print_error(data["error"])
            else:
                print(f"  {C_GREEN}Audio imported:{C_RESET} {data['audio_path']}")
                print(f"  Duration: {data['duration_seconds']}s | Type: {data['audio_type']}")
                if data.get("warning"):
                    print(f"  {C_YELLOW}Warning: {data['warning']}{C_RESET}")
            return True, None, None

        if subcmd == "video":
            scene_num = int(extra) if extra.isdigit() else 1
            print(f"  Importing video clip for scene {scene_num}...")
            result = await session.call_tool("import_video_clip", {
                "project_id": active_project_id,
                "source_path": file_path,
                "scene_number": scene_num,
            })
            data = json.loads(result.content[0].text)
            if "error" in data:
                print_error(data["error"])
            else:
                print(f"  {C_GREEN}Video clip imported:{C_RESET} {data['clip_path']}")
                print(f"  Duration: {data['duration_seconds']}s | Resolution: {data['resolution']}")
            return True, None, None

    if cmd == "/variants":
        if not active_project_id:
            print_error("No active project. Use /new to create one first.")
            return True, None, None

        subcmd = arg1.lower() if arg1 else ""

        if subcmd == "list":
            result = await session.call_tool("list_variants", {"project_id": active_project_id})
            variants = json.loads(result.content[0].text)
            if not variants:
                print("  No variants found for this project.")
                print(f"  Use /variants create or ask Claude to generate A/B variants.")
            else:
                print(f"\n  {C_BOLD}Variants of {active_project_id}:{C_RESET}")
                for v in variants:
                    label = v.get("variant_label", "?")
                    stage = v.get("stage", "init")
                    print(f"    [{label}] {v['variant_id']} — stage: {stage}")
            return True, None, None

        if subcmd == "compare":
            # Collect source + all variants for comparison
            result = await session.call_tool("list_variants", {"project_id": active_project_id})
            variants = json.loads(result.content[0].text)
            all_ids = [active_project_id] + [v["variant_id"] for v in variants]
            if len(all_ids) < 2:
                print("  Need at least 1 variant to compare. Create variants first.")
                return True, None, None

            compare_result = await session.call_tool("compare_variants", {
                "project_ids_json": json.dumps(all_ids[:5]),
            })
            data = json.loads(compare_result.content[0].text)
            if "error" in data:
                print_error(data["error"])
                return True, None, None

            print(f"\n  {C_BOLD}Variant Comparison ({data['count']} versions):{C_RESET}\n")
            for comp in data.get("comparisons", []):
                label = comp.get("variant_label", "original")
                print(f"  {C_CYAN}[{label}]{C_RESET} {comp.get('name', comp['project_id'])}")
                if "error" in comp:
                    print(f"    {comp['error']}")
                else:
                    print(f"    Tone: {comp.get('tone', '?')} | Scenes: {comp.get('scene_count', '?')}")
                    if comp.get("hook_text"):
                        hook = comp["hook_text"][:80] + ("..." if len(comp["hook_text"]) > 80 else "")
                        print(f"    Hook: \"{hook}\"")
                    if comp.get("cta_text"):
                        cta = comp["cta_text"][:80] + ("..." if len(comp["cta_text"]) > 80 else "")
                        print(f"    CTA:  \"{cta}\"")
                print()
            return True, None, None

        if not subcmd:
            # Default: ask Claude to generate variants
            return True, (
                f"Please analyze the current script for project '{active_project_id}' and generate "
                f"2-3 A/B variants. Create hook variants (different opening approaches) and CTA variants "
                f"(different calls to action). Use create_variant for each. Explain what's different in each variant."
            ), None

        print("Usage: /variants [list|compare] — or just /variants to generate A/B variants")
        return True, None, None

    if cmd == "/system":
        result = await session.call_tool("check_system", {})
        info = json.loads(result.content[0].text)
        print(f"\n  GPU: {info['gpu']}")
        if info['vram_gb']:
            print(f"  VRAM: {info['vram_gb']} GB")
        print(f"  FFmpeg: {'Yes' if info['ffmpeg'] else 'No'}")
        hw = info.get("hw_encoder", {})
        if hw:
            print(f"  Encoder: {hw.get('name', 'unknown')}")
        print(f"  Disk free: {info['disk_free_gb']} GB")
        print(f"  Python: {info['python_version']}")
        return True, None, None

    if cmd == "/install":
        if not arg1:
            print("Usage: /install <model>")
            print("Models: stable-diffusion, coqui-tts, sadtalker, musicgen")
            return True, None, None
        result = await session.call_tool("install_model", {"model_name": arg1})
        info = json.loads(result.content[0].text)
        if "error" in info:
            print_error(info["error"])
        else:
            status_icon = "Yes" if info["status"] == "installed" else "No"
            print(f"\n  Model: {info['model']}")
            print(f"  Installed: {status_icon}")
            print(f"  Size: {info['size_gb']} GB")
            if info.get("install_command"):
                print(f"  Install: {info['install_command']}")
        return True, None, None

    if cmd == "/images":
        result = await session.call_tool("list_projects", {})
        projects = json.loads(result.content[0].text)
        if not projects:
            print("No projects found.")
            return True, None, None
        latest_project = max(projects, key=lambda p: p.get("last_modified", ""))
        project_id = latest_project["project_id"]
        img_result = await session.call_tool("list_project_images", {"project_id": project_id})
        images = json.loads(img_result.content[0].text)
        if not images:
            print(f"  No images found for project {project_id}.")
        else:
            print(f"\n  {C_DIM}Project: {project_id}{C_RESET}")
            print(f"  {C_BOLD}Images:{C_RESET}\n")
            for img in images:
                print(f"    {C_GREEN}✓{C_RESET} {img['filename']} ({img['resolution']}, {img['size_kb']} KB)")
                print(f"      {C_DIM}{img['path']}{C_RESET}")
        return True, None, None

    if cmd == "/script":
        subcmd = arg1.lower() if arg1 else ""

        if subcmd == "show":
            result = await session.call_tool("list_projects", {})
            projects = json.loads(result.content[0].text)
            if not projects:
                print("No projects found.")
                return True, None, None
            latest_project = max(projects, key=lambda p: p.get("last_modified", ""))
            project_id = latest_project["project_id"]
            script_result = await session.call_tool("load_script", {"project_id": project_id})
            script_text = script_result.content[0].text if script_result.content else ""
            try:
                error_check = json.loads(script_text)
                if "error" in error_check:
                    print(f"  {error_check['error']}")
                    return True, None, None
            except json.JSONDecodeError:
                pass
            print(f"\n  {C_DIM}Project: {project_id}{C_RESET}")
            _format_script_for_display(script_text)
            return True, None, None

        if subcmd == "versions":
            result = await session.call_tool("list_projects", {})
            projects = json.loads(result.content[0].text)
            if not projects:
                print("No projects found.")
                return True, None, None
            latest_project = max(projects, key=lambda p: p.get("last_modified", ""))
            project_id = latest_project["project_id"]
            status_result = await session.call_tool("get_project_status", {"project_id": project_id})
            status = json.loads(status_result.content[0].text)
            num_versions = status.get("script_versions", 0)
            if num_versions == 0:
                print("  No script versions found.")
                return True, None, None
            print(f"\n  {C_DIM}Project: {project_id}{C_RESET}")
            print(f"  {C_BOLD}Script Versions:{C_RESET}\n")
            for v in range(1, num_versions + 1):
                script_result = await session.call_tool("load_script", {"project_id": project_id, "version": v})
                script_text = script_result.content[0].text if script_result.content else ""
                try:
                    script_data = json.loads(script_text)
                    score = script_data.get("score", "?")
                    tone = script_data.get("tone", "?")
                    num_scenes = len(script_data.get("scenes", []))
                    print(f"    v{v}: {num_scenes} scenes | tone: {tone} | score: {score}")
                except json.JSONDecodeError:
                    print(f"    v{v}: (unable to parse)")
            return True, None, None

        if subcmd == "load":
            version_str = arg2
            if not version_str:
                print("Usage: /script load <version>")
                return True, None, None
            try:
                version = int(version_str)
            except ValueError:
                print_error(f"Invalid version number: {version_str}")
                return True, None, None
            result = await session.call_tool("list_projects", {})
            projects = json.loads(result.content[0].text)
            if not projects:
                print("No projects found.")
                return True, None, None
            latest_project = max(projects, key=lambda p: p.get("last_modified", ""))
            project_id = latest_project["project_id"]
            script_result = await session.call_tool("load_script", {"project_id": project_id, "version": version})
            script_text = script_result.content[0].text if script_result.content else ""
            try:
                error_check = json.loads(script_text)
                if "error" in error_check:
                    print(f"  {error_check['error']}")
                    return True, None, None
            except json.JSONDecodeError:
                pass
            print(f"\n  {C_DIM}Project: {project_id} | Version: {version}{C_RESET}")
            _format_script_for_display(script_text)
            return True, None, None

        print("Usage: /script show | /script versions | /script load <N>")
        return True, None, None

    if cmd == "/regenerate":
        result = await session.call_tool("list_projects", {})
        projects = json.loads(result.content[0].text)
        if not projects:
            print("No projects found.")
            return True, None, None

        if arg1:
            matching = [p for p in projects if p["project_id"] == arg1]
            if not matching:
                print_error(f"Project '{arg1}' not found.")
                return True, None, None
            latest_project = matching[0]
        elif len(projects) == 1:
            latest_project = projects[0]
        else:
            print(f"\n  {C_BOLD}Select a project:{C_RESET}")
            for i, p in enumerate(projects):
                print(f"    [{i}] {p['project_id']} — {p.get('name', '?')} ({p.get('platform', '?')}, {p.get('stage', '?')})")
            try:
                pick = (await prompt_session_ref.prompt_async("\n  Project number: ")).strip()
            except (EOFError, KeyboardInterrupt):
                return True, None, None
            try:
                latest_project = projects[int(pick)]
            except (ValueError, IndexError):
                print_error(f"Invalid choice: {pick}")
                return True, None, None

        project_id = latest_project["project_id"]

        script_result = await session.call_tool("load_script", {"project_id": project_id})
        script_text = script_result.content[0].text if script_result.content else ""
        try:
            script = json.loads(script_text)
            if "error" in script:
                print(f"  {script['error']}")
                return True, None, None
        except json.JSONDecodeError:
            print_error("Could not parse the saved script.")
            return True, None, None

        scenes = script.get("scenes", [])
        if not scenes:
            print("  No scenes found in script.")
            return True, None, None

        img_result = await session.call_tool("list_project_images", {"project_id": project_id})
        images = json.loads(img_result.content[0].text)
        print(f"\n  {C_DIM}Project: {project_id}{C_RESET}")
        if images:
            print(f"  {C_BOLD}Current images:{C_RESET}")
            for img in images:
                print(f"    {C_GREEN}✓{C_RESET} {img['filename']} ({img['resolution']}, {img['size_kb']} KB)")
        else:
            print(f"  {C_DIM}No images generated yet.{C_RESET}")

        print(f"\n  {C_BOLD}Scenes:{C_RESET}")
        for scene in scenes:
            idx = scene.get("index", "?")
            scene_type = scene.get("type", "?").upper()
            visual = scene.get("visual_description", scene.get("image_prompt", ""))[:60]
            print(f"    [{idx}] {scene_type}: {visual}...")
        print(f"    [a] Regenerate ALL scenes")

        try:
            choice = (await prompt_session_ref.prompt_async(f"\n  Which scene to regenerate? ")).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return True, None, None

        if not choice:
            return True, None, None

        if choice == "a":
            scene_indices = [s.get("index", i) for i, s in enumerate(scenes)]
        else:
            try:
                scene_indices = [int(choice)]
            except ValueError:
                print_error(f"Invalid choice: {choice}")
                return True, None, None

        print(f"\n  {C_BOLD}Style:{C_RESET} photorealistic, cartoon, flat-design, watercolor")
        try:
            style = (await prompt_session_ref.prompt_async("  Style [photorealistic]: ")).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return True, None, None
        if not style:
            style = "photorealistic"

        platform = script.get("platform", latest_project.get("platform", "tiktok"))
        aspect_map = {"tiktok": "9:16", "instagram_reel": "9:16", "instagram_feed": "1:1", "youtube": "16:9"}
        aspect_ratio = aspect_map.get(platform, "9:16")

        for idx in scene_indices:
            scene = next((s for s in scenes if s.get("index") == idx), None)
            if not scene:
                print_error(f"Scene {idx} not found in script.")
                continue
            prompt = scene.get("image_prompt", scene.get("visual_description", ""))
            print(f"  {C_YELLOW}Regenerating scene {idx}...{C_RESET}", flush=True)
            try:
                gen_result = await session.call_tool("generate_scene_image", {
                    "project_id": project_id,
                    "scene_index": idx,
                    "prompt": prompt,
                    "style": style,
                    "aspect_ratio": aspect_ratio,
                })
                gen_data = json.loads(gen_result.content[0].text)
                cached_tag = f" {C_CYAN}(cached){C_RESET}" if gen_data.get("cached") else ""
                print(f"    {C_GREEN}✓{C_RESET} {gen_data['image_path']} ({gen_data['resolution']}, seed: {gen_data['seed_used']}){cached_tag}")
            except Exception as e:
                print_error(f"Failed to regenerate scene {idx}: {e}")

        return True, None, None

    if cmd == "/voices":
        result = await session.call_tool("list_voices", {})
        voices = json.loads(result.content[0].text)
        print(f"\n  {C_BOLD}Available OpenAI TTS Voices:{C_RESET}\n")
        for v in voices:
            gender_tag = f"({v['gender']})"
            print(f"    {C_CYAN}{v['voice_id']:10s}{C_RESET} {v['name']:10s} — {v['description']} {C_DIM}{gender_tag}{C_RESET}")
        return True, None, None

    if cmd == "/audio":
        result = await session.call_tool("list_projects", {})
        projects = json.loads(result.content[0].text)
        if not projects:
            print("No projects found.")
            return True, None, None
        latest_project = max(projects, key=lambda p: p.get("last_modified", ""))
        project_id = latest_project["project_id"]
        audio_result = await session.call_tool("list_project_audio", {"project_id": project_id})
        files = json.loads(audio_result.content[0].text)
        if not files:
            print(f"  No audio files found for project {project_id}.")
        else:
            print(f"\n  {C_DIM}Project: {project_id}{C_RESET}")
            print(f"  {C_BOLD}Audio Files:{C_RESET}\n")
            for f in files:
                icon = "voiceover" if f["type"] == "voiceover" else "music" if f["type"] == "music" else "audio"
                print(f"    {icon}: {f['filename']} | {f['duration_seconds']}s | {f['size_kb']} KB")
                print(f"      {C_DIM}{f['path']}{C_RESET}")
        return True, None, None

    if cmd == "/compose":
        result = await session.call_tool("list_projects", {})
        projects = json.loads(result.content[0].text)
        if not projects:
            print("No projects found. Use /new to create one first.")
            return True, None, None
        latest_project = max(projects, key=lambda p: p.get("last_modified", ""))
        project_id = latest_project["project_id"]

        compose_msg = (
            f"Please compose the video for project '{project_id}'. "
            f"Build the timeline from the approved script and generated images, "
            f"use the voiceover and background music, and compose the final video."
        )
        return True, compose_msg, None

    if cmd == "/preview":
        if not active_project_id:
            print_error("No active project. Use /new to create one first.")
            return True, None, None
        script_result = await session.call_tool("load_script", {"project_id": active_project_id})
        script_text = script_result.content[0].text if script_result.content else ""
        try:
            script = json.loads(script_text)
            if "error" in script:
                print(f"  No script saved. Create one first.")
                return True, None, None
        except json.JSONDecodeError:
            print("  No script saved. Create one first.")
            return True, None, None

        scenes = script.get("scenes", [])
        platform = script.get("platform", "?")
        total_dur = script.get("duration_seconds", sum(s.get("duration", 0) for s in scenes))
        tone = script.get("tone", "?")

        box_w = 50
        print(f"\n  {C_BOLD}Storyboard Preview{C_RESET} — {platform} | {tone}\n")

        cumulative = 0.0
        for i, scene in enumerate(scenes):
            dur = scene.get("duration", scene.get("end_time", 0) - scene.get("start_time", 0))
            start = scene.get("start_time", cumulative)
            end = scene.get("end_time", start + dur)
            scene_type = scene.get("type", "scene")
            visual = scene.get("visual_description", "")
            voiceover = scene.get("voiceover_text", "")
            overlay = scene.get("text_overlay", "")
            transition = scene.get("transition_in", "cut")

            border_top = "┌" + "─" * box_w + "┐" if i == 0 else "├" + "─" * box_w + "┤"
            print(f"  {border_top}")
            print(f"  │ {C_YELLOW}Scene {i + 1}{C_RESET} ({start:.1f}s - {end:.1f}s) — {C_CYAN}{scene_type}{C_RESET}{' ' * max(0, box_w - 28 - len(scene_type) - len(f'{start:.1f}') - len(f'{end:.1f}'))}│")
            if visual:
                vis_line = visual[:box_w - 12]
                print(f"  │ Visual: {vis_line}{' ' * max(0, box_w - 9 - len(vis_line))}│")
            if voiceover:
                vo_line = voiceover[:box_w - 12]
                print(f"  │ Voice: \"{vo_line}\"{' ' * max(0, box_w - 11 - len(vo_line))}│")
            if overlay:
                ol_text = overlay if isinstance(overlay, str) else overlay.get("text", "")
                if ol_text:
                    ol_line = ol_text[:box_w - 14]
                    print(f"  │ Overlay: \"{ol_line}\"{' ' * max(0, box_w - 13 - len(ol_line))}│")
            if i < len(scenes) - 1:
                next_tr = scenes[i + 1].get("transition_in", "cut")
                print(f"  │ Transition → {next_tr}{' ' * max(0, box_w - 15 - len(next_tr))}│")
            cumulative = end

        print(f"  └{'─' * box_w}┘")

        # Timeline bar
        bar_len = 30
        if total_dur > 0:
            filled = int(bar_len * (cumulative / total_dur))
        else:
            filled = bar_len
        bar = "█" * filled + "░" * (bar_len - filled)
        print(f"\n  Timeline: [{bar}] {cumulative:.1f}s / {total_dur}s")
        print(f"  Platform: {platform} | Scenes: {len(scenes)}")
        print()
        return True, None, None

    if cmd == "/export":
        platform = arg1.lower() if arg1 else "all"
        valid_platforms = ["tiktok", "instagram_reel", "instagram_feed", "instagram_story", "youtube", "all"]
        if platform not in valid_platforms:
            print(f"  Invalid platform: {platform}")
            print(f"  Available: {', '.join(valid_platforms)}")
            return True, None, None
        return True, (
            f"Please export the composed video for platform: {platform}. Use standard quality. "
            f"Generate a title, description, hashtags, and ready-to-paste caption for the platform."
        ), None

    if cmd == "/captions":
        if not active_project_id:
            print_error("No active project. Use /new to create one first.")
            return True, None, None
        fmt = arg1.lower() if arg1 else "srt"
        if fmt not in ("srt", "vtt"):
            print("Usage: /captions <srt|vtt>")
            return True, None, None
        result = await session.call_tool("export_captions", {
            "project_id": active_project_id,
            "format": fmt,
        })
        data = json.loads(result.content[0].text)
        if "error" in data:
            print_error(data["error"])
        else:
            print(f"  {C_GREEN}Captions exported:{C_RESET} {data['captions_path']}")
            print(f"  Format: {data['format'].upper()} | Cues: {data['num_cues']} | Style: {data['style']}")
        return True, None, None

    if cmd == "/cache":
        subcmd = arg1.lower() if arg1 else "status"

        # Find the latest project
        result = await session.call_tool("list_projects", {})
        projects = json.loads(result.content[0].text)
        if not projects:
            print("No projects found.")
            return True, None, None
        latest_project = max(projects, key=lambda p: p.get("last_modified", ""))
        project_id = latest_project["project_id"]

        if subcmd == "clear":
            clear_result = await session.call_tool("clear_project_cache", {"project_id": project_id})
            data = json.loads(clear_result.content[0].text)
            print(f"  Cleared {data['cleared']} cached asset(s) for project {project_id}.")
            return True, None, None

        # Default: status
        cache_result = await session.call_tool("get_cache_status", {"project_id": project_id})
        data = json.loads(cache_result.content[0].text)
        assets = data.get("cached_assets", [])
        if not assets:
            print(f"  No cached assets for project {project_id}.")
        else:
            print(f"\n  {C_DIM}Project: {project_id}{C_RESET}")
            print(f"  {C_BOLD}Cached Assets:{C_RESET}\n")
            for a in assets:
                icon = f"{C_GREEN}✓{C_RESET}" if a["cached"] else f"{C_RED}✗{C_RESET}"
                print(f"    {icon} {a['asset']}")
                if a.get("path"):
                    print(f"      {C_DIM}{a['path']}{C_RESET}")
        return True, None, None

    if cmd == "/history":
        subcmd = arg1.lower() if arg1 else ""

        if subcmd == "size":
            if active_project_id:
                conv_path = Path("projects") / active_project_id / "conversation.json"
                if conv_path.exists():
                    size_bytes = conv_path.stat().st_size
                    if size_bytes > 1024 * 1024:
                        size_str = f"{size_bytes / 1024 / 1024:.1f} MB"
                    elif size_bytes > 1024:
                        size_str = f"{size_bytes / 1024:.1f} KB"
                    else:
                        size_str = f"{size_bytes} B"
                    num_exchanges = len([m for m in conversation_history if m.get("role") == "user"])
                    total_msgs = len(conversation_history)
                    print(f"  File: {conv_path}")
                    print(f"  Size: {size_str} | {num_exchanges} exchanges | {total_msgs} messages")
                else:
                    print("  No conversation history file yet.")
            else:
                print("  No active project.")
            return True, None, None

        if subcmd == "clear":
            if active_project_id:
                _save_conversation(active_project_id, [])
                print(f"  Cleared conversation history for project {active_project_id}.")
            else:
                print("  No active project to clear history for.")
            return True, None, None

        # Show recent exchanges
        if conversation_history:
            # Show last 10 user messages and their responses
            user_msgs = [(i, m) for i, m in enumerate(conversation_history) if m.get("role") == "user" and isinstance(m.get("content"), str)]
            recent = user_msgs[-10:]
            if not recent:
                print("  No conversation history yet.")
            else:
                print(f"\n  {C_BOLD}Recent Conversation:{C_RESET}\n")
                for idx, (i, msg) in enumerate(recent):
                    content = msg["content"]
                    if len(content) > 100:
                        content = content[:100] + "..."
                    print(f"    {C_DIM}[{idx + 1}]{C_RESET} You: {content}")
                    # Find the next assistant message
                    if i + 1 < len(conversation_history) and conversation_history[i + 1].get("role") == "assistant":
                        assistant_content = conversation_history[i + 1].get("content", [])
                        if isinstance(assistant_content, list):
                            for block in assistant_content:
                                if isinstance(block, dict) and block.get("type") == "text":
                                    text = block["text"]
                                    if len(text) > 100:
                                        text = text[:100] + "..."
                                    print(f"         {C_CYAN}Claude: {text}{C_RESET}")
                                    break
        else:
            print("  No conversation history yet.")
        return True, None, None

    if cmd == "/meta":
        sub = arg1.lower() if arg1 else "status"
        if sub == "status":
            r = await session.call_tool("meta_status", {})
            data = json.loads(r.content[0].text)
            print(f"\n  {C_BOLD}Meta Ads Engine{C_RESET}")
            for k, v in data.items():
                print(f"    {k}: {v}")
            return True, None, None
        if sub == "insights":
            preset = arg2 or "last_7d"
            r = await session.call_tool("meta_fetch_insights", {"date_preset": preset, "time_increment": "all_days"})
            data = json.loads(r.content[0].text)
            if "error" in data:
                print_error(data["error"])
                return True, None, None
            print(f"\n  {C_BOLD}{data['count']} ad rows ({preset}):{C_RESET}\n")
            for row in data.get("rows", [])[:25]:
                k = row["kpis"]
                print(f"    {C_CYAN}{row.get('ad_name', row['ad_id'])[:40]:<40}{C_RESET} "
                      f"spend=${k['spend']:.2f} ROAS={k['roas']:.2f} CPA=${k['cpa']:.2f} "
                      f"hook={k['hook_rate']*100:.1f}% freq={k['frequency']:.2f}")
            return True, None, None
        if sub == "diagnose":
            preset = arg2 or "last_7d"
            r = await session.call_tool("meta_diagnose_ads", {"date_preset": preset})
            data = json.loads(r.content[0].text)
            if "error" in data:
                print_error(data["error"])
                return True, None, None
            print(f"\n  {C_BOLD}Diagnoses:{C_RESET}\n")
            for d in data.get("diagnoses", []):
                color = {"winner": C_GREEN, "loser": C_RED, "fatigued": C_YELLOW}.get(d["classification"], C_DIM)
                print(f"    {color}[{d['classification']:>9}]{C_RESET} {d.get('ad_name', d['ad_id'])[:50]} (conf={d['confidence']:.2f})")
                for reason in d.get("reasons", []):
                    print(f"        {C_DIM}{reason}{C_RESET}")
            print(f"\n  {C_BOLD}Recommendations:{C_RESET}\n")
            for rec in data.get("recommendations", []):
                print(f"    {C_CYAN}{rec['action']:>15}{C_RESET} → {rec['target']} ({rec['reason']})")
            return True, None, None
        if sub == "decisions":
            limit = int(arg2) if arg2.isdigit() else 30
            r = await session.call_tool("meta_decisions_log", {"limit": limit})
            decisions = json.loads(r.content[0].text)
            if not decisions:
                print("  No decisions logged yet.")
                return True, None, None
            print(f"\n  {C_BOLD}Last {len(decisions)} decisions:{C_RESET}\n")
            for d in decisions[-limit:]:
                marker = f"{C_GREEN}✓{C_RESET}" if d.get("executed") else f"{C_DIM}·{C_RESET}"
                dry = " [DRY]" if d.get("dry_run") else ""
                print(f"    {marker} {d.get('action'):<10} {d.get('target', '')[:30]:<30} {d.get('reason', '')[:60]}{dry}")
            return True, None, None
        print(f"Unknown /meta subcommand: {sub}")
        return True, None, None

    if cmd == "/competitors":
        sub_or_query = arg1
        if not sub_or_query:
            print("Usage: /competitors <search query>  or  /competitors analyze <search query>")
            return True, None, None
        if sub_or_query.lower() == "analyze":
            if not arg2:
                print("Usage: /competitors analyze <search query>")
                return True, None, None
            r = await session.call_tool("competitor_analyze", {"search_terms": arg2, "limit": 15})
            data = json.loads(r.content[0].text)
            if "error" in data:
                print_error(data["error"])
                return True, None, None
            print(f"\n  {C_BOLD}Analyzed {data['ads_analyzed']}/{data['ads_seen']} competitor ads{C_RESET}\n")
            themes = data.get("themes", {})
            print(f"  {C_CYAN}Top hooks:{C_RESET}      {themes.get('hooks')}")
            print(f"  {C_CYAN}Top formats:{C_RESET}    {themes.get('formats')}")
            print(f"  {C_CYAN}Palette words:{C_RESET}  {themes.get('palette_words')}")
            print(f"  {C_CYAN}Top CTAs:{C_RESET}       {themes.get('ctas')}")
            return True, None, None
        # Plain search
        query = (arg1 + " " + arg2).strip()
        r = await session.call_tool("competitor_search", {"search_terms": query, "limit": 25})
        ads = json.loads(r.content[0].text)
        if isinstance(ads, dict) and "error" in ads:
            print_error(ads["error"])
            return True, None, None
        print(f"\n  {C_BOLD}{len(ads)} competitor ads for '{query}':{C_RESET}\n")
        for ad in ads[:15]:
            text = (ad.get("creative_text") or "").replace("\n", " ")[:80]
            print(f"    {C_CYAN}{ad.get('page_name', '?')[:25]:<25}{C_RESET} {text}")
        return True, None, None

    if cmd == "/optimizer":
        sub = arg1.lower() if arg1 else "status"
        if sub == "status":
            r = await session.read_resource("info://optimizer")
            content = r.contents[0].text if r.contents else "{}"
            data = json.loads(content)
            print(f"\n  {C_BOLD}Optimizer Status{C_RESET}\n")
            print(f"  Meta available: {data['meta'].get('available')}")
            print(f"  Meta can write: {data['meta'].get('can_write')}")
            print(f"  Dry run:        {data['meta'].get('dry_run')}")
            print(f"  Daily cap:      ${data['meta'].get('daily_budget_cap_usd', 0):.2f}")
            print(f"  Competitors:    {data.get('competitor_engine_available')}")
            print(f"  Vision:         {data.get('vision_available')}")
            last_run = data.get("last_run")
            if last_run:
                print(f"\n  Last run: phase={last_run.get('phase')} executed={last_run.get('n_executed')} blocked={last_run.get('n_blocked')} errors={last_run.get('n_errors')}")
            brief = data.get("last_brief")
            if brief:
                print(f"\n  Latest brief: hook={brief.get('hook_directive')} format={brief.get('format_directive')}")
            return True, None, None
        if sub == "run":
            phase = arg2.lower() if arg2 else "read"
            if phase not in ("read", "publish", "scale"):
                print(f"Invalid phase '{phase}'. Use read, publish, or scale.")
                return True, None, None
            print(f"  {C_DIM}Running optimizer cycle (phase={phase})...{C_RESET}")
            r = await session.call_tool("optimizer_run_cycle", {"phase": phase})
            data = json.loads(r.content[0].text)
            print(f"\n  {C_BOLD}{data.get('summary', '')}{C_RESET}")
            if data.get("decisions_executed"):
                print(f"\n  {C_GREEN}Executed:{C_RESET}")
                for d in data["decisions_executed"]:
                    print(f"    • {d['action']} {d['target']} — {d['reason']}")
            if data.get("decisions_blocked"):
                print(f"\n  {C_DIM}Blocked:{C_RESET}")
                for d in data["decisions_blocked"]:
                    print(f"    · {d['action']} {d['target']} — {d.get('blocked_by', d.get('reason'))}")
            if data.get("errors"):
                for e in data["errors"]:
                    print_error(e)
            return True, None, None
        if sub == "brief":
            r = await session.call_tool("optimizer_next_brief", {})
            data = json.loads(r.content[0].text)
            if "error" in data:
                print_error(data["error"])
                return True, None, None
            print(f"\n  {C_BOLD}Next Creative Brief{C_RESET}\n")
            for k in ("objective", "target_metric", "hook_directive", "format_directive", "tone_directive", "cta_directive", "notes"):
                print(f"    {C_CYAN}{k:<20}{C_RESET} {data.get(k)}")
            if data.get("must_avoid"):
                print(f"    {C_CYAN}{'must_avoid':<20}{C_RESET} {', '.join(data['must_avoid'])}")
            if data.get("inspired_by_winners"):
                print(f"    {C_CYAN}{'from winners':<20}{C_RESET} {', '.join(data['inspired_by_winners'][:5])}")
            return True, None, None
        if sub == "runs":
            r = await session.call_tool("optimizer_runs_log", {"limit": 20})
            runs = json.loads(r.content[0].text)
            if not runs:
                print("  No runs yet.")
                return True, None, None
            print(f"\n  {C_BOLD}Last {len(runs)} cycle runs:{C_RESET}\n")
            for run in runs:
                from datetime import datetime as _dt
                ts = _dt.fromtimestamp(run.get("started_at", 0)).strftime("%Y-%m-%d %H:%M")
                print(f"    {C_DIM}{ts}{C_RESET} phase={run.get('phase'):<8} "
                      f"diag={run.get('n_diagnoses', 0):>3} "
                      f"exec={run.get('n_executed', 0):>2} "
                      f"block={run.get('n_blocked', 0):>2} "
                      f"err={run.get('n_errors', 0):>2}")
            return True, None, None
        print(f"Unknown /optimizer subcommand: {sub}")
        return True, None, None

    print(f"Unknown command: {cmd}. Type /help for available commands.")
    return True, None, None


# ── Claude Conversation Loop ───────────────────────────────────────────────
async def _refresh_system_prompt(
    session: ClientSession,
    platform: str = "tiktok",
    duration: str = "15",
) -> str:
    """Re-fetch the ad_creator_system prompt with actual project parameters."""
    prompt_result = await session.get_prompt(
        "ad_creator_system",
        arguments={"platform": platform, "duration": duration},
    )
    return prompt_result.messages[0].content.text


async def chat_with_claude(
    user_message: str,
    conversation_history: list[dict],
    system_prompt: str,
    claude_tools: list[dict],
    client: anthropic.Anthropic,
    mcp_session: ClientSession,
    active_project_id: str | None = None,
    last_failed_tool: dict | None = None,
) -> tuple[list[dict], str, dict | None]:
    """Send a message to Claude and handle tool use loops.
    Returns (updated history, possibly updated system_prompt, last_failed_tool_info)."""
    conversation_history.append({"role": "user", "content": user_message})

    rounds = 0
    consecutive_failures = 0

    while rounds < MAX_TOOL_ROUNDS:
        rounds += 1
        print_thinking()

        response = None
        for attempt in range(MAX_RETRIES + 1):
            try:
                response = client.messages.create(
                    model=CLAUDE_MODEL,
                    max_tokens=CLAUDE_MAX_TOKENS,
                    temperature=CLAUDE_TEMPERATURE,
                    system=[{
                        "type": "text",
                        "text": system_prompt,
                        "cache_control": {"type": "ephemeral"},
                    }],
                    tools=claude_tools,
                    messages=conversation_history,
                )
                break  # Success
            except anthropic.AuthenticationError:
                print_error("Invalid ANTHROPIC_API_KEY. Check your .env file.")
                conversation_history.pop()
                return conversation_history, system_prompt, last_failed_tool
            except anthropic.BadRequestError as e:
                print_error(f"API request error: {e.message}")
                conversation_history.pop()
                return conversation_history, system_prompt, last_failed_tool
            except (anthropic.RateLimitError, anthropic.InternalServerError) as e:
                if attempt < MAX_RETRIES:
                    delay = RETRY_BASE_DELAY * (2 ** attempt)
                    print(f"{C_YELLOW}  API overloaded — retrying in {delay}s (attempt {attempt + 1}/{MAX_RETRIES})...{C_RESET}", flush=True)
                    time.sleep(delay)
                else:
                    print_error(f"API still overloaded after {MAX_RETRIES} retries. Try again later.")
                    conversation_history.pop()
                    return conversation_history, system_prompt, last_failed_tool
            except anthropic.APIError as e:
                if "overloaded" in str(e).lower() or "529" in str(e):
                    if attempt < MAX_RETRIES:
                        delay = RETRY_BASE_DELAY * (2 ** attempt)
                        print(f"{C_YELLOW}  API overloaded — retrying in {delay}s (attempt {attempt + 1}/{MAX_RETRIES})...{C_RESET}", flush=True)
                        time.sleep(delay)
                    else:
                        print_error(f"API still overloaded after {MAX_RETRIES} retries. Try again later.")
                        conversation_history.pop()
                        return conversation_history, system_prompt, last_failed_tool
                else:
                    print_error(f"API error: {e}")
                    conversation_history.pop()
                    return conversation_history, system_prompt, last_failed_tool

        if response is None:
            print_error("Failed to get a response from Claude.")
            conversation_history.pop()
            return conversation_history, system_prompt, last_failed_tool

        # Build assistant message content
        assistant_content = []
        has_tool_use = False

        for block in response.content:
            if block.type == "text":
                print_claude(block.text)
                assistant_content.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                has_tool_use = True
                assistant_content.append({
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                })

        conversation_history.append({"role": "assistant", "content": assistant_content})

        if not has_tool_use or response.stop_reason == "end_turn":
            break

        # Execute tool calls and collect results
        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                print_tool_call(block.name)
                try:
                    result = await mcp_session.call_tool(block.name, block.input)
                    result_text = result.content[0].text if result.content else ""
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": result_text,
                    })
                    consecutive_failures = 0

                    # Detect project_id and refresh system prompt on create_project
                    try:
                        result_data = json.loads(result_text)
                        if isinstance(result_data, dict) and "project_id" in result_data:
                            active_project_id = result_data["project_id"]
                            # Refresh system prompt with actual project parameters
                            if block.name == "create_project":
                                new_platform = block.input.get("platform", "tiktok")
                                new_duration = str(block.input.get("duration_seconds", 15))
                                system_prompt = await _refresh_system_prompt(
                                    mcp_session, new_platform, new_duration,
                                )
                    except (json.JSONDecodeError, TypeError):
                        pass

                except Exception as e:
                    consecutive_failures += 1
                    last_failed_tool = {"name": block.name, "input": block.input}
                    error_msg = f"Error calling {block.name}: {str(e)}"

                    if consecutive_failures >= MAX_CONSECUTIVE_TOOL_FAILURES:
                        error_msg += f"\n\nWARNING: {consecutive_failures} consecutive tool failures. Please ask the user what to do or try a different approach."

                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": error_msg,
                        "is_error": True,
                    })
                    print_error(f"Tool {block.name} failed: {e}")

        # Inject approaching-limit warning so Claude can wrap up gracefully
        if rounds == MAX_TOOL_ROUNDS - 3:
            tool_results.append({
                "type": "text",
                "text": (
                    "[SYSTEM] You have approximately 3 tool calls remaining before the tool round "
                    "limit is reached. Prioritize completing your current task or summarize progress "
                    "so far for the user."
                ),
            })
        elif rounds == MAX_TOOL_ROUNDS - 2:
            tool_results.append({
                "type": "text",
                "text": (
                    "[SYSTEM] You have approximately 2 tool calls remaining. Wrap up now — "
                    "complete the most critical step or provide a summary of what was done "
                    "and what remains."
                ),
            })

        conversation_history.append({"role": "user", "content": tool_results})

    # Warn user if tool round limit was reached
    if rounds >= MAX_TOOL_ROUNDS:
        print(f"\n{C_YELLOW}⚠ Tool round limit reached ({MAX_TOOL_ROUNDS} rounds). "
              f"Claude may not have finished all steps. You can continue the conversation "
              f"to complete remaining work.{C_RESET}")

    # Auto-save conversation after each exchange
    if active_project_id:
        try:
            _save_conversation(active_project_id, conversation_history)
        except Exception:
            pass  # Non-critical

    return conversation_history, system_prompt, last_failed_tool


# ── Main Client ─────────────────────────────────────────────────────────────
async def run_client() -> None:
    """Connect to MCP server and run the Claude-powered conversation loop."""
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print_error("ANTHROPIC_API_KEY not found. Create a .env file with your key.")
        print("  See .env.example for the format.")
        sys.exit(1)

    # Initialize Anthropic client
    claude_client = anthropic.Anthropic(api_key=api_key)

    # Connect to MCP server
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["server.py"],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # ── Discover MCP capabilities ─────────────────────────────
            tools_result = await session.list_tools()
            mcp_tools = tools_result.tools
            claude_tools = mcp_tools_to_claude_format(mcp_tools)

            resources_result = await session.list_resources()
            resources = resources_result.resources

            # ── Read resources for context ────────────────────────────
            rubric_result = await session.read_resource("config://grading-rubric")
            platforms_result = await session.read_resource("config://platforms")

            # ── Get system prompt from MCP ────────────────────────────
            prompt_result = await session.get_prompt(
                "ad_creator_system",
                arguments={"platform": "tiktok", "duration": "15"},
            )
            system_prompt = prompt_result.messages[0].content.text

            # ── Conversation state ────────────────────────────────────
            conversation_history: list[dict] = []
            active_project_id: str | None = None
            last_failed_tool: dict | None = None

            # ── Welcome message ───────────────────────────────────────
            print_welcome(len(mcp_tools), len(resources))

            # ── Check for previous session ────────────────────────────
            prev_project = _find_active_project()
            if prev_project:
                prompt_session_tmp = PromptSession()
                try:
                    print(f"{C_DIM}Found previous session for project '{prev_project}'.{C_RESET}")
                    resume = (await prompt_session_tmp.prompt_async(
                        "Resume? (y/n) "
                    )).strip().lower()
                    if resume in ("y", "yes"):
                        conversation_history = _load_conversation(prev_project)
                        active_project_id = prev_project
                        # Refresh system prompt with actual project parameters
                        try:
                            proj_json = json.loads(
                                (Path("projects") / prev_project / "project.json").read_text()
                            )
                            system_prompt = await _refresh_system_prompt(
                                session,
                                proj_json.get("platform", "tiktok"),
                                str(proj_json.get("duration_seconds", 15)),
                            )
                        except Exception:
                            pass  # Keep default prompt if project.json unreadable
                        print(f"  {C_GREEN}Resumed session for {prev_project} ({len(conversation_history)} messages){C_RESET}\n")
                except (EOFError, KeyboardInterrupt):
                    pass

            # ── Interactive loop ──────────────────────────────────────
            prompt_session = PromptSession()

            while True:
                # Show active project in prompt
                if active_project_id:
                    prompt_text = f"[{active_project_id}] You: "
                else:
                    prompt_text = "You: "

                try:
                    user_input = (await prompt_session.prompt_async(prompt_text)).strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nGoodbye!")
                    break

                if not user_input:
                    continue

                # Handle /retry before other slash commands
                if user_input.strip().lower() == "/retry":
                    if not last_failed_tool:
                        print("  No failed operation to retry.")
                        continue
                    tool_name = last_failed_tool["name"]
                    tool_input = last_failed_tool["input"]
                    print(f"  {C_YELLOW}Retrying: {tool_name}...{C_RESET}", flush=True)
                    try:
                        result = await session.call_tool(tool_name, tool_input)
                        result_text = result.content[0].text if result.content else ""
                        print(f"  {C_GREEN}Retry succeeded:{C_RESET}")
                        try:
                            print(f"  {json.dumps(json.loads(result_text), indent=2)}")
                        except json.JSONDecodeError:
                            print(f"  {result_text}")
                        last_failed_tool = None
                    except Exception as e:
                        print_error(f"Retry failed: {e}")
                    continue

                # Handle slash commands
                if user_input.startswith("/"):
                    should_continue, claude_message, new_project_id = await handle_slash_command(
                        user_input, session, mcp_tools, resources, prompt_session,
                        active_project_id, conversation_history,
                    )
                    if not should_continue:
                        break
                    # Update active project if /switch or /delete changed it
                    if new_project_id == "__cleared__":
                        active_project_id = None
                    elif new_project_id is not None:
                        active_project_id = new_project_id
                        # Refresh system prompt for the switched project
                        try:
                            proj_json = json.loads(
                                (Path("projects") / new_project_id / "project.json").read_text()
                            )
                            system_prompt = await _refresh_system_prompt(
                                session,
                                proj_json.get("platform", "tiktok"),
                                str(proj_json.get("duration_seconds", 15)),
                            )
                        except Exception:
                            pass
                    if claude_message:
                        conversation_history, system_prompt, last_failed_tool = await chat_with_claude(
                            claude_message,
                            conversation_history,
                            system_prompt,
                            claude_tools,
                            claude_client,
                            session,
                            active_project_id,
                            last_failed_tool,
                        )
                        if not active_project_id:
                            active_project_id = _detect_project_id(conversation_history)
                    continue

                # Send to Claude
                conversation_history, system_prompt, last_failed_tool = await chat_with_claude(
                    user_input,
                    conversation_history,
                    system_prompt,
                    claude_tools,
                    claude_client,
                    session,
                    active_project_id,
                    last_failed_tool,
                )
                if not active_project_id:
                    active_project_id = _detect_project_id(conversation_history)


def _detect_project_id(history: list[dict]) -> str | None:
    """Try to detect the active project ID from tool results in conversation history."""
    for msg in reversed(history):
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and block.get("type") == "tool_result":
                    try:
                        data = json.loads(block.get("content", ""))
                        if isinstance(data, dict) and "project_id" in data:
                            return data["project_id"]
                    except (json.JSONDecodeError, TypeError):
                        continue
    return None


def main() -> None:
    """Entry point."""
    asyncio.run(run_client())


if __name__ == "__main__":
    main()
