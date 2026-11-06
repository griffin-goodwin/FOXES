"""Optional: ask FOXES questions in plain English through an AI agent.

The rest of the tutorial calls MCP tools directly. This module puts a
language model in between: ``await ask("...")`` sends your question to
the model together with the FOXES tool list, it decides which tools to
call, the calls run against the same MCP server, and the notebook shows
each call, any images it returns, and the model's written answer.

Two providers are supported, so anyone without a Gemini key can still
do Part 4:

- **Gemini** (default): needs ``GEMINI_API_KEY`` (or ``GOOGLE_API_KEY``)
  in your environment or ``foxes-reflex/.env``.
- **Claude**: needs ``ANTHROPIC_API_KEY`` instead, set the same way.
  Routed through Google ADK's LiteLLM integration
  (``google.adk.models.lite_llm.LiteLlm``), so the rest of this module
  (tool wiring, image handling, instruction prompt) is unchanged either
  way: only the model differs.

``ask()`` auto-detects which key you have set (Gemini wins if both are
present); pass ``provider="claude"`` explicitly to force one. Each
question costs a small number of tokens (roughly 10,000 for a two-tool
question), billed by whichever provider you're using.

Follow-up questions keep the conversation's context; call
``new_conversation()`` to start fresh.
"""

import logging
import os
import time
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from foxes_tutorial import (
    MCP_URL,
    WORKSHOP_FLARES,
    StatusBar,
    composite_png,
    fetch_image_url,
    show_images_row,
)
from IPython.display import Markdown, display

# ADK marks several of the APIs used here experimental and says so on
# every call; the Google auth library also logs an mTLS notice when no
# Cloud credentials exist (an API key is all this needs). Neither is
# actionable for a workshop participant.
warnings.filterwarnings("ignore", module="google")
warnings.filterwarnings("ignore", message=".*experimental.*")
logging.getLogger("google_genai").setLevel(logging.ERROR)
logging.getLogger("google.auth").setLevel(logging.ERROR)
logging.getLogger("google_adk").setLevel(logging.ERROR)

# pylint: disable=wrong-import-position
from google.adk.agents import Agent  # noqa: E402
from google.adk.runners import InMemoryRunner  # noqa: E402
from google.adk.tools.mcp_tool.mcp_session_manager import (  # noqa: E402
    StreamableHTTPConnectionParams,
)
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset  # noqa: E402
from google.genai import types  # noqa: E402

# A key in the .env at the root of the checkout works too; a key already
# in the environment wins.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")

GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.6-flash")
# A LiteLLM model string (see https://docs.litellm.ai/docs/providers/anthropic),
# not a bare Anthropic model ID; the "anthropic/" prefix is what tells
# LiteLLM which provider's API to call. Pin to whatever's current closer
# to the workshop date; this default may be stale by then.
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "anthropic/claude-sonnet-5-5")
IMAGE_TOOLS = {
    "get_flux_map_overlay",
    "get_patch_flux_heatmap",
    "get_active_region_flux_curve",
}

# get_active_region_flux_curve without cadence_seconds can choose up to
# 200 samples, each a live prediction when uncached (over an hour in
# total). If the model leaves it out, aim for about 8 samples instead.
CURVE_SAMPLES = 8
MIN_CURVE_CADENCE_SECONDS = 3600

_FLARE_LIST = "\n".join(
    f"- {ts}: {description}" for ts, description in WORKSHOP_FLARES.items()
)
INSTRUCTION = f"""\
You are a solar physics assistant in a workshop tutorial about FOXES, a
model that predicts the Sun's soft X-ray (SXR) flux from SDO/AIA EUV
images. Answer questions by calling the FOXES MCP tools; never invent
numbers that didn't come from a tool.

- To find flares in a time range, use find_flare_events, then use the
  peak_time it returns as the timestamp for other tools.
- For a prediction, use predict_with_envelope. Report the predicted and
  GOES classes and flux, and mention any warnings.
- For which region produced the flux, use get_active_region_flux. Say
  that the split by region is the model's own estimate, not a
  measurement. If it returns no regions, say so and suggest
  check_harp_availability; HARP data is only published up to the date
  that tool reports, and has gaps.
- Always pass cadence_seconds to get_active_region_flux_curve, aiming
  for about {CURVE_SAMPLES} samples over the range.
- These timestamps are cached and return instantly; any other timestamp
  runs a live download that can take minutes, so prefer these when the
  question allows:
{_FLARE_LIST}
- For an RGB composite of several AIA channels ("composite", "3
  wavelengths", "RGB"), call show_flux_composite. Its default channels are
  the standard 211/193/171 as red/green/blue; pass others if asked.
  get_flux_map_overlay shows one channel only.
- The notebook shows the user every image from one question together,
  side by side in a row, so you never need to arrange or repeat images
  or links; just make every call the question needs. Keep answers short,
  and use a markdown table when comparing several values.
- Write numbers and units as plain text, e.g. 1.51e-4 W/m^2. Never use
  LaTeX or $...$ math markup.
"""


def _parse_time(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _limit_curve_cadence(tool, args, tool_context):  # noqa: ARG001
    """Fill in a coarse cadence if the model called the curve tool
    without one (see ``CURVE_SAMPLES``)."""
    del tool_context
    if tool.name != "get_active_region_flux_curve":
        return None
    if args.get("cadence_seconds"):
        return None
    start, end = _parse_time(args.get("start")), _parse_time(args.get("end"))
    span = (end - start).total_seconds() if start and end else 0
    args["cadence_seconds"] = max(
        span / CURVE_SAMPLES, MIN_CURVE_CADENCE_SECONDS
    )
    print(
        "   (no cadence given: using "
        f"cadence_seconds={args['cadence_seconds']:.0f})"
    )
    return None


# Images from the current question, as (png_bytes, caption), shown
# together in one row when the answer arrives, in the order the tools
# were called. Each image is added when its tool's response is read:
# show_flux_composite renders before that, so it parks its picture in
# _composites (keyed by its caption) until its response comes through.
_turn_images: list[tuple[bytes, str]] = []
_composites: dict[str, tuple[bytes, str]] = {}


async def show_flux_composite(
    timestamp: str, red: int = 211, green: int = 193, blue: int = 171
) -> dict[str, str]:
    """Show an RGB composite of three SDO/AIA channels with the FOXES
    patch flux map and HARP region boxes on top.

    Args:
        timestamp: ISO-8601 time, e.g. "2024-05-10T06:54:00".
        red: AIA wavelength in Angstrom for the red channel.
        green: AIA wavelength in Angstrom for the green channel.
        blue: AIA wavelength in Angstrom for the blue channel.

    Valid wavelengths: 94, 131, 171, 193, 211, 304, 335. The image is
    shown to the user; only its caption comes back here.
    """
    png, caption = await composite_png(timestamp, red, green, blue)
    _composites[caption] = (png, f"Composite R={red} G={green} B={blue}")
    return {"status": "shown to the user", "caption": caption}


def _caption(name: str, args: dict[str, Any]) -> str:
    """A short label for one MCP image tool's picture."""
    if name == "get_flux_map_overlay":
        return f"Overlay {args.get('wavelength', 94)} A"
    if name == "get_patch_flux_heatmap":
        return "Patch flux heatmap"
    if name == "get_active_region_flux_curve":
        return f"Flux curve {args.get('start', '')} to {args.get('end', '')}"
    return name


def _auto_width(count: int) -> int:
    """Image width that keeps one question's images on one row."""
    return {1: 450, 2: 360}.get(count, 300)


def _summarize(name: str, response: dict[str, Any]) -> str:
    """One short line describing what a tool returned."""
    if name == "show_flux_composite":
        return "image" if "caption" in response else str(response)[:200]
    if response.get("isError"):
        content = response.get("content") or [{}]
        return f"error: {str(content[0].get('text', ''))[:200]}"
    structured = response.get("structuredContent") or {}
    result = structured.get("result")
    if name in IMAGE_TOOLS:
        return "image"
    if isinstance(result, list):
        return f"{len(result)} rows"
    if isinstance(result, dict) and "goes_class" in result:
        return (
            f"FOXES {result['goes_class']} / GOES "
            f"{result.get('actual_goes_class') or 'not reported'}"
        )
    if isinstance(result, dict):
        return ", ".join(f"{k}={v}" for k, v in list(result.items())[:3])
    return "done"


def _resolve_provider(provider: str | None) -> str:
    """An explicit choice, or whichever API key is set (Gemini wins if
    both are present)."""
    if provider is not None:
        return provider
    if os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
        return "gemini"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "claude"
    raise RuntimeError(
        "No API key found for either provider. Set one of these in "
        "foxes-reflex/.env (then restart the kernel), or in the "
        "environment you start Jupyter from:\n"
        "  GEMINI_API_KEY=...     (aistudio.google.com)\n"
        "  ANTHROPIC_API_KEY=...  (console.anthropic.com)"
    )


class FoxesAgent:  # pylint: disable=too-few-public-methods
    """One conversation (Gemini or Claude) wired to the FOXES MCP server."""

    def __init__(
        self, provider: str | None = None, model: str | None = None
    ) -> None:
        provider = _resolve_provider(provider)
        if provider == "gemini":
            if not (
                os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY")
            ):
                raise RuntimeError(
                    "No Gemini API key found. Set GEMINI_API_KEY in "
                    "foxes-reflex/.env (then restart the kernel), or in "
                    "the environment you start Jupyter from. No Gemini "
                    'key? Pass provider="claude" instead (needs '
                    "ANTHROPIC_API_KEY)."
                )
            agent_model: Any = model or GEMINI_MODEL
        elif provider == "claude":
            if not os.environ.get("ANTHROPIC_API_KEY"):
                raise RuntimeError(
                    "No Claude API key found. Set ANTHROPIC_API_KEY in "
                    "foxes-reflex/.env (then restart the kernel), or in "
                    "the environment you start Jupyter from. No Claude "
                    'key? Pass provider="gemini" instead (needs '
                    "GEMINI_API_KEY)."
                )
            # Imported only here: LiteLLM (pyproject's litellm) is needed
            # for Claude alone, so Gemini works without it.
            from google.adk.models.lite_llm import (  # pylint: disable=import-outside-toplevel
                LiteLlm,
            )

            agent_model = LiteLlm(model=model or CLAUDE_MODEL)
        else:
            raise ValueError(
                f'Unknown provider {provider!r}; use "gemini" or "claude".'
            )
        agent = Agent(
            model=agent_model,
            name="foxes_tutorial_agent",
            instruction=INSTRUCTION,
            tools=[
                McpToolset(
                    connection_params=StreamableHTTPConnectionParams(
                        url=MCP_URL, timeout=300
                    )
                ),
                show_flux_composite,
            ],
            before_tool_callback=_limit_curve_cadence,
        )
        self._runner = InMemoryRunner(agent=agent, app_name="foxes_tutorial")
        self._session_id: str | None = None
        self._provider = provider

    async def ask(
        self,
        question: str,
        show_images: bool = True,
        image_width: int | None | str = "auto",
    ) -> None:
        """Ask one question; show tool calls, images, and the answer.

        All images from the question are shown together in one row.
        ``image_width`` is each image's display width in pixels: "auto"
        (default) narrows them so they fit side by side, ``None`` shows
        them at full size.
        """
        if self._session_id is None:
            session = await self._runner.session_service.create_session(
                app_name="foxes_tutorial", user_id="participant"
            )
            self._session_id = session.id
        start = time.time()
        message = types.Content(role="user", parts=[types.Part(text=question)])
        bar = StatusBar(f"Asking {self._provider.capitalize()}")
        bar.start()
        bar.status("thinking")
        outcome = "failed"
        counters: dict[str, Any] = {}
        _turn_images.clear()
        _composites.clear()
        try:
            await self._run(message, bar, counters)
            outcome = "done"
        finally:
            bar.close(outcome)
        tokens, answer = counters.get("tokens", 0), counters.get("answer", "")
        print(f"({time.time() - start:.0f} s, about {tokens:,} tokens)")
        if show_images and _turn_images:
            width = (
                _auto_width(len(_turn_images))
                if image_width == "auto"
                else image_width
            )
            show_images_row(list(_turn_images), width=width)
        display(Markdown(answer))
        # Not returned: as a cell's last line, a returned string would be
        # echoed a second time as raw text, \n and ** included.
        global last_answer  # pylint: disable=global-statement
        last_answer = answer

    async def _run(
        self,
        message: types.Content,
        bar: StatusBar,
        counters: dict[str, Any],
    ) -> None:
        """Stream one turn's events: print tool calls, collect images into
        ``_turn_images``, and the token count and answer into
        ``counters``."""
        tokens = 0
        call_args: dict[str, dict[str, Any]] = {}
        async for event in self._runner.run_async(
            user_id="participant",
            session_id=self._session_id,
            new_message=message,
        ):
            for call in event.get_function_calls():
                arguments = ", ".join(
                    f"{k}={v!r}" for k, v in dict(call.args or {}).items()
                )
                print(f"-> {call.name}({arguments})")
                call_args[call.id or call.name] = dict(call.args or {})
                bar.status(f"running {call.name}")
            if event.get_function_responses():
                bar.status("thinking")
            for reply in event.get_function_responses():
                response = reply.response or {}
                summary = _summarize(reply.name, response)
                print(f"   <- {reply.name}: {summary}")
                image_url = (response.get("structuredContent") or {}).get(
                    "image_url"
                )
                if reply.name == "show_flux_composite":
                    parked = _composites.pop(response.get("caption", ""), None)
                    if parked:
                        _turn_images.append(parked)
                if image_url:
                    args = call_args.get(reply.id or reply.name, {})
                    try:
                        _turn_images.append(
                            (
                                fetch_image_url(image_url),
                                _caption(reply.name, args),
                            )
                        )
                    except ConnectionError as exc:
                        print(f"   (couldn't load image: {exc})")
            if event.usage_metadata:
                tokens += event.usage_metadata.total_token_count or 0
            if event.is_final_response() and event.content:
                counters["answer"] = "".join(
                    p.text or "" for p in event.content.parts
                )
        counters["tokens"] = tokens


_agent: FoxesAgent | None = None
last_answer = ""  # text of the most recent answer


async def ask(
    question: str,
    show_images: bool = True,
    image_width: int | None | str = "auto",
    provider: str | None = None,
) -> None:
    """Ask FOXES a question in plain English (see the module docstring).

    Images from one question are shown side by side in a row.
    ``image_width`` sets each one's width in pixels: "auto" fits them on
    one row, ``None`` shows them at full size. The answer's text is kept
    in ``foxes_agent.last_answer``.

    ``provider`` picks the model: ``"gemini"`` or ``"claude"``. Left as
    ``None`` (the default), it's whichever API key you have set
    (Gemini wins if both are present). Only takes effect when a new
    agent is created -- the first ``ask()`` in a conversation, or the
    one right after ``new_conversation()``; it's ignored on later calls
    within the same conversation, which keep reusing the agent already
    created.
    """
    global _agent  # pylint: disable=global-statement
    if _agent is None:
        _agent = FoxesAgent(provider=provider)
    await _agent.ask(
        question, show_images=show_images, image_width=image_width
    )


def new_conversation() -> None:
    """Forget earlier questions; the next ``ask`` starts fresh."""
    global _agent  # pylint: disable=global-statement
    _agent = None
