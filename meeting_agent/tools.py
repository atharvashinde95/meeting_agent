from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState, InjectedStore
from langgraph.types import Command
from langgraph.config import get_stream_writer
from langchain_core.runnables import RunnableConfig
from typing import Annotated, Any
from llm import get_llm

llm = get_llm()


# ── Tool 1: Analyze Meeting ───────────────────────────────────────
@tool
def analyze_meeting(
    transcript: str,
    state: Annotated[dict, InjectedState],
    config: RunnableConfig,
) -> str:
    """Analyze the meeting transcript and extract summary, action items,
    decisions, and key discussion points.

    Args:
        transcript: The raw meeting transcript text to analyze.
    """
    # runtime.state — skip if already processed this session
    if state.get("processed"):
        return "Transcript already analyzed in this session."

    # runtime.context
    ctx     = config.get("configurable", {})
    team    = ctx.get("team", "General")
    project = ctx.get("project", "Unknown")

    if len(transcript.strip()) < 50:
        return "Transcript too short to analyze."

    # runtime.stream_writer
    writer = get_stream_writer()
    writer(f"🔍 Analyzing transcript for {team} / {project}...\n")

    prompt = f"""Analyze this meeting transcript for team {team}, project {project}:

{transcript}

Return ONLY a valid JSON object with these exact keys:
- summary: one paragraph summary
- action_items: list of action item strings
- decisions: list of decisions made
- discussion_points: list of key discussion points

Return JSON only. No explanation. No markdown."""

    response = llm.invoke(prompt)
    writer("✅ Analysis complete.\n")
    return response.content


# ── Tool 2: Assign Owners ─────────────────────────────────────────
@tool
def assign_owners(
    action_items: str,
    config: RunnableConfig,
) -> str:
    """Assign owners and priority to each action item based on names
    and context mentioned in the meeting.

    Args:
        action_items: JSON list of action items extracted from the transcript.
    """
    # runtime.context
    ctx  = config.get("configurable", {})
    team = ctx.get("team", "General")

    if not action_items.strip():
        return "No action items provided."

    prompt = f"""Assign owners to these action items from team {team}:

{action_items}

Return ONLY a valid JSON list. Each item must have:
{{"task": "...", "owner": "...", "priority": "high/medium/low"}}

JSON only. No explanation. No markdown."""

    return llm.invoke(prompt).content


# ── Tool 3: Persist Results ───────────────────────────────────────
@tool
def persist_results(
    final_summary: str,
    store: Annotated[Any, InjectedStore],
    config: RunnableConfig,
) -> Command:
    """Save the complete meeting analysis to persistent long-term memory.
    Always call this as the final step after assign_owners.

    Args:
        final_summary: The complete analysis string to persist.
    """
    # runtime.context
    ctx       = config.get("configurable", {})
    project   = ctx.get("project", "general")
    thread_id = ctx.get("thread_id", "default")

    # runtime.store — persist across sessions
    namespace = ("meetings", project)
    store.put(
        namespace,
        thread_id,
        {
            "analysis": final_summary,
            "project":  project,
            "thread":   thread_id,
        },
    )

    # Command — signals state update back to graph.
    # LangGraph automatically handles wrapping this in a ToolMessage.
    # You do NOT manually create ToolMessage or access tool_call_id here.
    return Command(update={
        "processed": True,
        "stored":    True,
    })


tools = [analyze_meeting, assign_owners, persist_results]
