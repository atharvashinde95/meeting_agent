from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState, InjectedStore
from langgraph.types import Command
from langgraph.config import get_stream_writer
from langchain_core.runnables import RunnableConfig
from typing import Annotated, Any
from llm import get_llm

llm = get_llm()


# ── Tool 1 ───────────────────────────────────────────────────────
@tool(handle_tool_error=True)
def analyze_meeting(
    transcript: str,
    state: Annotated[dict, InjectedState],
    config: RunnableConfig,
) -> str:
    """
    Analyze a meeting transcript and extract summary, action items,
    decisions, and key discussion points.

    Args:
        transcript: The raw meeting transcript text to analyze.
    """

    # runtime.state — skip if already processed this session
    if state.get("processed"):
        return "Transcript already analyzed in this session. Skipping."

    # runtime.context — read immutable config passed at invocation
    ctx     = config.get("configurable", {})
    team    = ctx.get("team", "General")
    project = ctx.get("project", "Unknown")

    # handle_tool_error=True catches this exception and passes it
    # back to the agent as an observation instead of crashing
    if len(transcript.strip()) < 50:
        raise ValueError(
            "Transcript too short to analyze. Please provide a complete meeting transcript."
        )

    # runtime.stream_writer — push live progress during tool execution
    writer = get_stream_writer()
    writer(f"🔍 Analyzing transcript for {team} team on {project}...\n")

    prompt = f"""Analyze this meeting transcript for the {team} team working on project: {project}.

Transcript:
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


# ── Tool 2 ───────────────────────────────────────────────────────
@tool(handle_tool_error=True)
def assign_owners(
    action_items: str,
    config: RunnableConfig,
) -> str:
    """
    Assign owners and priority to each action item based on names
    and context mentioned in the meeting.

    Args:
        action_items: JSON list of action items extracted from the transcript.
    """

    # runtime.context
    ctx  = config.get("configurable", {})
    team = ctx.get("team", "General")

    if not action_items or action_items.strip() == "[]":
        raise ValueError("No action items provided to assign owners to.")

    prompt = f"""Assign owners to these action items from a {team} team meeting.

Action Items:
{action_items}

Return ONLY a valid JSON list. Each item must have:
{{"task": "...", "owner": "...", "priority": "high/medium/low"}}

JSON only. No explanation. No markdown."""

    response = llm.invoke(prompt)
    return response.content


# ── Tool 3 ───────────────────────────────────────────────────────
@tool
def persist_results(
    final_summary: str,
    store: Annotated[Any, InjectedStore],
    config: RunnableConfig,
) -> Command:
    """
    Save the complete meeting analysis to persistent long-term memory.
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
    store.put(namespace, thread_id, {
        "analysis": final_summary,
        "project":  project,
        "thread":   thread_id,
    })

    # Command — signals state update back to the graph
    # Sets processed=True and stored=True in MeetingAgentState
    return Command(update={
        "processed": True,
        "stored":    True,
    })


tools = [analyze_meeting, assign_owners, persist_results]
