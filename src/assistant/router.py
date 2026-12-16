"""
router.py - the request router's schema, prompt and conversation context.

Used by graph.route_request and by scripts/router_bench.py, so the benchmark
always measures the prompt that runs in production.

Conversation context: the server passes the turns before the current message
(state.conversation_history). With ROUTER_CONTEXT_RULE the router sends
follow-ups about the previous answer to "chat" and new actions on something
from the conversation ("now integrate it") to that workflow. In the router
benchmark this raised lenient accuracy from 83% to 92% and follow-ups about the
previous answer from 61% to 91% (qwen3:4b, 115 cases, 16 Dec 2026).
"""

from __future__ import annotations

from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

# ============================================================================
# SCHEMAS - ROUTING ONLY
# ============================================================================

class RouteDecision(BaseModel):
    """Schema for main routing decision"""
    route: Literal["firmware", "ai_analysis", "integration", "web_research", "chat"] = Field(
        description="The workflow to execute"
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Confidence level of the decision (0-1)"
    )
    reasoning: str = Field(
        description="Brief explanation of the choice"
    )

# ============================================================================
# EXTRACTION INSTRUCTIONS - ROUTING ONLY
# ============================================================================

router_instructions = """You are an intelligent router for an STM32 firmware development system with AI.

The system has four main workflows:

1. **firmware**: STM32 firmware project generation
   - Keywords: firmware, cubemx, stm32, project, board, .ioc, toolchain, generation
   
2. **ai_analysis**: EXECUTE analysis, selection, or download of models
   - Use it for: "Find a model for X", "Analyze Mobilenet", "I want to download YOLO"
   - Keywords: ai, model, network, neural, stedgeai, analyze, validate, generate, .h5
   - DO NOT use for questions like "How do I convert...?", "Explain X" -> use web_research
   
3. **integration**: Integrate AI code into firmware
   - Keywords: integrate, copy, merge, combine, main.c, include, linking
   
4. **web_research**: Online search for information, guides, and tutorials
   - Use it for: "How do I convert X to Y?", "Documentation on Z", "Common errors", "Theoretical comparison"
   - Keywords: search, information, help me, which, how, best practice, documentation, convert, explain

5. **chat**: General conversation, greetings, or questions about user memory
   - Use it for: "Hello", "Who are you?", "What was I doing?", "What is my favorite board?"
   - Keywords: hello, hi, remember, profile, who are you, what did I do, memory

**USER CONTEXT (Persistent Profile):**
You will be provided with a "User Profile" containing information about previous sessions (used board, MCU, last model). 
Use this information if the user's request is ambiguous or refers to the past (e.g., "Which board was I using?", "What did I do yesterday?"). 
In these cases of RECALL or conversation, ALWAYS use the "chat" route.

Analyze the user's request and their profile to determine the most appropriate workflow.
If the request is ambiguous and does not concern memory, choose the more general workflow.

ALWAYS answer in JSON format with three fields:
- "route": one of "firmware", "ai_analysis", "integration", "web_research", "chat"
- "confidence": number between 0.0 and 1.0
- "reasoning": brief explanation (max 100 characters)
"""


ROUTER_CONTEXT_RULE = """

**CONVERSATION CONTEXT:**
You may also get the previous turns of the conversation. Use them to understand what
the request refers to ("it", "that", "why?").
- If the request only reacts to or asks about the previous answer (thanks, why, what did
  you change, explain that, is that good, where is it) and does NOT ask for a new action,
  route to "chat".
- If it asks for a new action on something from the conversation ("now integrate it",
  "generate the C code for it", "fix it and rebuild"), route to that workflow.
"""

HISTORY_MAX_TURNS = 4      # turns shown to the router
HISTORY_MAX_CHARS = 400    # per turn


def history_before_last_user(messages: list) -> list[dict]:
    """[{role, content}] for the user/assistant turns before the last user message.
    Accepts dicts or objects with .role/.content (e.g. the server's ChatMessage)."""
    turns = []
    for m in messages or []:
        role = m.get("role") if isinstance(m, dict) else getattr(m, "role", None)
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", None)
        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
            turns.append({"role": role, "content": content})
    last_user = max((i for i, t in enumerate(turns) if t["role"] == "user"), default=None)
    return turns[:last_user] if last_user is not None else turns


def format_history(history: list[dict], max_turns: int = HISTORY_MAX_TURNS,
                   max_chars: int = HISTORY_MAX_CHARS) -> str:
    lines = []
    for t in (history or [])[-max_turns:]:
        who = "User" if t.get("role") == "user" else "Assistant"
        c = str(t.get("content", ""))
        lines.append(f"{who}: {c[:max_chars]}{'...' if len(c) > max_chars else ''}")
    return "\n".join(lines)


def build_router_messages(message: str, profile: dict | None = None, history: list[dict] | None = None,
                          *, with_history: bool = True, with_rule: bool = True) -> list:
    """System + human messages for the router LLM.
    with_history=False, with_rule=False reproduces the router before 16 Dec 2026."""
    system = router_instructions + (ROUTER_CONTEXT_RULE if with_rule else "")
    user_info = f"\n\nUSER PROFILE: {profile}" if profile else ""
    content = f"Request: {message}{user_info}"
    if with_history and history:
        content = f"CONVERSATION SO FAR:\n{format_history(history)}\n\n" + content
    return [SystemMessage(content=system), HumanMessage(content=content)]


# --------------------------------------------------------------------------- clarify
CLARIFY_OPTIONS = {
    "1": ("firmware", "Generate a new STM32 firmware project"),
    "2": ("ai_analysis", "Analyze or download an AI model (X-CUBE-AI)"),
    "3": ("integration", "Integrate an AI model into an existing project"),
    "4": ("web_research", "Search for information or online guides"),
    "5": ("chat", "Cancel and return to general chat"),
}

_CLARIFY_WORDS = {
    "firmware": "firmware", "cubemx": "firmware",
    "ai": "ai_analysis", "ai_analysis": "ai_analysis", "analysis": "ai_analysis", "analyze": "ai_analysis",
    "integration": "integration", "integrate": "integration", "integrazione": "integration",
    "search": "web_research", "research": "web_research", "web_research": "web_research", "ricerca": "web_research",
    "chat": "chat", "cancel": "chat", "annulla": "chat", "nothing": "chat", "niente": "chat",
}


def parse_clarify_choice(text: str) -> str | None:
    """The route picked in reply to the clarify question, or None for free text.
    Accepts "2", "2.", "option 2", "opzione 2", or a single route word ("integration")."""
    t = (text or "").strip().lower().rstrip(".!)")
    for prefix in ("option ", "opzione ", "choice ", "#"):
        if t.startswith(prefix):
            t = t[len(prefix):].strip()
    if t in CLARIFY_OPTIONS:
        return CLARIFY_OPTIONS[t][0]
    return _CLARIFY_WORDS.get(t)
