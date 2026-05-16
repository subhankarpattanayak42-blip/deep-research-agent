# Deep Research Agent 🧠

**Phase 2 deliverable** — A research-analyst Deep Agent built with LangGraph.

## Architecture

```
User Question
     │
     ▼
┌────────────┐
│  PLANNER   │  Breaks question into 3-5 research queries
│  (LLM)     │
└─────┬──────┘
      │
      ▼
┌────────────┐
│ RESEARCHER │  Executes Tavily web searches per query
│  (Tool)    │
└─────┬──────┘
      │
      ▼
┌────────────┐
│  DEEPENER  │  Reviews findings, identifies gaps
│  (LLM)     │
└─────┬──────┘
      │
   ┌──┴──┐
   │     │
   ▼     ▼
 Deepen  Synthesize
 (loop)  │
         ▼
   ┌──────────────┐
   │ SYNTHESIZER  │  Compiles structured report
   │  (LLM)       │
   └──────┬───────┘
          │
          ▼
     FINAL REPORT
```

**Key primitives in action:**
- **Write** — LLM generates plans, gap analysis, and reports
- **Select** — Router decides deepen vs synthesize
- **Compress** — Findings are summarized before each deepener pass
- **Isolate** — Each search is a sandboxed API call

## Usage

```bash
export OPENROUTER_API_KEY="sk-or-..."
export TAVILY_API_KEY="tvly-..."

python3 research_agent.py "What are the latest developments in AI agents as of May 2026?"
```

## How It Works

| Node | What it does |
|------|-------------|
| **Planner** | Takes user question → generates 3-5 search queries |
| **Researcher** | Executes Tavily searches, accumulates results |
| **Deepener** | Reviews all findings, identifies missing info → 1-3 follow-up queries |
| **Router** | Decides: loop back for deepening or go to synthesis |
| **Synthesizer** | Compiles everything into a structured markdown report |

The agent self-iterates: after the initial research pass, it identifies gaps and deepens up to 2 more times before writing the final report.

## Comparison: Phase 1 vs Phase 2

| Aspect | Phase 1 (Tool Agent) | Phase 2 (Deep Research) |
|--------|---------------------|------------------------|
| Loop | Single-turn tool call | Multi-turn research + deepen |
| State | Stateless | Persistent state via LangGraph |
| Orchestration | Manual `while` loop | StateGraph with conditional edges |
| Output | Direct answer | Structured multi-section report |
| Sources | 1 search | 5-15 searches across iterations |

## Stack

| Component | Choice | Why |
|-----------|--------|-----|
| Graph framework | LangGraph | Industry standard for agent orchestration |
| Model | DeepSeek V4 (OpenRouter) | Open weights, strong reasoning |
| Web search | Tavily | Structured results with summary |
| State persistence | MemorySaver | LangGraph built-in checkpointing |
| API format | OpenAI-compatible | Works across all model providers |

## What I Learned

1. **Planning is the most important step.** A good research plan → good results. A bad plan → wasted searches.

2. **The deepen loop adds real value.** The first pass gets surface-level results. The second and third passes find the specific data that makes the report useful.

3. **Deduplication matters.** 78 results → ~20 unique sources after dedup. Without it, the synthesis gets bloated with repeats.

4. **Token budget grows fast.** 3 iterations × multiple searches × long context → 4000+ prompt tokens per call. The context window fills quickly.

5. **LangGraph's conditional edges are clean.** The router pattern (deepen vs synthesize) maps naturally to a StateGraph conditional edge — no manual `if/else` in the main loop.

## Next Steps (Phase 3)

- Build a 1,500-line mini-harness from scratch
- Post-mortem writeup comparing harness vs LangGraph vs raw

---

Built as part of [Agent Engineering Roadmap 2026](https://github.com/codejunkie99/agent-roadmap-2026)
