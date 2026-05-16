"""Deep Research Agent — Phase 2 of Agent Engineering Roadmap

Architecture (LangGraph StateGraph):
    User Question
        │
        ▼
    ┌────────────┐
    │  PLANNER   │  Breaks question into 3-5 research queries
    └─────┬──────┘
          │
          ▼
    ┌────────────┐
    │ RESEARCHER │  Executes web searches for each query
    └─────┬──────┘
          │
          ▼
    ┌────────────┐
    │  DEEPENER  │  Reviews findings, identifies gaps, deepens
    └─────┬──────┘
          │
    (loop if more depth needed, max 2 iterations)
          │
          ▼
    ┌──────────────┐
    │ SYNTHESIZER  │  Compiles all research into structured report
    └──────┬───────┘
           │
           ▼
      FINAL REPORT
"""
import json
import os
from typing import Annotated, TypedDict

import requests
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")
MODEL = os.environ.get("AGENT_MODEL", "deepseek/deepseek-v4-flash")

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def llm_call(system: str, user: str, temperature: float = 0.3) -> str:
    """Call any OpenRouter model and return text response."""
    if not OPENROUTER_API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY not set")
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        },
        json={
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
        },
        timeout=60,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def web_search(query: str, count: int = 5) -> list[dict]:
    """Search web via Tavily, return list of {title, url, content}."""
    if not TAVILY_API_KEY:
        raise RuntimeError("TAVILY_API_KEY not set")
    resp = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": TAVILY_API_KEY,
            "query": query,
            "max_results": min(count, 10),
            "include_answer": True,
            "include_raw_content": False,
        },
        timeout=15,
    )
    resp.raise_for_status()
    data = resp.json()
    results = data.get("results", [])
    # Prepend the summary as a synthetic result
    if data.get("answer"):
        results.insert(0, {
            "title": "AI Summary",
            "url": "",
            "content": data["answer"],
        })
    return results

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class ResearchState(TypedDict):
    question: str                         # Original user question
    plan: list[str]                       # Research sub-queries
    results: Annotated[list[dict], "append"]  # Accumulated search results
    follow_up_queries: list[str]          # Deepening queries
    report: str                           # Final report
    iteration: int                        # Depth iteration counter
    messages: list[dict]                  # Full message history for context

# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------

PLANNER_PROMPT = """You are a research planning expert. Given a user's question, create a research plan.

Generate 3-5 specific search queries that will help answer the question thoroughly.
Each query should target a different angle or sub-topic.
Return ONLY a JSON array of strings, nothing else. Example:
["query one", "query two", "query three"]"""


def planner_node(state: ResearchState) -> dict:
    """Break the question into research sub-queries."""
    print(f"\n📋 PLANNER: Decomposing question...")
    raw = llm_call(PLANNER_PROMPT, state["question"])
    try:
        # Parse JSON — handle both array and escaped strings
        plans = json.loads(raw.strip().strip("```").strip())
        if isinstance(plans, str):
            plans = json.loads(plans)
    except json.JSONDecodeError:
        # Fallback: split by newlines
        plans = [q.strip().strip('"').strip("'") for q in raw.split("\n") if q.strip()]
    print(f"   Generated {len(plans)} research queries")
    for i, p in enumerate(plans, 1):
        print(f"   {i}. {p}")
    return {
        "plan": plans,
        "iteration": state.get("iteration", 0) + 1,
        "messages": state.get("messages", []) + [
            {"role": "assistant", "content": f"Research plan: {plans}"}
        ],
    }


def researcher_node(state: ResearchState) -> dict:
    """Execute web searches for each query in the plan."""
    queries = state.get("plan", [])
    follow_ups = state.get("follow_up_queries", [])
    all_queries = queries + follow_ups

    print(f"\n🔍 RESEARCHER: Searching {len(all_queries)} queries...")
    results = list(state.get("results", []))

    for i, q in enumerate(all_queries, 1):
        print(f"   [{i}/{len(all_queries)}] Searching: {q[:60]}...")
        try:
            hits = web_search(q, count=5)
            for hit in hits:
                results.append({
                    "query": q,
                    "title": hit.get("title", ""),
                    "url": hit.get("url", ""),
                    "content": hit.get("content", ""),
                })
            print(f"      → {len(hits)} results")
        except Exception as e:
            print(f"      → Error: {e}")

    return {
        "results": results,
        "messages": state.get("messages", []) + [
            {"role": "system", "content": f"Gathered {len(results)} search results across {len(all_queries)} queries"}
        ],
    }


DEEPENER_PROMPT = """You are a research analyst reviewing preliminary findings.

Given the original question and search results gathered so far, identify:
1. What key information is still missing?
2. What angles haven't been explored?
3. What follow-up searches would fill these gaps?

Return ONLY a JSON array of 1-3 follow-up search queries. If the research is comprehensive enough, return an empty array []."""


def deepener_node(state: ResearchState) -> dict:
    """Review findings and identify gaps for deeper research."""
    current_results = state.get("results", [])

    # Summarize what we've found so far
    summary = "\n\n".join([
        f"Query: {r['query']}\nTitle: {r['title']}\nContent: {r['content'][:300]}"
        for r in current_results
    ])

    context = (
        f"Original question: {state['question']}\n\n"
        f"Findings so far:\n{summary[:3000]}"
    )

    print(f"\n🔎 DEEPENER: Analyzing gaps (iteration {state.get('iteration', 1)})...")
    raw = llm_call(DEEPENER_PROMPT, context)

    try:
        follow_ups = json.loads(raw.strip().strip("```").strip())
        if isinstance(follow_ups, str):
            follow_ups = json.loads(follow_ups)
    except json.JSONDecodeError:
        follow_ups = []

    if follow_ups:
        print(f"   → {len(follow_ups)} follow-up queries needed")
        for f in follow_ups:
            print(f"      • {f}")
    else:
        print(f"   → Research is comprehensive enough")

    return {
        "follow_up_queries": follow_ups,
        "iteration": state.get("iteration", 1) + 1,
    }


SYNTHESIZER_PROMPT = """You are a research report writer. Given a research question and search results, produce a comprehensive, well-structured report.

Format requirements:
- Start with an executive summary (3-4 bullet points)
- Organize findings into 3-5 thematic sections with clear headings
- Include specific data points, quotes, and examples from the research
- Cite sources by mentioning the URL or publication name
- End with key takeaways and implications
- Use markdown formatting

Be thorough but concise. Aim for 500-800 words."""


def synthesizer_node(state: ResearchState) -> dict:
    """Compile all research into a final report."""
    print(f"\n📝 SYNTHESIZER: Writing report...")
    results = state.get("results", [])

    # Deduplicate by URL
    seen_urls = set()
    unique_results = []
    for r in results:
        url = r.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            unique_results.append(r)

    evidence = "\n\n".join([
        f"Source: {r['title']} ({r['url']})\n{r['content'][:500]}"
        for r in unique_results[:20]  # Top 20 unique results
    ])

    context = (
        f"Research Question: {state['question']}\n\n"
        f"Evidence gathered:\n{evidence[:6000]}"
    )

    report = llm_call(SYNTHESIZER_PROMPT, context, temperature=0.5)
    print(f"   Report written ({len(report)} chars)")
    return {"report": report}


def router_node(state: ResearchState) -> str:
    """Decide: deepen more research or synthesize?"""
    follow_ups = state.get("follow_up_queries", [])
    iteration = state.get("iteration", 0)

    # Deepen max twice, or stop if no follow-ups needed
    if follow_ups and iteration < 3:
        return "deepen"  # Go back to researcher with follow-up queries
    return "synthesize"

# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_research_agent():
    """Construct the LangGraph StateGraph."""
    builder = StateGraph(ResearchState)

    # Add nodes
    builder.add_node("planner", planner_node)
    builder.add_node("researcher", researcher_node)
    builder.add_node("deepener", deepener_node)
    builder.add_node("synthesizer", synthesizer_node)

    # Set entry point
    builder.set_entry_point("planner")

    # Define edges
    builder.add_edge("planner", "researcher")
    builder.add_edge("researcher", "deepener")

    # Conditional: deepen or synthesize
    builder.add_conditional_edges(
        "deepener",
        router_node,
        {
            "deepen": "researcher",      # Loop back for more research
            "synthesize": "synthesizer",  # Done — write report
        },
    )

    builder.add_edge("synthesizer", END)

    # Compile with memory for state persistence
    memory = MemorySaver()
    return builder.compile(checkpointer=memory)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    import sys
    if len(sys.argv) < 2:
        print("Usage: python3 research_agent.py \"your research question\"")
        sys.exit(1)

    question = " ".join(sys.argv[1:])
    print(f"\n{'='*60}")
    print(f"🧠 DEEP RESEARCH AGENT")
    print(f"{'='*60}")
    print(f"Question: {question}")
    print(f"Model: {MODEL.split('/')[-1]}")
    print(f"{'='*60}\n")

    agent = build_research_agent()
    config = {"configurable": {"thread_id": "research-session-1"}}

    result = agent.invoke({"question": question, "results": [], "plan": [], "follow_up_queries": [], "report": "", "iteration": 0, "messages": []}, config)

    print(f"\n{'='*60}")
    print(f"📄 FINAL REPORT")
    print(f"{'='*60}")
    print(result["report"])
    print(f"\n{'='*60}")
    print(f"Sources consulted: {len(result.get('results', []))}")
    print(f"Research iterations: {result.get('iteration', 0)}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
