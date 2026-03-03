# Technical Decision Document

## Architecture & Framework Decisions

### Framework Selection

**Chosen: LangGraph**

I chose LangGraph as the orchestration framework for several reasons:

1. **Stateful workflow support**: LangGraph's `StateGraph` natively supports shared state (`TypedDict`) that all agents read from and write to. This eliminates the need for custom state management boilerplate.

2. **Conditional routing for feedback loops**: The assignment requires a feedback loop where the Analysis Agent can route back to the Research Agent when gaps are found. LangGraph's `add_conditional_edges()` provides this natively — the routing function inspects quality score and gaps, then decides the next node.

3. **Built-in iteration control**: Combined with the shared state's `iteration` counter and `max_iterations` limit, LangGraph's graph execution naturally handles convergence control.

4. **Production-ready**: LangGraph includes built-in support for tracing (LangSmith), streaming, and checkpointing — features needed for production deployment.

**Alternatives considered:**

- **CrewAI**: Good for role-based agent systems, but its agent abstraction is more opinionated and less flexible for custom tool integration. The sequential/hierarchical process models don't naturally support the conditional feedback loop we need.
- **AutoGen**: Strong for multi-agent conversations but adds unnecessary complexity for our pipeline pattern. Better suited for scenarios where agents need to have free-form discussions rather than structured data passing.
- **Custom orchestrator**: Would give maximum flexibility but requires reimplementing state management, error handling, and routing logic that LangGraph provides out of the box. For a time-constrained project, the framework saves significant development effort.

**Limitations encountered:**
- LangGraph's learning curve is steeper than simple sequential pipelines
- Debugging graph execution requires understanding the state transition model
- The dependency on the LangChain ecosystem adds package weight

### LLM Selection

**Primary: Groq (Llama 3.3 70B Versatile) — Free tier**
**Alternative: Google Gemini 2.5 Flash — Free tier**

The system supports multiple LLM providers through a `get_llm()` abstraction layer:

- **Groq** was chosen as the primary provider because it offers fast inference (via their custom LPU hardware), a generous free tier, and excellent model quality with Llama 3.3 70B.
- **Gemini** is supported as an alternative — it has an even more generous free tier (1500 requests/day) but can hit rate limits quickly under heavy use.

All three agents use the **same model** because:
- The tasks (query generation, analysis, report writing) are all well within a single model's capabilities
- Using one model simplifies configuration and reduces API key management
- The differentiation between agents comes from their **prompts and tools**, not the model itself

**Different temperatures per agent:**
- Research Agent: `0.3` (focused, deterministic query generation)
- Analysis Agent: `0.2` (precise, structured JSON output)
- Report Agent: `0.4` (slightly more creative for natural prose)

### State Management

**Approach: Shared `TypedDict` state (LangGraph's `AgentState`)**

All agents share a single state dictionary that flows through the graph. Each agent reads relevant fields, performs its work, and returns a partial state update that LangGraph merges.

Key state fields:
- `topic`: Input topic string
- `search_queries`: Generated queries (for observability)
- `research_findings`: List of extracted source data
- `analysis`: Structured analysis result (summary, insights, gaps, quality score)
- `gaps`: Identified research gaps (drives the feedback loop)
- `iteration` / `max_iterations`: Convergence control
- `quality_score`: Drives routing decisions
- `report`: Final markdown output
- `messages`: Agent communication log (LangGraph's `add_messages` reducer)
- `errors`: Error tracking across the pipeline

**Why this approach:**
- Simple and transparent — all state is visible and inspectable
- No hidden side channels between agents
- Easy to serialize for checkpointing or debugging
- LangGraph handles merge semantics (e.g., `add_messages` appends rather than replaces)

### Orchestration Pattern

**Pattern: Sequential with conditional feedback loop**

```
START → Research → Analysis → [Conditional] → Report → END
                                    ↓
                              Research (loop)
```

The workflow is primarily sequential (each agent depends on the previous one's output), with a conditional feedback loop between Analysis and Research. This is a pragmatic choice:

- **Not fully parallel**: The agents have data dependencies (Analysis needs Research findings, Report needs Analysis output). True parallelism doesn't apply here.
- **Not dynamic routing**: The routing logic is simple and deterministic (quality threshold + gap check), not LLM-driven. This makes the system predictable and debuggable.
- **Feedback loop is bounded**: The `max_iterations` parameter prevents infinite loops. The routing function checks this first, ensuring termination.

## Implementation Details

### Tool Integration

The system integrates two tool types:

1. **DuckDuckGo Search (`ddgs` library)**:
   - No API key required — fully free
   - Returns structured results (title, URL, snippet)
   - Includes retry logic with exponential backoff
   - Rate limiting handled naturally by spacing requests

2. **Web Scraper (httpx + BeautifulSoup)**:
   - Extracts main content from web pages
   - Removes navigation, ads, scripts, and other noise
   - Handles HTTP errors, timeouts, and connection failures gracefully
   - Truncates content to prevent token limit issues
   - Falls back to snippet text if scraping fails

Tool calling is **not LLM-driven** — the Research Agent directly calls the search and scraper tools programmatically. This was a deliberate choice:
- More reliable than LLM function calling for this use case
- Faster (no extra LLM round-trips for tool decisions)
- The LLM is used where it adds value: generating search queries and synthesizing content

### Agent Differentiation

| Aspect | Research Agent | Analysis Agent | Report Agent |
|--------|---------------|----------------|--------------|
| **Primary role** | Data gathering | Quality assessment | Content creation |
| **LLM usage** | Query generation only | Full analysis + JSON | Full report generation |
| **Tools** | Search, scraper | None (LLM-only) | None (LLM-only) |
| **Temperature** | 0.3 (precise) | 0.2 (structured) | 0.4 (creative) |
| **Output format** | List of findings | Structured JSON | Markdown document |
| **Error handling** | Skip failed sources | Fallback analysis | Fallback report |
| **Decision authority** | What to search | Whether to re-research | How to present |

### Error Handling

The system uses a **layered error handling strategy**:

1. **Tool-level retries**: Search and scraping tools use exponential backoff with configurable `max_retries`. Failed scrapes fall back to snippet text rather than dropping the source entirely.

2. **Agent-level error catching**: Each agent wraps its logic in try/except. On failure, it:
   - Logs the error with full context
   - Appends to the shared `errors` list (for post-run inspection)
   - Returns a degraded but valid state update (e.g., fallback report without LLM)
   - Never crashes the workflow — the graph continues to the next node

3. **Workflow-level convergence**: The routing function always has a termination path — if `max_iterations` is reached, it proceeds to report generation regardless of quality.

4. **Fallback report generation**: If the Report Agent's LLM call fails, `_generate_fallback_report()` produces a basic markdown report from available data without any LLM calls.

## Optimization & Production Readiness

### Token/Cost Optimization

- **Content truncation**: Scraped content is capped at 5000 chars per source. The analysis and report agents further truncate to ~8000 total chars to stay within token limits.
- **Free tier models**: Both Groq and Gemini offer generous free tiers. Groq's Llama 3.3 70B provides strong quality at zero cost.
- **Efficient prompting**: Agents use concise system prompts. The Research Agent only uses the LLM for query generation (not for search/scraping), minimizing token usage.
- **URL deduplication**: The Research Agent skips URLs already scraped in previous iterations.

### Scalability

For production at scale, I would change:

1. **Async execution**: Replace synchronous search/scrape with `asyncio` + `httpx.AsyncClient` for concurrent web requests
2. **Caching layer**: Add Redis/file-based caching for search results and scraped content to avoid redundant API calls
3. **Vector store**: Use a proper embedding + vector DB (e.g., ChromaDB, Pinecone) for semantic deduplication and retrieval
4. **Queue-based processing**: Use Celery or similar for background processing of multiple research topics
5. **LangGraph checkpointing**: Enable persistent checkpoints for long-running workflows and recovery

### Convergence & Control

**Preventing infinite loops:**
1. `max_iterations` (default: 3) — hard limit on research-analysis cycles
2. `quality_threshold` (default: 0.7) — stops re-research when quality is sufficient
3. The routing function checks `max_iterations` **first**, guaranteeing termination

**Exit conditions:**
- `iteration >= max_iterations` → proceed to report (regardless of quality)
- `quality_score >= quality_threshold` → proceed to report (quality met)
- `quality_score >= quality_threshold` even with minor gaps → proceed to report

### Trade-offs & Limitations

1. **Search quality depends on DuckDuckGo**: Free tier search may miss niche/academic sources that paid APIs (Google Scholar, Semantic Scholar) would find
2. **Token limits constrain depth**: Content truncation means some source detail is lost. Larger context models would allow deeper analysis
3. **No persistent memory**: Each run starts fresh. A production system would benefit from caching previous research
4. **Single-model approach**: Using the same model for all agents is simpler but means we can't optimize model choice per task (e.g., a smaller model for query generation)
5. **No citation verification**: The system trusts scraped content without cross-referencing claims across sources
6. **Scraping reliability**: Some sites block scrapers (403 errors). A production system would use a headless browser or API-based content extraction
7. **Groq free tier TPM limits**: The 12K tokens-per-minute limit on Groq's free tier constrains how much content can be sent per analysis call, requiring aggressive truncation
