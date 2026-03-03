# AI Research Agent - Multi-Agent Research System

A multi-agent system that researches a technical topic and produces a structured analysis report. Built with **LangGraph** for orchestration, **Groq/Gemini** for LLM inference, and **DuckDuckGo** for web search.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    LangGraph Workflow                    │
│                                                         │
│  ┌──────────┐    ┌──────────┐    ┌──────────────────┐   │
│  │ Research  │───▶│ Analysis │───▶│ Report Generation│   │
│  │  Agent    │◀───│  Agent   │    │     Agent        │   │
│  └──────────┘    └──────────┘    └──────────────────┘   │
│       │               │                    │            │
│       │          Feedback Loop             │            │
│       │         (if gaps found)            │            │
│       ▼                                    ▼            │
│  ┌──────────┐                      ┌────────────┐       │
│  │  Search  │                      │  Markdown  │       │
│  │ + Scrape │                      │   Report   │       │
│  └──────────┘                      └────────────┘       │
└─────────────────────────────────────────────────────────┘
```

### Agents

| Agent | Role | Tools |
|-------|------|-------|
| **Research Agent** | Generates search queries, searches the web, extracts content from sources | DuckDuckGo search, web scraper |
| **Analysis Agent** | Synthesizes findings, scores quality, identifies gaps and contradictions | LLM-powered analysis |
| **Report Agent** | Generates structured markdown report with citations and executive summary | LLM-powered generation |

### Feedback Loop

The Analysis Agent evaluates research quality (0.0-1.0). If quality is below the threshold and gaps are identified, the workflow loops back to the Research Agent with specific gap-filling queries. This continues until either:
- Quality threshold is met (default: 0.7)
- Maximum iterations reached (default: 3)

## Setup

### Prerequisites

- Python 3.11+
- A free LLM API key (Groq recommended, or Google Gemini)

### Installation

```bash
# Clone and enter project directory
cd assesment

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API key
```

### Getting API Keys (Free)

**Option 1: Groq (Recommended)**
1. Go to https://console.groq.com/keys
2. Create a free account
3. Generate an API key
4. Set `LLM_PROVIDER=groq` and `GROQ_API_KEY=your_key` in `.env`

**Option 2: Google Gemini**
1. Go to https://aistudio.google.com/apikey
2. Create a free API key
3. Set `LLM_PROVIDER=gemini` and `GOOGLE_API_KEY=your_key` in `.env`

## Usage

```bash
# Basic usage
python main.py "Retrieval Augmented Generation (RAG)"

# With options
python main.py "LLM Fine-tuning techniques" --max-iterations 3

# With debug logging
python main.py "WebAssembly" --log-level DEBUG

# Using flag syntax
python main.py --topic "Transformer Architecture" --max-iterations 2
```

## Example Output

```
============================================================
RESEARCH COMPLETE
============================================================
Topic: Retrieval Augmented Generation (RAG) in Large Language Models
Status: completed
Iterations: 1
Quality Score: 0.50/1.00
Sources Found: 25
Errors: 0

Report length: 8906 characters
Report saved to: output/
```

The generated report includes:
- Executive summary
- Table of contents
- Key findings with inline citations [Source N]
- Analysis & insights
- Contradictions & considerations
- Recommendations
- Numbered source list with URLs

## Project Structure

```
assesment/
├── ai_research_agent/          # Main package
│   ├── __init__.py
│   ├── config.py               # Pydantic settings (env vars, defaults)
│   ├── llm.py                  # LLM provider abstraction (Gemini/Groq)
│   ├── state.py                # Shared AgentState TypedDict for LangGraph
│   ├── workflow.py             # LangGraph workflow with conditional edges
│   ├── agents/
│   │   ├── research.py         # Research Agent - search + extract
│   │   ├── analysis.py         # Analysis Agent - synthesize + gaps
│   │   └── report.py           # Report Agent - structured markdown
│   └── tools/
│       ├── search.py           # DuckDuckGo search with retry
│       └── scraper.py          # Web scraper with content extraction
├── main.py                     # CLI entry point
├── requirements.txt
├── .env.example
├── TECHNICAL_DECISIONS.md      # Technical decision document
└── output/                     # Generated reports
```

## Configuration

All settings are managed via environment variables (`.env` file):

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `gemini` | LLM provider: `gemini` or `groq` |
| `GOOGLE_API_KEY` | - | Google Gemini API key |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name |
| `GROQ_API_KEY` | - | Groq API key |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq model name |
| `MAX_SEARCH_RESULTS` | `5` | Results per search query |
| `MAX_ITERATIONS` | `3` | Max research-analysis loop iterations |
| `QUALITY_THRESHOLD` | `0.7` | Minimum quality score to skip re-research |
| `MAX_RETRIES` | `3` | Retry attempts for API/search failures |
| `LOG_LEVEL` | `INFO` | Logging level |
