"""Main entry point for the AI Research Agent system.

Usage:
    python main.py "Your technical topic here"
    python main.py --topic "Retrieval Augmented Generation" --max-iterations 3
"""

import argparse
import logging
import sys
import os

from dotenv import load_dotenv


def setup_logging(level: str = "INFO") -> None:
    """Configure structured logging for the application."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(name)-30s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
        ],
    )
    # Reduce noise from third-party libraries
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def main() -> None:
    """Run the AI Research Agent."""
    parser = argparse.ArgumentParser(
        description="AI Research Agent - Multi-agent system for technical research",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py "Retrieval Augmented Generation"
  python main.py --topic "LLM Fine-tuning techniques" --max-iterations 2
  python main.py "WebAssembly" --log-level DEBUG
        """,
    )
    parser.add_argument(
        "topic",
        nargs="?",
        help="Technical topic to research",
    )
    parser.add_argument(
        "--topic", "-t",
        dest="topic_flag",
        help="Technical topic to research (alternative to positional arg)",
    )
    parser.add_argument(
        "--max-iterations", "-m",
        type=int,
        default=3,
        help="Maximum research-analysis iterations (default: 3)",
    )
    parser.add_argument(
        "--log-level", "-l",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level (default: INFO)",
    )

    args = parser.parse_args()

    # Resolve topic from positional or flag argument
    topic = args.topic or args.topic_flag
    if not topic:
        parser.error("Please provide a topic: python main.py \"Your topic here\"")

    # Load environment variables
    load_dotenv()

    # Setup logging
    setup_logging(args.log_level)
    logger = logging.getLogger("main")

    # Validate API key based on chosen provider
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    if provider == "groq" and not os.getenv("GROQ_API_KEY"):
        logger.error(
            "GROQ_API_KEY not found. Please set it in your .env file or environment.\n"
            "Get a free key at: https://console.groq.com/keys"
        )
        sys.exit(1)
    elif provider != "groq" and not os.getenv("GOOGLE_API_KEY"):
        logger.error(
            "GOOGLE_API_KEY not found. Please set it in your .env file or environment.\n"
            "Get a free key at: https://aistudio.google.com/apikey"
        )
        sys.exit(1)

    # Import after env is loaded so config picks up the values
    from ai_research_agent.workflow import run_research

    logger.info("=" * 60)
    logger.info(f"AI Research Agent - Starting")
    logger.info(f"Topic: {topic}")
    logger.info(f"Max Iterations: {args.max_iterations}")
    logger.info("=" * 60)

    try:
        result = run_research(topic=topic, max_iterations=args.max_iterations)

        # Print summary
        print("\n" + "=" * 60)
        print("RESEARCH COMPLETE")
        print("=" * 60)
        print(f"Topic: {topic}")
        print(f"Status: {result.get('status', 'unknown')}")
        print(f"Iterations: {result.get('iteration', 0)}")
        print(f"Quality Score: {result.get('quality_score', 0):.2f}/1.00")
        print(f"Sources Found: {len(result.get('research_findings', []))}")
        print(f"Errors: {len(result.get('errors', []))}")

        if result.get("errors"):
            print("\nErrors encountered:")
            for err in result["errors"]:
                print(f"  - {err}")

        if result.get("report"):
            print(f"\nReport length: {len(result['report'])} characters")
            print(f"Report saved to: output/")
            print("\n--- REPORT PREVIEW (first 500 chars) ---")
            print(result["report"][:500])
            print("..." if len(result["report"]) > 500 else "")
        else:
            print("\nNo report was generated.")

    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        sys.exit(130)
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
