"""
Main entry point — CLI interface, CSV I/O, corpus indexing, and batch processing.

Usage:
  python main.py                     # Process support_tickets.csv → output.csv
  python main.py --sample            # Process sample_support_tickets.csv (for calibration)
  python main.py --reindex           # Force re-index the corpus
  python main.py --sample --reindex  # Both
"""
import sys
import csv
import argparse
import logging
import time
from pathlib import Path

# Ensure code/ is on the path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import (
    INPUT_CSV,
    SAMPLE_CSV,
    OUTPUT_CSV,
    SUPPORT_TICKETS_DIR,
)
from retriever import load_corpus, chunk_corpus, VectorStore
from agent import TicketAgent

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


# ---------------------------------------------------------------------------
# CSV I/O
# ---------------------------------------------------------------------------
def read_tickets(csv_path: Path) -> list[dict]:
    """Read support tickets from a CSV file."""
    tickets = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Handle both capitalized and lowercase field names
            tickets.append({
                "issue": (row.get("issue") or row.get("Issue") or "").strip(),
                "subject": (row.get("subject") or row.get("Subject") or "").strip(),
                "company": (row.get("company") or row.get("Company") or "").strip(),
            })
    logger.info("Read %d tickets from %s", len(tickets), csv_path.name)
    return tickets


def write_output(tickets: list[dict], results: list[dict], output_path: Path) -> None:
    """Write processed results to output CSV."""
    fieldnames = ["issue", "subject", "company", "response", "product_area", "status", "request_type", "justification"]

    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
        writer.writeheader()
        for ticket, result in zip(tickets, results):
            row = {
                "issue": ticket["issue"],
                "subject": ticket["subject"],
                "company": ticket["company"],
                "response": result.get("response", ""),
                "product_area": result.get("product_area", ""),
                "status": result.get("status", "escalated"),
                "request_type": result.get("request_type", "product_issue"),
                "justification": result.get("justification", ""),
            }
            writer.writerow(row)

    logger.info("Wrote %d results to %s", len(results), output_path.name)


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def build_index(vector_store: VectorStore, force: bool = False) -> None:
    """Load corpus, chunk it, and build the vector index."""
    if not force and vector_store.collection_exists():
        logger.info("Vector index already exists. Use --reindex to rebuild.")
        return

    logger.info("Loading corpus...")
    documents = load_corpus()

    logger.info("Chunking documents...")
    chunks = chunk_corpus(documents)

    logger.info("Building vector index (this may take a few minutes)...")
    start = time.time()
    vector_store.build_index(chunks)
    elapsed = time.time() - start
    logger.info("Index built in %.1f seconds.", elapsed)


def process_tickets(agent: TicketAgent, tickets: list[dict]) -> list[dict]:
    """Process all tickets through the agent pipeline."""
    results = []
    total = len(tickets)

    for i, ticket in enumerate(tickets, 1):
        logger.info("=" * 60)
        logger.info("Ticket %d/%d", i, total)
        logger.info("Subject: %s", ticket["subject"][:80])
        logger.info("Company: %s", ticket["company"])

        start = time.time()
        result = agent.process_ticket(
            issue=ticket["issue"],
            subject=ticket["subject"],
            company=ticket["company"],
        )
        elapsed = time.time() - start

        logger.info("→ Status: %s | Type: %s | Area: %s | Time: %.1fs",
                     result.get("status"), result.get("request_type"),
                     result.get("product_area"), elapsed)
        logger.info("→ Response: %s", result.get("response", "")[:100])

        results.append(result)

        # Cooldown between tickets to avoid Groq TPM burst limits
        if i < total:
            time.sleep(12)

    return results


def main():
    parser = argparse.ArgumentParser(description="HackerRank Orchestrate — Support Triage Agent")
    parser.add_argument("--sample", action="store_true", help="Process sample_support_tickets.csv instead of support_tickets.csv")
    parser.add_argument("--reindex", action="store_true", help="Force rebuild the corpus vector index")
    args = parser.parse_args()

    # Determine input/output paths
    if args.sample:
        input_csv = SAMPLE_CSV
        output_path = SUPPORT_TICKETS_DIR / "sample_output.csv"
        logger.info("SAMPLE MODE: Processing %s", input_csv.name)
    else:
        input_csv = INPUT_CSV
        output_path = OUTPUT_CSV
        logger.info("PRODUCTION MODE: Processing %s", input_csv.name)

    if not input_csv.exists():
        logger.error("Input file not found: %s", input_csv)
        sys.exit(1)

    # --- Phase 1: Build index ---
    vector_store = VectorStore()
    build_index(vector_store, force=args.reindex)

    # --- Phase 2: Process tickets ---
    tickets = read_tickets(input_csv)
    agent = TicketAgent(vector_store)

    logger.info("Processing %d tickets...", len(tickets))
    start = time.time()
    results = process_tickets(agent, tickets)
    total_time = time.time() - start

    # --- Phase 3: Write output ---
    write_output(tickets, results, output_path)

    # --- Summary ---
    replied = sum(1 for r in results if r.get("status") == "replied")
    escalated = sum(1 for r in results if r.get("status") == "escalated")
    logger.info("=" * 60)
    logger.info("COMPLETE — %d tickets processed in %.1f seconds", len(results), total_time)
    logger.info("  Replied: %d | Escalated: %d", replied, escalated)
    logger.info("  Output: %s", output_path)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
