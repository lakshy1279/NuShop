"""Command-line interface for NuShop Shopping Assistant."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from nushop.assistant import NuShopAssistant
from nushop.llm_client import ProviderUnavailableError


def _print_telemetry(resp) -> None:
    t = resp.telemetry
    print(
        f"[metrics] {t.latency_ms:.0f} ms | provider={t.provider}:{t.model} | "
        f"calls={t.llm_calls} | tokens={t.prompt_tokens}+{t.completion_tokens} | "
        f"est_cost=${t.estimated_cost_usd:.6f}"
    )


def _run_file(assistant: NuShopAssistant, file_path: Path, show_metrics: bool) -> None:
    if not file_path.exists():
        print(f"Error: file not found: {file_path}", file=sys.stderr)
        sys.exit(2)

    in_chain = False
    for raw_line in file_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            if in_chain:
                assistant.reset_session()
                in_chain = False
            continue

        if line.lower().startswith("chain:"):
            msg = line.split(":", 1)[1].strip()
            in_chain = True
        else:
            assistant.reset_session()
            in_chain = False
            msg = line

        print(f"\n>>> {raw_line}")
        resp = assistant.handle_message(msg)
        print(resp.rendered_text)
        if show_metrics:
            _print_telemetry(resp)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NuShop Shopping Assistant CLI")
    parser.add_argument("message", nargs="?", help="Single shopper message to process")
    parser.add_argument("--interactive", "-i", action="store_true", help="Start interactive multi-turn chat")
    parser.add_argument("--file", "-f", type=Path, help="Run messages from a file (supports chain: turns)")
    parser.add_argument("--json", action="store_true", help="Output structured JSON response")
    parser.add_argument("--metrics", action="store_true", help="Print latency, token, and cost metrics")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild cached enriched catalog index")
    args = parser.parse_args(argv)

    if not args.message and not args.interactive and not args.file and not args.rebuild_index:
        parser.print_help()
        return 1

    try:
        assistant = NuShopAssistant(force_rebuild_index=args.rebuild_index)
    except ProviderUnavailableError as exc:
        print(f"Provider error: {exc}", file=sys.stderr)
        return 2

    if args.rebuild_index and not args.message and not args.interactive and not args.file:
        print(f"Rebuilt enriched catalog cache ({len(assistant.products)} products).")
        return 0

    try:
        if args.file:
            _run_file(assistant, args.file, args.metrics)
            return 0

        if args.interactive:
            print("NuShop Shopping Assistant (type 'reset' to clear filters, 'exit' to quit)")
            while True:
                try:
                    msg = input("\nShopper> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not msg:
                    continue
                if msg.lower() in ("exit", "quit", ":q"):
                    break
                if msg.lower() == "reset":
                    assistant.reset_session()
                    print("(conversation filters cleared)")
                    continue
                resp = assistant.handle_message(msg)
                print(resp.rendered_text)
                if args.metrics:
                    _print_telemetry(resp)
            return 0

        resp = assistant.handle_message(args.message)
        if args.json:
            print(json.dumps(resp.model_dump(mode="json"), indent=2))
        else:
            print(resp.rendered_text)
            if args.metrics:
                _print_telemetry(resp)
        return 0
    except ProviderUnavailableError as exc:
        print(f"Provider error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
