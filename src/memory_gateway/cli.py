from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import httpx

from .config import Config


def _admin_url(config: Config) -> str:
    override = os.environ.get("MEMORY_ADMIN_URL", "").strip()
    if override:
        return override.rstrip("/")
    host = config.bind
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    return f"http://{host}:{config.port}"


def _make_client(config: Config) -> httpx.Client:
    headers: dict[str, str] = {}
    if not config.allow_no_auth and config.token:
        headers["Authorization"] = f"Bearer {config.token}"
    return httpx.Client(
        base_url=_admin_url(config),
        headers=headers,
        timeout=30.0,
        trust_env=False,
    )


def _request(client: httpx.Client, method: str, path: str, **kwargs: Any) -> Any:
    try:
        response = client.request(method, path, **kwargs)
    except httpx.HTTPError as exc:
        print(f"request failed: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if response.status_code >= 400:
        detail = response.text
        try:
            parsed = response.json()
            if isinstance(parsed, dict) and "error" in parsed:
                error = parsed["error"]
                if isinstance(error, dict):
                    detail = str(error.get("message", error))
                else:
                    detail = str(error)
        except ValueError:
            pass
        print(f"HTTP {response.status_code}: {detail}", file=sys.stderr)
        raise SystemExit(1)
    try:
        return response.json()
    except ValueError:
        return response.text


def _print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="memctl",
        description="Administer the memory gateway.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    add_fact = sub.add_parser("add-fact", help="Add or update an explicit fact")
    add_fact.add_argument("content")
    add_fact.add_argument("--key", default=None)
    pinned_group = add_fact.add_mutually_exclusive_group()
    pinned_group.add_argument("--pinned", dest="pinned", action="store_true")
    pinned_group.add_argument("--unpinned", dest="pinned", action="store_false")
    add_fact.set_defaults(pinned=None)
    add_fact.add_argument("--source", default=None)

    list_facts = sub.add_parser("list-facts", help="List explicit facts")
    list_facts.add_argument("--limit", type=int, default=100)

    delete_fact = sub.add_parser("delete-fact", help="Delete an explicit fact")
    delete_fact.add_argument("id", type=int)

    list_exchanges = sub.add_parser("list-exchanges", help="List archived exchanges")
    list_exchanges.add_argument("--limit", type=int, default=20)

    delete_exchange = sub.add_parser("delete-exchange", help="Delete an archived exchange")
    delete_exchange.add_argument("id", type=int)

    search = sub.add_parser("search", help="Search facts and exchanges")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=8)

    sub.add_parser("stats", help="Show memory counts and database size")

    export = sub.add_parser("export", help="Export memory as JSON")
    export.add_argument("file")

    import_cmd = sub.add_parser("import", help="Import a memory JSON export")
    import_cmd.add_argument("file")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = Config.load()
    with _make_client(config) as client:
        if args.command == "add-fact":
            payload: dict[str, Any] = {"content": args.content}
            if args.key is not None:
                payload["key"] = args.key
            if args.pinned is not None:
                payload["pinned"] = args.pinned
            if args.source is not None:
                payload["source"] = args.source
            _print_json(_request(client, "POST", "/memory/facts", json=payload))
        elif args.command == "list-facts":
            _print_json(_request(client, "GET", "/memory/facts", params={"limit": args.limit}))
        elif args.command == "delete-fact":
            _print_json(_request(client, "DELETE", f"/memory/facts/{args.id}"))
        elif args.command == "list-exchanges":
            _print_json(
                _request(client, "GET", "/memory/exchanges", params={"limit": args.limit})
            )
        elif args.command == "delete-exchange":
            _print_json(_request(client, "DELETE", f"/memory/exchanges/{args.id}"))
        elif args.command == "search":
            _print_json(
                _request(
                    client,
                    "GET",
                    "/memory/search",
                    params={"q": args.query, "limit": args.limit},
                )
            )
        elif args.command == "stats":
            _print_json(_request(client, "GET", "/memory/stats"))
        elif args.command == "export":
            data = _request(client, "GET", "/memory/export")
            path = Path(args.file).expanduser()
            path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            try:
                path.chmod(0o600)
            except OSError:
                pass
            print(f"wrote {path}")
        elif args.command == "import":
            path = Path(args.file).expanduser()
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                print(f"could not read import file: {exc}", file=sys.stderr)
                raise SystemExit(1) from exc
            _print_json(_request(client, "POST", "/memory/import", json=data))
        else:
            parser.error(f"unknown command {args.command}")


if __name__ == "__main__":
    main()
