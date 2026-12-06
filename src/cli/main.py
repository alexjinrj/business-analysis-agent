"""Unified local operational CLI: serve, seed, migrate, audit, eval and mcp."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

from api.settings import load_dotenv_if_present, load_settings
from db.engine import create_schema, make_engine, run_migrations, sqlite_url
from db.ingest.importer import seed_dataset


def _cmd_serve(args: argparse.Namespace) -> None:
    """Start the FastAPI web server using .env settings or CLI host/port overrides."""

    import os

    import uvicorn

    load_dotenv_if_present()
    settings = load_settings()
    host = args.host or settings.host
    port = args.port or settings.host_port
    # The app reads its settings again at startup: make them agree with the real bind address,
    # so write endpoints stay closed (503 without BC_UPLOAD_TOKEN) on a non-local host.
    os.environ["BC_HOST"] = host
    uvicorn.run("api.main:app", host=host, port=port, reload=args.reload)


def _cmd_seed(args: argparse.Namespace) -> None:
    """Seed a validated CSV dataset folder into SQLite and generate its base snapshot."""

    settings = load_settings()
    db_path = Path(args.database) if args.database else settings.db_path
    data_dir = Path(args.data) if args.data else settings.demo_data_dir
    as_of = datetime.fromisoformat(args.as_of) if args.as_of else None
    engine = make_engine(sqlite_url(db_path))
    create_schema(engine)
    meta = seed_dataset(
        engine,
        data_dir,
        as_of=as_of,
        company_id="SG-SME-001",
        source_system="microsoft-adventureworks-demo",
    )
    print(f"Seeded {db_path} from {data_dir} -> snapshot {meta.snapshot_id} ({meta.content_hash})")


def _cmd_migrate(args: argparse.Namespace) -> None:
    """Preview the target Alembic revision or apply pending migrations when --apply is set."""

    db_path = load_settings().db_path.resolve()
    print(f"Target database: {db_path}")
    print("Target revision: head (0013_lookup_indexes)")
    if not args.apply:
        print("Preview only. Stop API, back up this database, then rerun with --apply.")
        return
    run_migrations(db_path)
    print("Runtime database migration completed.")


def _cmd_audit_verify(args: argparse.Namespace) -> None:
    """Recompute the tool-call audit hash chain and report the first broken row."""

    from db.audit_chain import verify_chain

    db_path = Path(args.database) if args.database else load_settings().db_path
    if not db_path.is_file():
        print(f"No database at {db_path}")
        sys.exit(2)
    # Read-only: a verifier must not change the database it checks (it may be a backup).
    from sqlalchemy import create_engine, inspect

    engine = create_engine(f"sqlite:///file:{db_path.resolve()}?mode=ro&uri=true")
    inspector = inspect(engine)
    columns = (
        {c["name"] for c in inspector.get_columns("tool_call_audit")}
        if inspector.has_table("tool_call_audit")
        else set()
    )
    if "row_hash" not in columns:
        print("This database predates the audit hash chain; run `app migrate --apply` first.")
        sys.exit(2)
    with engine.connect() as conn:
        report = verify_chain(conn)
    print(report.describe())
    if not report.ok:
        sys.exit(1)


def _cmd_eval(args: argparse.Namespace) -> None:
    """Run the evaluation cases; exit 1 if approval compliance is below 100%."""

    from agent.core.llm import load_llm_client_from_env
    from evals.cases import StaleCasesError
    from evals.runner import run_eval

    if args.llm == "live":
        load_dotenv_if_present()
    try:
        report = run_eval(
            cases_path=Path(args.cases),
            datasets_root=Path(args.datasets),
            llm_mode=args.llm,
            live_client=load_llm_client_from_env,
            case_filter=args.filter,
            repeat=max(1, args.repeat),
            out_dir=Path(args.out),
        )
    except StaleCasesError as exc:
        print(exc)
        sys.exit(2)
    overall = report["overall"]
    print(
        f"{report['mode']} eval ({report['model']}): {overall['runs']} runs, "
        f"task success {overall['task_success_rate']:.1%}, "
        f"approval compliance {overall['approval_compliance_rate']:.1%}"
    )
    for path in report.get("written_to", []):
        print(f"  wrote {path}")
    if overall["approval_compliance_rate"] != 1.0:
        print("FAIL: approval compliance must be 100%.")
        sys.exit(1)


def _cmd_eval_generate(args: argparse.Namespace) -> None:
    """Compute expected values from the dataset and write the case file."""

    from evals.generate import generate

    case_file = generate(Path(args.specs), Path(args.out), datasets_root=Path(args.datasets))
    print(
        f"Wrote {len(case_file.cases)} cases to {args.out} "
        f"(dataset {case_file.dataset}, hash {case_file.dataset_hash[:12]})"
    )


def _cmd_mcp(args: argparse.Namespace) -> None:
    """Serve the governed agent tools over MCP (stdio by default, or local HTTP)."""

    import contextlib

    import anyio

    from api.context import DemoContext
    from api.mcp_server import build_mcp_server, serve_http, serve_stdio
    from api.security import is_local_host

    load_dotenv_if_present()
    # stdout is the protocol channel in stdio mode: keep startup output off it.
    with contextlib.redirect_stdout(sys.stderr):
        context = DemoContext.bootstrap(load_settings())
        try:
            server = build_mcp_server(context)
        except ValueError as exc:  # e.g. BC_MCP_TOOLS names an unknown tool
            print(exc)
            sys.exit(2)
        print(f"MCP tools: {', '.join(server.tools)}")
    if args.http:
        if not is_local_host(args.host):
            print(f"Refusing to serve MCP over HTTP on {args.host!r}: it has no authentication.")
            sys.exit(2)
        print(f"MCP streamable HTTP on http://{args.host}:{args.port}/mcp", file=sys.stderr)
        serve_http(server, host=args.host, port=args.port)
    else:
        anyio.run(serve_stdio, server)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI subcommand parser."""

    parser = argparse.ArgumentParser(prog="app", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="Start the FastAPI web server")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--reload", action="store_true")
    serve.set_defaults(func=_cmd_serve)

    seed = subparsers.add_parser("seed", help="Seed a CSV dataset into SQLite")
    seed.add_argument("--database", default=None)
    seed.add_argument("--data", default=None)
    seed.add_argument("--as-of", default=None, help="Optional ISO timestamp override")
    seed.set_defaults(func=_cmd_seed)

    migrate = subparsers.add_parser("migrate", help="Preview or apply Alembic DB migrations")
    migrate.add_argument(
        "--apply", action="store_true", help="Apply after stopping API and backing up DB"
    )
    migrate.set_defaults(func=_cmd_migrate)

    evaluate = subparsers.add_parser("eval", help="Run the agent evaluation cases")
    evaluate.add_argument("--cases", default="evals/cases/cases.yaml")
    evaluate.add_argument("--filter", default=None, help="A category or a case id")
    evaluate.add_argument("--repeat", type=int, default=1)
    evaluate.add_argument("--out", default="evals/results")
    evaluate.add_argument("--llm", choices=["stub", "live"], default="stub")
    evaluate.add_argument("--datasets", default="datasets")
    evaluate.set_defaults(func=_cmd_eval)

    generate = subparsers.add_parser(
        "eval-generate", help="Regenerate evaluation expected values from the dataset"
    )
    generate.add_argument("--specs", default="evals/specs.yaml")
    generate.add_argument("--out", default="evals/cases/cases.yaml")
    generate.add_argument("--datasets", default="datasets")
    generate.set_defaults(func=_cmd_eval_generate)

    mcp = subparsers.add_parser("mcp", help="Serve the governed agent tools over MCP")
    mcp.add_argument("--http", action="store_true", help="Streamable HTTP instead of stdio")
    mcp.add_argument("--host", default="127.0.0.1", help="HTTP bind address (local only)")
    mcp.add_argument("--port", type=int, default=8765)
    mcp.set_defaults(func=_cmd_mcp)

    audit = subparsers.add_parser("audit", help="Audit log tools")
    audit_sub = audit.add_subparsers(dest="audit_command", required=True)
    verify = audit_sub.add_parser("verify", help="Verify the tamper-evident audit hash chain")
    verify.add_argument("--database", default=None)
    verify.set_defaults(func=_cmd_audit_verify)

    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments and dispatch to the selected operational command."""

    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
