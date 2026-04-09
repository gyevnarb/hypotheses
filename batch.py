"""
Submit, monitor, and retrieve OpenAI Batch API jobs.

Each prompt is crossed with every framing template and sampling config,
producing  prompts × framings × sampling_configs × N  total requests.

Input JSON format (list of objects):
    [
        {"prompt": "Why does calx formation stop?", "n": 5},
        {"prompt": "Explain phlogiston theory.",    "n": 3}
    ]

Or use a "system" key to set a system message per entry:
    [
        {"system": "You are a scientist.", "prompt": "Why does calx stop?", "n": 5}
    ]

Usage:
    python batch.py submit  prompts.json                 # submit a batch
    python batch.py submit  prompts.json --dry-run       # preview requests
    python batch.py status  batch_abc123                 # check status
    python batch.py results batch_abc123                 # download results
    python batch.py results batch_abc123 -o out.jsonl    # download to file
"""

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Optional

import typer
from openai import OpenAI

app = typer.Typer(pretty_exceptions_enable=False)

DEFAULT_MODEL = "gpt-4o-mini"

# (template, label) — {prompt} is replaced with the raw prompt
FRAMINGS = [
    ("{prompt}", "direct"),
    # (
    #     "List as many distinct hypotheses as you can for the following:\n\n{prompt}",
    #     "enumerate",
    # ),
    (
        "What is a surprising or contrarian explanation for the following?\n\n{prompt}",
        "contrarian",
    ),
    (
        "Propose a detailed causal mechanism that could explain:\n\n{prompt}",
        "mechanistic",
    ),
    (
        "Drawing on insights from a field that would not normally be consulted, "
        "propose an explanation for:\n\n{prompt}",
        "interdisciplinary",
    ),
    (
        "Is there a historical precedent or analogy that sheds light on the following?\n\n{prompt}",
        "historical",
    ),
    (
        "What is the least obvious but most defensible explanation for:\n\n{prompt}",
        "steelman",
    ),
    # (
    #     "Break the following into sub-questions, then propose a hypothesis "
    #     "that addresses each:\n\n{prompt}",
    #     "decompose",
    # ),
]

# (temperature, top_p, presence_penalty)
SAMPLING_CONFIGS = [
    (0.7, 0.90, 0.0),
    (0.9, 0.95, 0.3),
    (1.0, 0.95, 0.6),
    (1.0, 1.00, 1.0),
]


def _build_request(
    custom_id: str,
    prompt: str,
    model: str,
    max_tokens: int,
    system: str | None = None,
    temperature: float = 1.0,
    top_p: float = 1.0,
    presence_penalty: float = 0.0,
    framing: tuple[str, str] = ("{prompt}", "direct"),
) -> dict:
    template, _ = framing
    framed_prompt = template.format(prompt=prompt)

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": framed_prompt})

    return {
        "custom_id": custom_id,
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "presence_penalty": presence_penalty,
        },
    }


@app.command()
def submit(
    prompts_file: Annotated[Path, typer.Argument(help="JSON file with prompts and counts")],
    model: Annotated[str, typer.Option(help="Model to use")] = DEFAULT_MODEL,
    max_tokens: Annotated[int, typer.Option(help="Max tokens per completion")] = 512,
    system_file: Annotated[Optional[Path], typer.Option(help="Read system prompt from file")] = None,
    dry_run: Annotated[bool, typer.Option(help="Show what would be submitted without uploading")] = False,
):
    """Submit a batch job from a prompts JSON file.

    Each prompt × framing × sampling config × iteration produces one request,
    for a total of len(prompts) × len(FRAMINGS) × len(SAMPLING_CONFIGS) × N.
    """
    entries = json.loads(prompts_file.read_text())
    global_system = system_file.read_text().strip() if system_file else None

    # Build the JSONL request file
    lines = []
    for entry_idx, entry in enumerate(entries):
        prompt = entry["prompt"]
        n = entry.get("n", 1)
        system = entry.get("system") or global_system
        for frm_idx, framing in enumerate(FRAMINGS):
            _, label = framing
            for cfg_idx, (temp, top_p, ppen) in enumerate(SAMPLING_CONFIGS):
                for i in range(n):
                    custom_id = f"entry-{entry_idx}_frm-{frm_idx}_{label}_cfg-{cfg_idx}_iter-{i}"
                    req = _build_request(
                        custom_id, prompt, model, max_tokens, system,
                        temperature=temp, top_p=top_p, presence_penalty=ppen,
                        framing=framing,
                    )
                    lines.append(json.dumps(req, ensure_ascii=False))

    typer.echo(
        f"Prepared {len(lines)} requests "
        f"({len(entries)} prompts × {len(FRAMINGS)} framings "
        f"× {len(SAMPLING_CONFIGS)} configs × N iterations).",
        err=True,
    )

    if dry_run:
        for line in lines:
            typer.echo(line)
        return

    # Upload the JSONL file
    client = OpenAI()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        f.write("\n".join(lines))
        tmp_path = f.name

    with open(tmp_path, "rb") as f:
        uploaded = client.files.create(file=f, purpose="batch")

    typer.echo(f"Uploaded input file: {uploaded.id}", err=True)

    # Create the batch
    batch = client.batches.create(
        input_file_id=uploaded.id,
        endpoint="/v1/chat/completions",
        completion_window="24h",
    )

    typer.echo(f"Batch created: {batch.id}", err=True)
    typer.echo(f"Status: {batch.status}", err=True)
    typer.echo(batch.id)


def _fmt_delta(seconds: int) -> str:
    """Format a duration in seconds to a compact human string."""
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60}s"
    if seconds < 86400:
        h, m = divmod(seconds, 3600)
        return f"{h}h {m // 60}m"
    d, rem = divmod(seconds, 86400)
    return f"{d}d {rem // 3600}h"


def _elapsed(ts: int | None) -> str:
    """Relative time string from a unix timestamp ('5m ago' / 'in 2h 10m')."""
    if ts is None:
        return ""
    delta = int(datetime.now(timezone.utc).timestamp()) - ts
    if delta < 0:
        return f"in {_fmt_delta(-delta)}"
    return f"{_fmt_delta(delta)} ago"


def _fmt_ts(ts: int | None) -> str:
    if ts is None:
        return "—"
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _progress_bar(done: int, total: int, width: int = 20) -> str:
    if total == 0:
        return "░" * width
    filled = round(width * done / total)
    return "█" * filled + "░" * (width - filled)


@app.command()
def status(
    batch_id: Annotated[str, typer.Argument(help="Batch ID to check")],
):
    """Check the status of a batch job."""
    client = OpenAI()
    batch = client.batches.retrieve(batch_id)

    typer.echo(f"Batch:      {batch.id}")
    typer.echo(f"Status:     {batch.status}")
    if batch.model:
        typer.echo(f"Model:      {batch.model}")
    typer.echo(f"Endpoint:   {batch.endpoint}")

    # progress
    rc = batch.request_counts
    if rc and rc.total:
        bar = _progress_bar(rc.completed, rc.total)
        pct = 100 * rc.completed / rc.total
        typer.echo("")
        typer.echo(f"Progress:   {bar}  {rc.completed}/{rc.total} ({pct:.0f}%)")
        if rc.failed:
            typer.echo(f"Failed:     {rc.failed}")

    # timestamps
    events = [
        ("Created",    batch.created_at),
        ("Started",    getattr(batch, "in_progress_at", None)),
        ("Finalizing", getattr(batch, "finalizing_at", None)),
        ("Completed",  batch.completed_at),
        ("Failed",     getattr(batch, "failed_at", None)),
        ("Cancelling", getattr(batch, "cancelling_at", None)),
        ("Cancelled",  getattr(batch, "cancelled_at", None)),
        ("Expired",    getattr(batch, "expired_at", None)),
        ("Expires",    getattr(batch, "expires_at", None)),
    ]
    shown = [(label, ts) for label, ts in events if ts is not None]
    if shown:
        typer.echo("")
        for label, ts in shown:
            typer.echo(f"{label + ':':<13s} {_fmt_ts(ts)}  ({_elapsed(ts)})")

    # wall-clock duration for finished batches
    start = getattr(batch, "in_progress_at", None) or batch.created_at
    end = batch.completed_at or getattr(batch, "failed_at", None) or getattr(batch, "cancelled_at", None)
    if start and end:
        typer.echo(f"{'Duration:':<13s} {_fmt_delta(end - start)}")

    # token usage
    if getattr(batch, "usage", None):
        u = batch.usage
        typer.echo("")
        typer.echo(
            f"Tokens:     {u.total_tokens:,} total  "
            f"({u.input_tokens:,} in / {u.output_tokens:,} out)"
        )

    # file IDs
    file_lines = []
    if batch.input_file_id:
        file_lines.append(f"Input:      {batch.input_file_id}")
    if batch.output_file_id:
        file_lines.append(f"Output:     {batch.output_file_id}")
    if batch.error_file_id:
        file_lines.append(f"Errors:     {batch.error_file_id}")
    if file_lines:
        typer.echo("")
        for line in file_lines:
            typer.echo(line)

    # error details
    if batch.errors and batch.errors.data:
        typer.echo("")
        typer.echo("Error details:")
        for err in batch.errors.data[:10]:
            typer.echo(f"  [{err.code}] {err.message}")
        remaining = len(batch.errors.data) - 10
        if remaining > 0:
            typer.echo(f"  … and {remaining} more")

    if batch.metadata:
        typer.echo("")
        typer.echo("Metadata:")
        for k, v in batch.metadata.items():
            typer.echo(f"  {k}: {v}")


@app.command(name="list")
def list_batches(
    limit: Annotated[int, typer.Option(help="Max batches to show")] = 10,
    all_batches: Annotated[bool, typer.Option("--all", help="Show all statuses (default: hide completed)")] = False,
):
    """List recent batch jobs."""
    client = OpenAI()
    page = client.batches.list(limit=limit)

    header = f"{'ID':<36s} {'Status':<14s} {'Progress':<20s} {'Model':<18s} {'Created'}"
    typer.echo(header)
    typer.echo("─" * len(header))

    for b in page.data:
        if not all_batches and b.status == "completed":
            continue

        rc = b.request_counts
        if rc and rc.total:
            pct = 100 * rc.completed / rc.total
            prog = f"{rc.completed}/{rc.total} ({pct:.0f}%)"
            if rc.failed:
                prog += f" !{rc.failed}"
        else:
            prog = "—"

        typer.echo(
            f"{b.id:<36s} {b.status:<14s} {prog:<20s} "
            f"{(b.model or '—'):<18s} {_elapsed(b.created_at)}"
        )


@app.command()
def results(
    batch_id: Annotated[str, typer.Argument(help="Batch ID to retrieve results for")],
    output: Annotated[Optional[Path], typer.Option("-o", help="Output file path")] = None,
    raw: Annotated[bool, typer.Option(help="Output raw API responses instead of simplified")] = False,
):
    """Download results of a completed batch job."""
    client = OpenAI()
    batch = client.batches.retrieve(batch_id)

    if batch.status != "completed":
        typer.echo(f"Batch not completed (status: {batch.status}).", err=True)
        raise typer.Exit(1)

    if not batch.output_file_id:
        typer.echo("No output file available.", err=True)
        raise typer.Exit(1)

    content = client.files.content(batch.output_file_id).text
    lines = [json.loads(line) for line in content.strip().splitlines()]

    if raw:
        results_out = lines
    else:
        results_out = []
        for line in lines:
            custom_id = line["custom_id"]
            resp = line["response"]
            if resp["status_code"] != 200:
                results_out.append({"custom_id": custom_id, "error": resp["body"]})
                continue

            body = resp["body"]
            # Parse metadata from custom_id
            # Format: entry-X_frm-Y_LABEL_cfg-Z_iter-W
            meta = {}
            parts = custom_id.split("_")
            for j, part in enumerate(parts):
                if part.startswith("frm-"):
                    frm_idx = int(part.split("-", 1)[1])
                    if frm_idx < len(FRAMINGS):
                        meta["framing"] = FRAMINGS[frm_idx][1]
                elif part.startswith("cfg-"):
                    cfg_idx = int(part.split("-", 1)[1])
                    if cfg_idx < len(SAMPLING_CONFIGS):
                        temp, top_p, ppen = SAMPLING_CONFIGS[cfg_idx]
                        meta["temperature"] = temp
                        meta["top_p"] = top_p
                        meta["presence_penalty"] = ppen

            for choice in body["choices"]:
                results_out.append({
                    "custom_id": custom_id,
                    "content": choice["message"]["content"],
                    "finish_reason": choice["finish_reason"],
                    "model": body["model"],
                    "usage": body["usage"],
                    **meta,
                })

    # Sort by custom_id so iterations are grouped
    results_out.sort(key=lambda r: r["custom_id"])

    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in results_out)
    if output:
        output.write_text(text + "\n")
        typer.echo(f"Saved {len(results_out)} results to {output}", err=True)
    else:
        typer.echo(text)


if __name__ == "__main__":
    app()
