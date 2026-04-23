#!/usr/bin/env python3
"""A2A Job Application Assistant — CLI client.

Walks the user through entering a JD (text or URL) + a resume PDF path,
picks which outputs to generate, and POSTs to the orchestrator at
http://localhost:8000/generate. Saves artifacts under ./outputs/<timestamp>/.
"""

import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import httpx
from rich.console import Console
from rich.panel import Panel

ORCHESTRATOR_URL = "http://localhost:8000"
console = Console()


def read_jd() -> str:
    console.print(
        "\n[bold]Paste job description (or URL).[/bold] "
        "End with [cyan]---[/cyan] on its own line:"
    )
    lines: List[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == "---":
            break
        lines.append(line)
    return "\n".join(lines).strip()


def read_resume_path() -> str:
    while True:
        raw = input("\nResume PDF path: ").strip()
        if not raw:
            console.print("[red]Path is required.[/red]")
            continue
        path = os.path.expanduser(raw)
        if not path.lower().endswith(".pdf"):
            console.print("[red]Path must end in .pdf[/red]")
            continue
        if not os.path.isfile(path):
            console.print(f"[red]File not found: {path}[/red]")
            continue
        return os.path.abspath(path)


def read_outputs() -> List[str]:
    console.print(
        "\n[bold]Which outputs?[/bold] "
        "[cyan][1][/cyan] fit_analysis "
        "[cyan][2][/cyan] tailored_resume "
        "[cyan][3][/cyan] cover_letter "
        "[cyan][4][/cyan] interview_prep "
        "[cyan][a][/cyan] all"
    )
    mapping = {
        "1": "fit_analysis",
        "2": "tailored_resume",
        "3": "cover_letter",
        "4": "interview_prep",
    }
    while True:
        raw = input("> ").strip().lower()
        if not raw:
            console.print("[red]Pick at least one option.[/red]")
            continue
        if raw in ("a", "all"):
            return list(mapping.values())
        tokens = [t for t in raw.replace(",", " ").split() if t]
        picked = [mapping[t] for t in tokens if t in mapping]
        if not picked:
            console.print("[red]Unrecognized selection. Try e.g. '1 2 3' or 'a'.[/red]")
            continue
        # Preserve known-order, dedupe.
        seen, ordered = set(), []
        for o in ["fit_analysis", "tailored_resume", "cover_letter", "interview_prep"]:
            if o in picked and o not in seen:
                seen.add(o)
                ordered.append(o)
        return ordered


def render_fit_analysis_md(analysis: Dict) -> str:
    lines = ["# Fit Analysis", ""]
    score = analysis.get("fit_score")
    if score is not None:
        lines.append(f"**Fit score:** {score}/100")
        lines.append("")
    matched = analysis.get("matched_skills") or []
    missing = analysis.get("missing_skills") or []
    keyword_gaps = analysis.get("keyword_gaps") or []
    tips = analysis.get("ats_tips") or []
    if matched:
        lines.append("## Matched skills")
        lines.extend(f"- {s}" for s in matched)
        lines.append("")
    if missing:
        lines.append("## Missing skills")
        lines.extend(f"- {s}" for s in missing)
        lines.append("")
    if keyword_gaps:
        lines.append("## Keyword gaps")
        lines.extend(f"- {k}" for k in keyword_gaps)
        lines.append("")
    if tips:
        lines.append("## ATS tips")
        lines.extend(f"- {t}" for t in tips)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


async def post_generate(jd: str, resume_path: str, outputs: List[str]) -> Optional[dict]:
    url = f"{ORCHESTRATOR_URL}/generate"
    payload = {"jd": jd, "resume_path": resume_path, "outputs": outputs}
    async with httpx.AsyncClient(timeout=600.0) as client:
        try:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPStatusError as e:
            console.print(f"[red]HTTP {e.response.status_code}[/red]: {e.response.text}")
        except httpx.RequestError as e:
            console.print(f"[red]Request error:[/red] {e}")
            console.print(
                f"[yellow]Is the orchestrator running? Try: ./run.sh[/yellow]"
            )
        return None


def save_artifacts(bundle: dict, outputs: List[str]) -> Path:
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out_dir = Path("outputs") / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    if "fit_analysis" in outputs and bundle.get("fit_analysis"):
        (out_dir / "fit_analysis.md").write_text(
            render_fit_analysis_md(bundle["fit_analysis"]), encoding="utf-8"
        )
    for key in ("tailored_resume", "cover_letter", "interview_prep"):
        if key in outputs and bundle.get(key):
            (out_dir / f"{key}.md").write_text(bundle[key], encoding="utf-8")

    # Also drop a raw response for debugging.
    (out_dir / "raw_response.json").write_text(
        json.dumps(bundle, indent=2), encoding="utf-8"
    )
    return out_dir


async def interactive() -> None:
    console.print(Panel.fit(
        "[bold cyan]A2A Job Application Assistant[/bold cyan]\n"
        "LangGraph (JD Analyzer)  -->  CrewAI (Application Writer)",
        border_style="cyan",
    ))

    jd = read_jd()
    if not jd:
        console.print("[red]No JD provided. Exiting.[/red]")
        return
    resume_path = read_resume_path()
    outputs = read_outputs()

    console.print("\n[bold]Analyzing JD + resume (LangGraph)...[/bold]")
    if any(o != "fit_analysis" for o in outputs):
        console.print("[dim]...then generating artifacts (CrewAI crew). This may take a few minutes.[/dim]")

    bundle = await post_generate(jd, resume_path, outputs)
    if not bundle:
        return

    analysis = bundle.get("fit_analysis") or {}
    score = analysis.get("fit_score")
    if score is not None:
        console.print(f"\n[bold green]Fit score: {score}/100[/bold green]")

    out_dir = save_artifacts(bundle, outputs)
    console.print(f"\n[bold]Saved to[/bold] [cyan]{out_dir}[/cyan]")
    for f in sorted(out_dir.glob("*.md")):
        console.print(f"   - {f.name}")


def main() -> None:
    try:
        asyncio.run(interactive())
    except KeyboardInterrupt:
        console.print("\n[yellow]Cancelled.[/yellow]")
        sys.exit(130)


if __name__ == "__main__":
    main()
