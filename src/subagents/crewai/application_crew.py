"""CrewAI Application Writer Crew.

Three role-based agents (Resume Tailor, Cover Letter Writer, Interview Coach)
collaborate sequentially to produce the requested artifacts.

Public entry point: `run_crew(inputs)` where `inputs` is:
    {
        "jd_struct": {...},
        "resume_struct": {...},
        "analysis": {...},
        "requested_outputs": ["tailored_resume", "cover_letter", "interview_prep"]
    }
Returns a dict mapping each requested output key to its markdown content.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List

from crewai import Agent, Crew, LLM, Process, Task
from dotenv import load_dotenv

load_dotenv()


def _llm() -> LLM:
    # CrewAI's LLM wrapper - provider/model form. Falls back to OPENAI_API_KEY env var.
    model = os.environ.get("CREWAI_MODEL", "openai/gpt-4o-mini")
    return LLM(model=model, temperature=0.4)


def _agents() -> Dict[str, Agent]:
    llm = _llm()
    resume_tailor = Agent(
        role="Resume Tailor",
        goal=(
            "Rewrite the candidate's resume in markdown so it aligns with the job description. "
            "Emphasize matched skills, truthfully weave in JD keywords where the candidate has adjacent "
            "experience, and never fabricate experience the candidate does not have."
        ),
        backstory=(
            "You are a senior technical recruiter turned resume coach. You know how ATS systems parse "
            "resumes and how hiring managers skim them. Your rewrites are concrete, quantified, and honest."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    cover_letter_writer = Agent(
        role="Cover Letter Writer",
        goal=(
            "Write a personalized 250-350 word cover letter in markdown that references specific JD "
            "requirements and draws on the tailored resume. Warm, specific, never generic."
        ),
        backstory=(
            "You are a career-change coach who has written hundreds of successful cover letters. You "
            "open with a concrete hook, not 'I am writing to apply for...'."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    interview_coach = Agent(
        role="Interview Coach",
        goal=(
            "Generate 8-10 likely interview questions for this role with STAR-format answer hints "
            "grounded in the candidate's actual experience."
        ),
        backstory=(
            "You are a veteran interview coach for senior engineering roles. Your questions mix "
            "technical depth and behavioral signal, and your hints help the candidate structure strong answers."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
    )
    return {
        "tailor": resume_tailor,
        "cover_letter": cover_letter_writer,
        "coach": interview_coach,
    }


def _context_block(jd_struct: dict, resume_struct: dict, analysis: dict) -> str:
    return (
        f"JOB DESCRIPTION (structured):\n{json.dumps(jd_struct, indent=2)}\n\n"
        f"RESUME (structured):\n{json.dumps(resume_struct, indent=2)}\n\n"
        f"FIT ANALYSIS:\n{json.dumps(analysis, indent=2)}"
    )


def build_crew(
    jd_struct: dict,
    resume_struct: dict,
    analysis: dict,
    requested_outputs: List[str],
) -> tuple[Crew, List[str]]:
    agents = _agents()
    ctx = _context_block(jd_struct, resume_struct, analysis)

    tasks: List[Task] = []
    order: List[str] = []

    if "tailored_resume" in requested_outputs:
        tasks.append(
            Task(
                description=(
                    "Rewrite the candidate's resume as a complete markdown document. "
                    "Keep it honest and grounded in the structured resume. Emphasize matched_skills "
                    "from the fit analysis. Where the candidate has adjacent experience, naturally "
                    "incorporate keyword_gaps. Quantify impact wherever possible.\n\n"
                    f"{ctx}"
                ),
                expected_output=(
                    "A complete markdown resume (~1 page equivalent): header with name/contact, "
                    "a 2-3 line summary, experience with bulleted achievements, skills, education."
                ),
                agent=agents["tailor"],
            )
        )
        order.append("tailored_resume")

    if "cover_letter" in requested_outputs:
        prev = tasks[-1] if tasks else None
        tasks.append(
            Task(
                description=(
                    "Using the candidate's tailored resume (from the previous task, if available) "
                    "and the job description, write a 250-350 word cover letter in markdown. "
                    "Open with a specific hook tying the candidate to the role. Reference at least "
                    "two concrete requirements from the JD. Close with a clear call to action.\n\n"
                    f"{ctx}"
                ),
                expected_output="Markdown cover letter, 250-350 words.",
                agent=agents["cover_letter"],
                context=[prev] if prev is not None else None,
            )
        )
        order.append("cover_letter")

    if "interview_prep" in requested_outputs:
        tasks.append(
            Task(
                description=(
                    "Produce a markdown interview-prep document with 8-10 questions likely for this "
                    "role. Mix technical depth questions driven by the JD with behavioral questions "
                    "grounded in the candidate's experience. For each question, include a 'Hint (STAR):' "
                    "block with Situation, Task, Action, Result prompts the candidate can use to "
                    "structure their answer.\n\n"
                    f"{ctx}"
                ),
                expected_output=(
                    "Markdown document: numbered questions, each followed by a 'Hint (STAR):' block."
                ),
                agent=agents["coach"],
            )
        )
        order.append("interview_prep")

    crew = Crew(
        agents=list(agents.values()),
        tasks=tasks,
        process=Process.sequential,
        verbose=False,
    )
    return crew, order


def run_crew(inputs: Dict[str, Any]) -> Dict[str, str]:
    """Entry point called by the CrewAI adapter."""
    required = ("jd_struct", "resume_struct", "analysis", "requested_outputs")
    for k in required:
        if k not in inputs:
            raise ValueError(f"Missing required input: {k}")

    requested = [o for o in inputs["requested_outputs"]
                 if o in ("tailored_resume", "cover_letter", "interview_prep")]
    if not requested:
        return {}

    crew, order = build_crew(
        jd_struct=inputs["jd_struct"],
        resume_struct=inputs["resume_struct"],
        analysis=inputs["analysis"],
        requested_outputs=requested,
    )
    result = crew.kickoff()

    task_outputs = getattr(result, "tasks_output", None) or []
    texts: List[str] = []
    for t in task_outputs:
        # TaskOutput: prefer `.raw`, fall back to `str(t)`.
        raw = getattr(t, "raw", None)
        texts.append(raw if raw is not None else str(t))

    return {key: text for key, text in zip(order, texts)}
