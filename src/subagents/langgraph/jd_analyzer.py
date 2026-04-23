"""LangGraph JD Analyzer.

Workflow: detect URL vs text -> fetch/extract JD -> extract JD structure (LLM) ->
parse resume PDF -> extract resume structure (LLM) -> run fit analysis (LLM).

Exports `jd_analyzer_graph`, a compiled StateGraph. Invoke with:
    {"jd_input": "<url or text>", "resume_path": "/abs/path.pdf"}
and read `jd_struct`, `resume_struct`, `analysis` from the returned state.
"""

from __future__ import annotations

import os
from typing import List, Optional, TypedDict

import httpx
import pypdf
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

load_dotenv()


class JDStruct(BaseModel):
    title: str = Field(description="Job title")
    company: str = Field(description="Hiring company; empty string if unknown")
    must_haves: List[str] = Field(default_factory=list, description="Required skills / qualifications")
    nice_to_haves: List[str] = Field(default_factory=list, description="Preferred but not required")
    responsibilities: List[str] = Field(default_factory=list, description="Key responsibilities")


class ExperienceItem(BaseModel):
    role: str = ""
    company: str = ""
    dates: str = ""
    bullets: List[str] = Field(default_factory=list)


class ResumeStruct(BaseModel):
    name: str = ""
    contact: str = ""
    summary: str = ""
    experience: List[ExperienceItem] = Field(default_factory=list)
    skills: List[str] = Field(default_factory=list)
    education: List[str] = Field(default_factory=list)


class FitAnalysis(BaseModel):
    fit_score: int = Field(ge=0, le=100, description="Overall fit score 0-100")
    matched_skills: List[str] = Field(default_factory=list)
    missing_skills: List[str] = Field(default_factory=list)
    keyword_gaps: List[str] = Field(default_factory=list, description="Keywords from the JD that ATS may look for and are missing from resume")
    ats_tips: List[str] = Field(default_factory=list, description="Concrete suggestions to improve the resume for this JD")


class JDState(TypedDict, total=False):
    jd_input: str
    resume_path: str
    _input_kind: str
    jd_text: str
    resume_text: str
    jd_struct: dict
    resume_struct: dict
    analysis: dict


def _llm() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)


def _scrape(url: str) -> str:
    try:
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122 Safari/537.36"
            )
        }
        r = httpx.get(url, headers=headers, follow_redirects=True, timeout=30.0)
        if r.status_code != 200:
            return f"[JD URL fetch failed: HTTP {r.status_code}]"
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        text = soup.get_text(separator="\n")
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        return "\n".join(lines)
    except Exception as e:
        return f"[JD URL fetch failed: {type(e).__name__}: {e}]"


def _read_pdf(path: str) -> str:
    reader = pypdf.PdfReader(path)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages).strip()


def detect_input_type(state: JDState) -> dict:
    jd = state.get("jd_input", "").strip()
    kind = "url" if jd.startswith("http://") or jd.startswith("https://") else "text"
    return {"_input_kind": kind}


def scrape_jd_url(state: JDState) -> dict:
    return {"jd_text": _scrape(state["jd_input"])}


def use_jd_text(state: JDState) -> dict:
    return {"jd_text": state["jd_input"]}


def extract_jd_structure(state: JDState) -> dict:
    llm = _llm().with_structured_output(JDStruct)
    prompt = (
        "Extract the structured fields from this job description. "
        "If the company is not obvious, leave it empty. Be concise.\n\n"
        f"JOB DESCRIPTION:\n{state['jd_text'][:12000]}"
    )
    result: JDStruct = llm.invoke(prompt)
    return {"jd_struct": result.model_dump()}


def parse_resume_pdf(state: JDState) -> dict:
    path = os.path.expanduser(state["resume_path"])
    if not os.path.exists(path):
        raise FileNotFoundError(f"Resume not found: {path}")
    return {"resume_text": _read_pdf(path)}


def extract_resume_structure(state: JDState) -> dict:
    llm = _llm().with_structured_output(ResumeStruct)
    prompt = (
        "Extract the structured fields from this resume. Keep bullets verbatim where possible.\n\n"
        f"RESUME:\n{state['resume_text'][:12000]}"
    )
    result: ResumeStruct = llm.invoke(prompt)
    return {"resume_struct": result.model_dump()}


def run_fit_analysis(state: JDState) -> dict:
    llm = _llm().with_structured_output(FitAnalysis)
    prompt = (
        "Compare the candidate's resume to the job description and produce a fit analysis.\n"
        "- fit_score: 0-100 reflecting how well the resume matches the must-haves and responsibilities.\n"
        "- matched_skills: skills/keywords present in both.\n"
        "- missing_skills: must-haves absent from the resume.\n"
        "- keyword_gaps: ATS-relevant JD keywords missing from the resume.\n"
        "- ats_tips: 3-5 concrete, honest suggestions (never fabricate experience).\n\n"
        f"JOB DESCRIPTION (structured):\n{state['jd_struct']}\n\n"
        f"RESUME (structured):\n{state['resume_struct']}"
    )
    result: FitAnalysis = llm.invoke(prompt)
    return {"analysis": result.model_dump()}


def _build_graph():
    g = StateGraph(JDState)
    g.add_node("detect_input_type", detect_input_type)
    g.add_node("scrape_jd_url", scrape_jd_url)
    g.add_node("use_jd_text", use_jd_text)
    g.add_node("extract_jd_structure", extract_jd_structure)
    g.add_node("parse_resume_pdf", parse_resume_pdf)
    g.add_node("extract_resume_structure", extract_resume_structure)
    g.add_node("run_fit_analysis", run_fit_analysis)

    g.set_entry_point("detect_input_type")
    g.add_conditional_edges(
        "detect_input_type",
        lambda s: s["_input_kind"],
        {"url": "scrape_jd_url", "text": "use_jd_text"},
    )
    g.add_edge("scrape_jd_url", "extract_jd_structure")
    g.add_edge("use_jd_text", "extract_jd_structure")
    g.add_edge("extract_jd_structure", "parse_resume_pdf")
    g.add_edge("parse_resume_pdf", "extract_resume_structure")
    g.add_edge("extract_resume_structure", "run_fit_analysis")
    g.add_edge("run_fit_analysis", END)
    return g.compile()


jd_analyzer_graph = _build_graph()
