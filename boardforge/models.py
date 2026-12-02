from __future__ import annotations

from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field, HttpUrl, model_validator


def _check_no_nul(value: object) -> None:
    if isinstance(value, str):
        if "\x00" in value:
            raise ValueError("input must not contain NUL bytes")
    elif isinstance(value, list):
        for item in value:
            _check_no_nul(item)
    elif isinstance(value, dict):
        for k, v in value.items():
            _check_no_nul(k)
            _check_no_nul(v)


RemotePolicy = Literal["onsite", "hybrid", "remote", "unknown"]
SalaryPeriod = Literal["hour", "month", "year", "unknown"]
MatchStatus = Literal["recommended", "alternative", "needs_verification"]


class SourceRef(BaseModel):
    kind: str
    key: str
    board_url: str


class Job(BaseModel):
    source_kind: str
    source_key: str
    external_id: str
    title: str
    company: str
    location: str = ""
    country: str = ""
    remote_policy: RemotePolicy = "unknown"
    description: str = ""
    apply_url: str = ""
    employment_type: str = ""
    salary_text: str = ""
    salary_currency: str = ""
    salary_min: float | None = None
    salary_max: float | None = None
    salary_period: SalaryPeriod = "unknown"
    min_experience_years: float | None = None
    max_experience_years: float | None = None
    tags: list[str] = Field(default_factory=list)
    posted_at: datetime | None = None
    updated_at: datetime | None = None
    first_seen_at: datetime | None = None
    last_seen_at: datetime | None = None

    @property
    def stable_id(self) -> str:
        return f"{self.source_kind}:{self.source_key}:{self.external_id}"


class Preferences(BaseModel):
    roles: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    countries: list[str] = Field(default_factory=list)
    remote_ok: bool = True
    onsite_ok: bool = True
    min_salary_lpa: float | None = None
    max_required_experience_years: float | None = None
    # Search-only constraint. Saved preferences keep their existing wire format.
    min_job_experience_years: float | None = Field(default=None, exclude=True)
    query_remote_required: bool = Field(default=False, exclude=True)
    paid_only: bool = False
    avoid_terms: list[str] = Field(default_factory=list)
    prefer_terms: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class CandidateProfile(BaseModel):
    skills: list[str] = Field(default_factory=list)
    role_signals: list[str] = Field(default_factory=list)
    target_roles: list[str] = Field(default_factory=list)
    domains: list[str] = Field(default_factory=list)
    education: list[str] = Field(default_factory=list)
    projects: list[str] = Field(default_factory=list)
    experience: list[str] = Field(default_factory=list)
    evidence: list["CandidateEvidence"] = Field(default_factory=list)
    reviewed: bool = False
    resume_filename: str = ""


class CandidateEvidence(BaseModel):
    kind: Literal["skill", "role", "domain", "education", "project", "experience"]
    value: str
    snippet: str
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


class CandidateProfileUpdate(BaseModel):
    skills: list[str] | None = None
    target_roles: list[str] | None = None
    domains: list[str] | None = None
    reviewed: bool = True

    @model_validator(mode="after")
    def _reject_nul(self) -> "CandidateProfileUpdate":
        _check_no_nul(self.skills)
        _check_no_nul(self.target_roles)
        _check_no_nul(self.domains)
        return self


class MatchEvidence(BaseModel):
    kind: str
    value: str
    detail: str
    weight: float = 0.0


class Match(BaseModel):
    job: Job
    score: float
    status: MatchStatus = "recommended"
    reasons: list[str]
    risks: list[str]
    hard_violations: list[str]
    evidence: list[MatchEvidence] = Field(default_factory=list)


class SyncSummary(BaseModel):
    source_kind: str
    source_key: str
    fetched: int
    inserted: int
    updated: int
    unchanged: int
    closed: int
    missing: int = 0
    run_id: int | None = None


class SearchRequest(BaseModel):
    profile_id: str = "default"
    query: str = ""
    top_k: int = Field(default=10, ge=1, le=50)

    @model_validator(mode="after")
    def _reject_nul(self) -> "SearchRequest":
        _check_no_nul(self.profile_id)
        _check_no_nul(self.query)
        return self


class PreferenceUpdate(BaseModel):
    profile_id: str = "default"
    text: str

    @model_validator(mode="after")
    def _reject_nul(self) -> "PreferenceUpdate":
        _check_no_nul(self.profile_id)
        _check_no_nul(self.text)
        return self


class FeedbackRequest(BaseModel):
    profile_id: str = "default"
    job_id: str
    verdict: Literal["save", "reject", "applied", "interview", "ignore"]
    note: str = ""

    @model_validator(mode="after")
    def _reject_nul(self) -> "FeedbackRequest":
        _check_no_nul(self.profile_id)
        _check_no_nul(self.job_id)
        _check_no_nul(self.note)
        return self
