import asyncio

import pytest

from boardforge.agent import JobAgent
from boardforge.confidence import parse_query_intent
from boardforge.enrich import extract_fresher_eligibility_evidence
from boardforge.matching import rank_jobs
from boardforge.models import CandidateProfile, Job, Match, Preferences
from boardforge.preferences import effective_search_preferences, preserve_search_constraints
from boardforge.relevance import RelevanceVerifier, verification_cache_key
from boardforge.store import Store


SAVED = Preferences(countries=["India"], max_required_experience_years=0)
AI = "Entry-level AI/ML engineer jobs in India for fresh graduates"
CV = "Computer vision engineer or deep learning engineer jobs in India with no prior work experience"
BACKEND = "Python backend developer jobs in India for freshers"
QA = "Software QA engineer or automation testing jobs in India for fresh graduates"
REMOTE = "Remote AI or machine learning engineer jobs available to fresh graduates based in India"
SENIOR = "Senior engineering manager jobs requiring 8 years of experience"


def make_job(id, title, *, years=0, workplace="remote", country="India", description="Build machine learning models."):
    return Job(source_kind="test", source_key="acceptance", external_id=id, title=title,
               company="Fixture", country=country, remote_policy=workplace,
               min_experience_years=years, description=description)


@pytest.mark.parametrize(("query", "roles", "cap", "floor", "onsite"), [
    (AI, {"AI/ML"}, 0, None, True),
    (CV, {"Computer Vision", "AI/ML"}, 0, None, True),
    (BACKEND, {"Backend"}, 0, None, True),
    (QA, {"QA"}, 0, None, True),
    (REMOTE, {"AI/ML"}, 0, None, False),
    (SENIOR, set(), None, 8, True),
    ("", set(), 0, None, True),
])
def test_acceptance_query_filters(query, roles, cap, floor, onsite):
    prefs = effective_search_preferences(SAVED, query)
    assert set(prefs.roles) == roles
    assert prefs.countries == ["India"]
    assert prefs.max_required_experience_years == cap
    assert prefs.min_job_experience_years == floor
    assert prefs.onsite_ok is onsite
    assert not (parse_query_intent(prefs, query).specific_terms & {
        "fresh", "graduates", "fresher", "india", "available", "based",
    })


def test_one_turn_override_and_personalized_restoration(tmp_path):
    store = Store(str(tmp_path / "preferences.db"))
    store.save_preferences("u", SAVED)
    store.save_candidate_profile("u", CandidateProfile(reviewed=True, target_roles=["Backend"]))
    agent = JobAgent(store)
    result = asyncio.run(agent.search_jobs("u", "Backend jobs in India requiring up to 2 years of experience"))
    assert result.data["search_filters"]["max_required_experience_years"] == 2
    assert "max_required_experience_years" in result.data["search_filters"]["temporary_overrides"]
    restored = asyncio.run(agent.recommend_jobs("u"))
    assert restored.data["search_filters"]["max_required_experience_years"] == 0
    assert restored.data["search_filters"]["temporary_overrides"] == []
    assert store.load_preferences("u") == SAVED


@pytest.mark.parametrize("stage", ["fresh graduates", "new graduates", "freshers", "entry-level"])
def test_applicant_stage_and_geography_are_not_occupational_terms(stage):
    query = f"Backend developer jobs in Bangalore for {stage}"
    prefs = effective_search_preferences(SAVED, query)
    assert prefs.locations == ["Bengaluru"]
    assert prefs.max_required_experience_years == 0
    assert not parse_query_intent(prefs, query).specific_terms


def test_rewrites_preserve_floors_ceilings_and_remote():
    plain = "Engineering manager jobs"
    prefs = preserve_search_constraints(SAVED, SENIOR, effective_search_preferences(SAVED, plain),
                                        refined_query=plain)
    assert prefs.max_required_experience_years is None
    assert prefs.min_job_experience_years == 8
    jobs = [make_job(str(years), "Engineering Manager", years=years) for years in (3, 8)]
    assert [m.job.external_id for m in rank_jobs(jobs, prefs, plain)] == ["8"]
    rewritten = "Onsite-only AI engineer jobs in USA requiring up to 5 years of experience"
    remote = preserve_search_constraints(SAVED, REMOTE, effective_search_preferences(SAVED, rewritten),
                                         refined_query=rewritten)
    assert remote.countries == ["India"] and remote.remote_ok and not remote.onsite_ok
    assert remote.max_required_experience_years == 0


class DirectVerifier:
    enabled = True
    model = "fixture"

    def __init__(self):
        self.count = 0

    async def verify_batch(self, payload):
        self.count += len(payload["candidates"])
        return {"judgments": [
            {"candidate_ref": item["candidate_ref"], "relevance": "direct",
             "evidence_ids": ["E001"], "reasoning": "Direct duties."}
            for item in payload["candidates"]
        ]}


def test_remote_retrieval_and_verifier_protection(tmp_path):
    query = "Remote-only AI engineer jobs in India"
    prefs = effective_search_preferences(SAVED, query)
    jobs = [
        make_job(mode, "AI Engineer", workplace=mode,
                 description="Build production inference systems for machine learning.")
        for mode in ("remote", "onsite", "hybrid", "unknown")
    ]
    jobs.append(make_job("foreign", "AI Engineer", country="USA"))
    store = Store(str(tmp_path / "remote.db"))
    store.upsert_source_jobs("test", "acceptance", jobs)
    assert {j.external_id for j in store.candidate_jobs("AI", preferences=prefs)} == {"remote", "unknown"}
    candidates = [Match(job=j, score=1, reasons=[], risks=[], hard_violations=[]) for j in jobs]
    provider = DirectVerifier()
    verifier = RelevanceVerifier(store, provider=provider, enabled=True)
    verified, _ = asyncio.run(verifier.verify_matches(candidates, intent=query, preferences=prefs, rejected_ids=set()))
    assert {m.job.external_id for m in verified if m.status == "recommended"} == {"remote"}
    assert next(m for m in verified if m.job.external_id == "unknown").status == "needs_verification"
    assert provider.count == 1
    soft = effective_search_preferences(SAVED, "AI engineer jobs in India, preferably remote")
    assert soft.remote_ok and soft.onsite_ok


@pytest.mark.parametrize("description", [
    "Must be currently enrolled in a degree program.",
    "Only candidates graduating in 2027 can apply.",
    "Fresh graduates are not eligible.",
    "Requires 2 years of professional experience.",
])
def test_new_grad_title_cannot_override_description(description):
    assert extract_fresher_eligibility_evidence("New Grad Software Engineer", description) is None


def test_experience_and_candidate_stage_are_protected_before_verification(tmp_path):
    store = Store(str(tmp_path / "missing.db"))
    provider = DirectVerifier()
    verifier = RelevanceVerifier(store, provider=provider, enabled=True)
    for query, job in [
        (SENIOR, make_job("unknown", "Engineering Manager", years=None)),
        (SENIOR, make_job("low", "Engineering Manager", years=3)),
        (AI, make_job("intern", "AI Engineer Intern", description="Must be currently enrolled in a degree program.")),
    ]:
        prefs = effective_search_preferences(SAVED, query)
        matches, _ = asyncio.run(verifier.verify_matches(
            [Match(job=job, score=1, reasons=[], risks=[], hard_violations=[])],
            intent=query, preferences=prefs, rejected_ids=set(),
        ))
        assert not any(m.status == "recommended" for m in matches)
    assert provider.count == 0
    same_job = make_job("same", "Engineering Manager")
    assert verification_cache_key(same_job, "manager", Preferences(), "fixture") != verification_cache_key(
        same_job, "manager", Preferences(min_job_experience_years=8), "fixture",
    )
