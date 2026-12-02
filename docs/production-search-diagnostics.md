# Read-only production search diagnostics

Use a read-only PostgreSQL account and the release checkout. Load its DSN into
`DATABASE_URL` using your existing secret workflow. The commands below report
counts only. They never use a provider, read candidate profiles, or initialize
the application store. Keep the query and statement timeout bounded.

## Inventory and eligibility

Run the following in PowerShell from the BoardForge directory. It reports
database-active rows. For parity with the user-facing index, also apply the
deployment's current stale-day cutoff and quarantine configuration. One job
can count in multiple role families. “Explicit fresher” below measures job-side
evidence under a zero-year cap. It does not imply that any particular user is
eligible.

```powershell
$audit = @'
import os
from collections import Counter
import psycopg
from boardforge.enrich import (
    candidate_stage_unverified, extract_fresher_eligibility_evidence,
    extract_job_experience, fresher_excluded,
)
from boardforge.matching import ROLE_PATTERNS, role_evidence
from boardforge.models import Job

counts = {name: Counter() for name in (
    "country", "role", "source", "experience", "workplace", "fresher",
    "stored_numeric_experience_differs_from_current_extractor",
)}
with psycopg.connect(os.environ["DATABASE_URL"]) as connection:
    connection.execute("SET TRANSACTION READ ONLY")
    connection.execute("SET LOCAL statement_timeout = '30s'")
    with connection.cursor(name="boardforge_audit") as cursor:
        cursor.execute("SELECT payload FROM jobs WHERE status = 'active'")
        for (payload,) in cursor:
            job = Job.model_validate(payload)
            country = job.country or "unknown"
            counts["country"][country] += 1
            counts["source"][(country, job.source_kind, job.source_key)] += 1
            counts["workplace"][(country, job.remote_policy)] += 1
            minimum = job.min_experience_years
            counts["experience"][(country, minimum if minimum is not None else "unknown")] += 1
            roles = [role for role in ROLE_PATTERNS if role_evidence(job, role)]
            for role in roles or ["uncategorized"]:
                counts["role"][(country, role)] += 1
            evidence = extract_fresher_eligibility_evidence(job.title, job.description)
            if fresher_excluded(job.description) or (minimum is not None and minimum > 0):
                category = "excluded_or_positive_minimum"
            elif candidate_stage_unverified(job.description):
                category = "enrollment_or_graduation_window_unresolved"
            elif minimum == 0:
                category = "numeric_zero"
            elif evidence and evidence[0] == "explicit":
                category = "explicit_fresher_text"
            elif evidence:
                category = "early_career_only_unresolved"
            else:
                category = "unknown"
            counts["fresher"][(country, category)] += 1
            computed = extract_job_experience(job.title, job.description)
            if computed != (job.min_experience_years, job.max_experience_years):
                counts["stored_numeric_experience_differs_from_current_extractor"][country] += 1
for name, counter in counts.items():
    print(name)
    for label, total in counter.most_common():
        print(label, total)
'@
$audit | python -B -
```

Cohort and fresher-text decisions read the existing posting at query time.
This release needs no metadata updates. The numeric comparison is an audit of
potential stale metadata, including cases where a source explicitly supplied a
value that differs from a text heuristic. Sample disagreements before proposing
an update. If a future metadata repair is needed, dry-run against a snapshot
first and preserve source-provided values and embedding hashes. The regular
`reenrich-index` command constructs the application store and can run startup
migrations, so use the read-only inventory above against production.

## Verification outcomes

1. In the same read-only environment, run
   `python -B -m boardforge.cli diagnose --limit 20`. Use its sanitized
   telemetry for timestamps, stop reasons, cache hits, and usage-ledger context.
   Provider ledger failure counts do not measure candidate validation failures
   or quota denials. A denied request may never create a reservation.
2. For existing captured search responses, count entries in
   `retrieval.relevance_verification.candidate_validation_failures`,
   `quota_denials`, and `provider_failures`. Sum the numeric
   `budget_skipped_candidates` and `deadline_skipped_candidates` fields.
   Count each search once. Batch events and skipped candidate counts have
   different units.
3. For intelligent-agent responses, use the per-search
   `tool_results[].result.retrieval.verification` summary. This release adds
   `candidate_validation_failure_count`, `quota_denial_count`, and
   `provider_failure_count` alongside the budget and deadline counts. Retain
   only aggregates and elapsed times. Do not retain raw queries, profiles,
   provider error bodies, or invitation tokens.
4. If an older response omitted those fields and the saved telemetry lacks the
   breakdown, mark the historical count unavailable. Do not rerun a search to
   recover it.
