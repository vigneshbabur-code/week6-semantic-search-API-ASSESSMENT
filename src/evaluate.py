EVAL_SET = [
    ("annual leave days", "leave_policy.pdf", 1),
    ("carry over unused leave", "leave_policy.pdf", 2),
    ("sick leave medical note", "leave_policy.pdf", 3),
    ("leave policy section 4", "leave_policy.pdf", 4),
    ("rotate API keys", "security_guide.pdf", 1),
    ("MFA production console", "security_guide.pdf", 2),
    ("AES-256 backup encryption", "security_guide.pdf", 3),
    ("security audit controls", "security_guide.pdf", 4),
    ("acknowledge P1 alerts", "incident_sop.pdf", 1),
    ("bridge call escalation", "incident_sop.pdf", 2),
    ("postmortem within 48 hours", "incident_sop.pdf", 3),
    ("incident response notes", "incident_sop.pdf", 4),
    ("laptop SSO onboarding", "onboarding.docx", 1),
    ("PgBouncer pool saturation", "runbook.txt", 1),
    ("EXPLAIN ANALYZE queries", "runbook.txt", 1),
]


def evaluate_retriever(search_fn, k_max: int = 5) -> dict:
    hits = {1: 0, 3: 0, 5: 0}
    rr_sum = 0.0
    for query, exp_src, exp_page in EVAL_SET:
        results = search_fn(query, k_max)
        rank = None
        for idx, item in enumerate(results, start=1):
            if item["source"] == exp_src and item["page"] == exp_page:
                rank = idx
                break
        if rank is not None:
            rr_sum += 1.0 / rank
            for k in (1, 3, 5):
                if rank <= k:
                    hits[k] += 1
    n = len(EVAL_SET)
    return {
        "hit@1": round(hits[1] / n, 2),
        "hit@3": round(hits[3] / n, 2),
        "hit@5": round(hits[5] / n, 2),
        "mrr": round(rr_sum / n, 2),
    }