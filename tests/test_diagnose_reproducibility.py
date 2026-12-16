from scripts.diagnose_reproducibility import group, reason, verdict


def test_group_compares_complete_payload_without_returning_content():
    values = []
    a = {"answer": "a", "quotes": ["x"]}
    b = {"answer": "a", "quotes": ["y"]}
    assert [group(values, p) for p in (a, b, dict(a))] == [1, 2, 1]


def test_distinguish_abstention_reasons():
    row = dict(status="abstained")
    chunks = [dict(text="abc")]
    assert reason(row, dict(source_ids=[]), chunks, str.strip) == "no_sources"
    output = dict(source_ids=[1], evidence=[dict(source_id=1, quote="xyz")])
    assert reason(row, output, chunks, str.strip) == ["quote_mismatch"]
    output["evidence"] = []
    assert reason(row, output, chunks, str.strip) == ["missing_evidence"]


def test_verdict_distinguishes_invalid_missing_and_failed():
    assert verdict({}) == "ungraded"
    assert verdict(dict(verdict=None)) == "invalid"
    assert verdict(dict(verdict=dict(complete=False, relevant=True, supported=False))) == "100"
