"""Chrome comparison check. Emit only stage, counts and IDs."""
from contextlib import redirect_stderr, redirect_stdout
import os
import sys

from scripts.check_browser import LocalSocketAudit, backend, chrome, wait_for


def check(stages):
    import httpx
    from scripts.compare_web import create_comparison_app

    stages.append("startup")
    with backend(create_comparison_app()) as url, httpx.Client(trust_env=False, timeout=30) as client:
        stages.append("http")
        query = dict(question="선한 사마리아인 비유를 알려 주세요", strategy="route")
        path = url + "/v1/compare"
        base = client.post(path, json=query).raise_for_status().json()
        assert not base["matched"] and base["catalog_size"] == 16
        assert base["baseline"] == base["experiment"]
        preview = client.post(path, json=dict(query, include_drafts=True)).raise_for_status().json()
        assert preview["draft_match"] and preview["catalog_size"] == 77
        assert base["baseline"] == preview["baseline"]
        ids = [r["chunk_id"] for r in preview["experiment"]]
        assert ids == [f"krv:LUK:10:{n}-{n+4}" for n in (21, 26, 31, 36)]
        for strategy in ("weighted", "rrf", "expand"):
            result = client.post(path, json=dict(query, include_drafts=True,
                                                 strategy=strategy)).raise_for_status().json()
            assert result["matched"] and result["baseline"] == base["baseline"]
        stages.append("chrome")
        with chrome(client, url) as js:
            wait_for(lambda: js("document.readyState==='complete' && !!document.querySelector('#comparison')"))
            stages.append("page")
            js("document.querySelector('#comparison').open=true")
            assert not js("document.querySelector('#include-drafts').checked")
            js("document.querySelector('#examples button:last-child').click(); true")
            assert js("!!document.querySelector('#question').value")
            for i in range(3):
                stages.append(f"compare-{i}")
                if i:
                    js("document.querySelector('#include-drafts').click(); true")
                js("document.querySelector('button[value=compare]').click(); true")
                wait_for(lambda: js(f"document.querySelectorAll('.comparison-grid').length === {i+1}"))
                assert js("!!document.querySelector('article:last-child .draft-warning')") == (i == 1)
            stages.append("viewer")
            js("document.querySelector('article:nth-child(2) section:last-child a').click(); true")
            assert js("document.querySelector('dialog').open && !!document.querySelector('#verse-text').textContent")
            js("document.querySelector('#close-viewer').click(); true")
            assert js("!document.querySelector('dialog').open")
        return ids


if __name__ == "__main__":
    audit = LocalSocketAudit()
    sys.addaudithook(audit)
    stages = []
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            ids = check(stages)
            if audit.counts["blocked"]:
                raise PermissionError
    except Exception as exc:
        raise SystemExit(f"Comparison check failed ({type(exc).__name__}) {stages} {audit.counts}") from None
    print("Comparison passed", stages, ids, audit.counts)
