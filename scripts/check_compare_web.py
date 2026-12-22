"""Chrome comparison check. Emit only stage, counts and IDs."""
from contextlib import redirect_stderr, redirect_stdout
import os
import sys

from scripts.check_browser import LocalSocketAudit, backend, chrome, wait_for


def check(stages, generate=False):
    import httpx
    from scripts.compare_web import create_comparison_app

    stages.append("startup")
    app = create_comparison_app()
    with backend(app) as url, httpx.Client(trust_env=False, timeout=30) as client:
        stages.append("http")
        query = dict(question="선한 사마리아인 비유를 알려 주세요", strategy="route")
        path = url + "/v1/compare"
        base = client.post(path, json=dict(query, include_drafts=False)).raise_for_status().json()
        approved = app.state.mapping[False]
        full = app.state.mapping[True]
        assert base["catalog_size"] == len(approved.labels)
        assert base["matched"] == ("samaritan" in approved.labels)
        if not base["matched"]:
            assert base["baseline"] == base["experiment"]
        preview = client.post(path, json=query).raise_for_status().json()
        assert preview["draft_match"] == ("samaritan" in full.drafts)
        assert preview["catalog_size"] == len(full.labels)
        assert base["baseline"] == preview["baseline"]
        ids = [r["chunk_id"] for r in preview["experiment"]]
        assert ids == [f"krv:LUK:10:{n}-{n+4}" for n in (21, 26, 31, 36)]
        exact = client.post(path, json=dict(query, event_context=True)).raise_for_status().json()
        assert exact["experiment"] == preview["experiment"] and exact["context_status"] == "restored"
        assert [r["chunk_id"] for r in exact["restored"]] == ["krv:LUK:10:25-37"]
        assert exact["restored"][0]["source_chunk_ids"] == ids
        if base["matched"]:
            assert base["experiment"] == preview["experiment"]
        for strategy in ("weighted", "rrf", "expand"):
            result = client.post(path, json=dict(query, include_drafts=True,
                                                 strategy=strategy)).raise_for_status().json()
            assert result["matched"] and result["baseline"] == base["baseline"]
        stages.append("chrome")
        with chrome(client, url) as js:
            wait_for(lambda: js("document.readyState==='complete' && !!document.querySelector('#comparison')"))
            stages.append("page")
            assert js("document.querySelector('#scope').value === 'all'")
            assert js("document.querySelector('#strategy').value === 'auto'")
            js("document.querySelector('#examples button:last-child').click(); true")
            assert js("!!document.querySelector('#question').value")
            js("document.querySelector('#strategy').value='route';"
               "document.querySelector('#strategy').dispatchEvent(new Event('change')); true")
            for i in range(3):
                stages.append(f"compare-{i}")
                js(f"document.querySelector('#scope').selectedIndex={i % 2}")
                js("document.querySelector('button[value=compare]').click(); true")
                wait_for(lambda: js(f"document.querySelectorAll('.comparison-grid').length === {i+1}"))
                expected = base if i == 1 else preview
                assert js("!!document.querySelector('article:last-child .draft-warning')") == expected["draft_match"]
                assert js(f"document.querySelector('article:last-child p').textContent.includes('{expected['catalog_size']}건')")
            stages.append("viewer")
            assert js("document.querySelector('article:last-child .event-context a').textContent.includes('25–37')")
            js("document.querySelector('article:last-child .event-context a').click(); true")
            assert js("document.querySelector('#verse-text').textContent.split('\\n').length === 13")
            js("document.querySelector('#close-viewer').click(); true")
            js("document.querySelector('article:last-child section:last-child a').click(); true")
            assert js("document.querySelector('dialog').open && !!document.querySelector('#verse-text').textContent")
            js("document.querySelector('#close-viewer').click(); true")
            assert js("!document.querySelector('dialog').open")
            if generate:
                stages.append("auto")
                js("document.querySelector('#strategy').value='auto';"
                   "document.querySelector('#strategy').dispatchEvent(new Event('change'));"
                   "document.querySelector('button[value=compare]').click(); true")
                wait_for(lambda: js("document.querySelector('form').getAttribute('aria-busy') === 'false'"), 45)
                assert js("document.querySelector('article:last-child .auto-route').textContent.includes('가중 RRF')")
                assert js("document.querySelector('article:last-child .event-context a').textContent.includes('25–37')")
                stages.append("generate")
                js("document.querySelector('button[value=experiment]').click(); true")
                wait_for(lambda: js("document.querySelector('form').getAttribute('aria-busy') === 'false'"), 45)
                assert js("document.querySelectorAll('article:last-child .retrieved a').length === 5")
                assert js("document.querySelector('article:last-child .auto-route').textContent.includes('가중 RRF')")
                assert js("document.querySelector('article:last-child .event-context a').textContent.includes('25–37')")
                assert js("!!document.querySelector('article:last-child .draft-warning')") == preview["draft_match"]
                rows = client.get(url + "/v1/metrics").json()["requests"]
                status = next(r["outcome"] for r in rows if r["path"] == "/v1/experiment/ask")
                assert status in ("answered", "abstained")
                stages.append(status)
                if status == "abstained":
                    assert js("!!document.querySelector('article:last-child .abstention-reason')")
                    stages.append("citation_rejected" if js(
                        "document.querySelector('article:last-child .abstention-reason').textContent.includes('검증')"
                    ) else "no_citations")
                cited = js("document.querySelectorAll('article:last-child > ul a').length")
                assert bool(cited) == (status == "answered")
                stages.append(cited)
                stages.append("reference")
                js("document.querySelector('#question').value='선한 사마리아인 비유를 알려주세요';"
                   "document.querySelector('#strategy').value='reference';"
                   "document.querySelector('#strategy').dispatchEvent(new Event('change')); true")
                assert js("document.querySelector('#scope').disabled && document.querySelector('#event-context').disabled")
                for button in ("compare", "experiment"):
                    js(f"document.querySelector('button[value={button}]').click(); true")
                    wait_for(lambda: js("document.querySelector('form').getAttribute('aria-busy') === 'false'"), 45)
                    assert js("document.querySelector('article:last-child .reference-hint').textContent.includes('10:30–37')")
                    assert js("!document.querySelector('article:last-child .event-context')")
                    assert js("document.querySelector('#scope').disabled")
                    selector = ".comparison-grid section:last-child" if button == "compare" else ".retrieved"
                    assert js(f"document.querySelectorAll('article:last-child {selector} a').length === 5")
                js("document.querySelector('#strategy').value='route';"
                   "document.querySelector('#strategy').dispatchEvent(new Event('change')); true")
                assert js("!document.querySelector('#scope').disabled && !document.querySelector('#event-context').disabled")
        return ids


if __name__ == "__main__":
    audit = LocalSocketAudit()
    sys.addaudithook(audit)
    stages = []
    try:
        with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
            ids = check(stages, generate="--generate" in sys.argv)
            if audit.counts["blocked"]:
                raise PermissionError
    except Exception as exc:
        raise SystemExit(f"Comparison check failed ({type(exc).__name__}) {stages} {audit.counts}") from None
    print("Comparison passed", stages, ids, audit.counts)
