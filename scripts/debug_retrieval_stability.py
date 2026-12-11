import argparse
import hashlib
import json
import math
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from app.rag.retriever import BibleRetriever
from app.rag.bm25_retriever import BM25Retriever
from app.rag.fusion import reciprocal_rank_fusion

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / 'data/evaluation/questions_v3.jsonl'
RESULTS = ROOT / 'data/evaluation/results'
STAGES = {'dense': 'distance', 'bm25': 'score', 'hybrid': 'rrf_score', 'fixed_rrf': 'rrf_score'}


def snapshot(results, score_key):
    return [{'chunk_id': r['chunk_id'], score_key: float(r[score_key])} for r in results]


def compare(before, after, score_key, top_k):
    a = [r['chunk_id'] for r in before]
    b = [r['chunk_id'] for r in after]
    scores_a = {r['chunk_id']: r[score_key] for r in before}
    scores_b = {r['chunk_id']: r[score_key] for r in after}
    common = scores_a.keys() & scores_b.keys()
    deltas = [abs(scores_a[c] - scores_b[c]) for c in common]
    changed = sum(not math.isclose(scores_a[c], scores_b[c], rel_tol=1e-7, abs_tol=1e-8) for c in common)
    return {
        'rank_changed': a != b,
        'candidates_changed': set(a) != set(b),
        'top_k_changed': a[:top_k] != b[:top_k],
        'score_changed': changed > 0,
        'changed_score_count': changed,
        'max_score_delta': max(deltas, default=0.0),
        'removed': sorted(set(a) - set(b)),
        'added': sorted(set(b) - set(a)),
    }


def report(label, pairs, top_k):
    print(f'\n=== {label} ===')
    for stage, score_key in STAGES.items():
        comparisons = [(qid, run, compare(a[stage], b[stage], score_key, top_k)) for qid, run, a, b in pairs]
        print(f'{stage}: comparisons={len(comparisons)}')
        for key in ('rank_changed', 'candidates_changed', 'top_k_changed', 'score_changed'):
            affected = [(qid, run) for qid, run, c in comparisons if c[key]]
            print(f'  {key}: {len(affected)} | questions={sorted({q for q, _ in affected})}')
        print(f"  max_score_delta: {max((c['max_score_delta'] for _, _, c in comparisons), default=0):.12g}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--candidate-k', type=int, default=100)
    parser.add_argument('--rrf-k', type=int, default=20)
    parser.add_argument('--top-k', type=int, default=5)
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    if not (args.repeats >= 2 and args.candidate_k >= args.top_k > 0 and args.rrf_k >= 0):
        parser.error('Invalid repeats or search parameters')
    questions = [json.loads(line) for line in DATASET.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    questions = [q for q in questions if q['split'] == 'dev' and q['answerable']]
    if not questions:
        raise ValueError('No answerable dev questions')
    config = {'candidate_k': args.candidate_k, 'rrf_k': args.rrf_k, 'top_k': args.top_k,
              'dataset_sha256': hashlib.sha256(DATASET.read_bytes()).hexdigest(),
              'chunks_sha256': hashlib.sha256((ROOT / 'data/processed/krv_chunks.jsonl').read_bytes()).hexdigest()}
    previous = None
    if args.compare:
        previous = json.loads(args.compare.read_text(encoding='utf-8'))
        if previous['config'] != config:
            parser.error('Comparison configuration or data hashes differ')
    dense = BibleRetriever(use_local=True)
    bm25 = BM25Retriever()
    records = {q['id']: [] for q in questions}
    fixed = {}
    def fuse(d, b):
        return reciprocal_rank_fusion([d, b], k=args.top_k, rrf_k=args.rrf_k)
    # Warm up once, matching the evaluation runner's first-query warmup.
    q = questions[0]
    fuse(dense.search(question=q['question'], translation_id=q['translation_id'], k=args.candidate_k),
         bm25.search(question=q['question'], translation_id=q['translation_id'], k=args.candidate_k))
    for run in range(args.repeats):
        for q in questions:
            qid = q['id']
            kwargs = {'question': q['question'], 'translation_id': q['translation_id'], 'k': args.candidate_k}
            d, b = dense.search(**kwargs), bm25.search(**kwargs)
            if qid not in fixed:
                fixed[qid] = (d, b)
            records[qid].append({'dense': snapshot(d, 'distance'), 'bm25': snapshot(b, 'score'),
                                  'hybrid': snapshot(fuse(d, b), 'rrf_score'),
                                  'fixed_rrf': snapshot(fuse(*fixed[qid]), 'rrf_score')})
        print(f'Run {run + 1}/{args.repeats} completed ({len(questions)} questions)')
    report('Within process (vs first run)', [(qid, i+1, runs[0], r) for qid, runs in records.items() for i, r in enumerate(runs) if i], args.top_k)
    if previous:
        # Fixed RRF across processes may have different initial inputs. Compare
        # actual retrieval stages only, and separately replay identical saved inputs.
        pairs = []
        for qid, runs in records.items():
            old = previous['records'][qid][0]
            replay = snapshot(fuse(old['dense'], old['bm25']), 'rrf_score')
            for i, r in enumerate(runs):
                pairs.append((qid, i+1, old, {**r, 'fixed_rrf': replay}))
        report('Across processes (fixed_rrf replays saved inputs)', pairs, args.top_k)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"retrieval_stability_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    path.write_text(json.dumps({'config': config, 'repeats': args.repeats, 'records': records}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nSaved: {path}')


if __name__ == '__main__':
    main()
