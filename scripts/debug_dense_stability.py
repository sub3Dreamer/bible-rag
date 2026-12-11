"""Compare exact cosine search and Chroma ANN without modifying the index."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import chromadb
import numpy as np
from app.rag.local_embeddings import LocalE5Embeddings

ROOT = Path(__file__).resolve().parents[1]
KS = (5, 10, 100)


def digest(array):
    return hashlib.sha256(np.asarray(array, dtype='<f4').tobytes()).hexdigest()


def ids_at(rows, k):
    return [row['chunk_id'] for row in rows[:k]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--collection', default='bible_krv_e5_small_ef500')
    parser.add_argument('--compare', type=Path)
    args = parser.parse_args()
    dataset = ROOT / 'data/evaluation/questions_v3.jsonl'
    questions = [json.loads(line) for line in dataset.read_text(encoding='utf-8').splitlines() if line.strip()]
    questions = [q for q in questions if q['split'] == 'dev' and q['answerable']]
    if not questions or any(q['translation_id'] != 'krv' for q in questions):
        raise ValueError('Expected nonempty KRV dev set')
    client = chromadb.PersistentClient(path=str(ROOT / 'data/chroma_local'))
    collection = client.get_collection(name=args.collection)
    config = collection.configuration
    print('Collection configuration:', config)
    space = (config.get('hnsw') or {}).get('space') or (collection.metadata or {}).get('hnsw:space')
    
    if space not in ('cosine', 'l2'):
        raise ValueError(f'Unsupported distance metric: {space!r}')
    print(f'Distance metric: {space}')

    where = {'translation_id': 'krv'}
    data = collection.get(where=where, include=['embeddings', 'metadatas'])
    order = sorted(range(len(data['ids'])), key=lambda i: data['ids'][i])
    ids = [data['ids'][i] for i in order]
    vectors = np.asarray(data['embeddings'], dtype=np.float32)[order]
    if len(ids) < max(KS) or not np.isfinite(vectors).all():
        raise ValueError('Insufficient or invalid stored vectors')
    if any(data['metadatas'][i].get('chunk_id') != data['ids'][i] for i in order):
        raise ValueError('Collection IDs differ from chunk IDs')

    matrix = vectors.astype(np.float64)

    if space == 'cosine':
        norms = np.linalg.norm(matrix, axis=1)

        if np.any(norms == 0):
            raise ValueError('Zero stored vector')

        matrix /= norms[:, None]    
    
    signature = {'collection': args.collection, 'collection_id': str(collection.id),
                 'configuration': config, 'dataset_sha256': hashlib.sha256(dataset.read_bytes()).hexdigest(),
                 'ids_sha256': hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                 'vectors_sha256': digest(vectors), 'count': len(ids), 'dimension': vectors.shape[1]}
    print('Signature:', signature)
    old = None
    if args.compare:
        old = json.loads(args.compare.read_text(encoding='utf-8'))
        if old['signature'] != signature:
            raise ValueError('Dataset or collection signature changed; comparison aborted')
    embeddings = LocalE5Embeddings()
    embeddings.embed_query(questions[0]['question'])
    records = {}
    for q in questions:
        query = np.asarray(embeddings.embed_query(q['question']), dtype=np.float32)
        if query.shape != (vectors.shape[1],) or not np.isfinite(query).all() or not np.linalg.norm(query):
            raise ValueError('Invalid query vector')
        t = perf_counter()

        query64 = query.astype(np.float64)

        if space == 'cosine':
            distances = 1 - matrix @ (
                query64 / np.linalg.norm(query64)
            )
        elif space == 'l2':
            distances = np.sum(
                (matrix - query64) ** 2,
                axis=1,
            )        

        ranked = np.argsort(distances, kind='stable')[:max(KS)]
        exact = [{'chunk_id': ids[i], 'distance': float(distances[i])} for i in ranked]
        exact_ms = (perf_counter() - t) * 1000
        ann, ann_ms, recalls, missing = {}, {}, {}, {}
        for k in KS:
            t = perf_counter()
            result = collection.query(query_embeddings=[query.tolist()], where=where, n_results=k, include=['distances'])
            ann_ms[str(k)] = (perf_counter() - t) * 1000
            rows = [{'chunk_id': i, 'distance': float(d)} for i, d in zip(result['ids'][0], result['distances'][0])]
            if len(rows) != k or len(set(ids_at(rows, k))) != k:
                raise ValueError(f'Unexpected ANN result count: {q["id"]}, k={k}')
            ann[str(k)] = rows
            expected = set(ids_at(exact, k))
            actual = set(ids_at(rows, k))
            recalls[str(k)] = len(expected & actual) / k
            missing[str(k)] = sorted(expected - actual)
        records[q['id']] = {'query_sha256': digest(query), 'query_vector': query.tolist(), 'exact': exact,
                            'ann': ann, 'ann_recall': recalls, 'missing': missing,
                            'exact_ms': exact_ms, 'ann_ms': ann_ms}
        print(q['id'], ' '.join(f'Recall@{k}={recalls[str(k)]:.3f}' for k in KS))
    summary = {str(k): float(np.mean([r['ann_recall'][str(k)] for r in records.values()])) for k in KS}
    print('Mean ANN recall:', summary)
    comparison = None
    if old:
        if set(old['records']) != set(records):
            raise ValueError('Question IDs changed')
        comparison = {'query_hash_changed': [], 'exact_rank_changed': {str(k): [] for k in KS},
                      'ann_rank_changed': {str(k): [] for k in KS}, 'max_query_delta': 0.0}
        for qid, r in records.items():
            prev = old['records'][qid]
            if r['query_sha256'] != prev['query_sha256']:
                comparison['query_hash_changed'].append(qid)
            comparison['max_query_delta'] = max(comparison['max_query_delta'], float(np.max(np.abs(np.asarray(r['query_vector']) - prev['query_vector']))))
            for k in KS:
                if ids_at(r['exact'], k) != ids_at(prev['exact'], k):
                    comparison['exact_rank_changed'][str(k)].append(qid)
                if ids_at(r['ann'][str(k)], k) != ids_at(prev['ann'][str(k)], k):
                    comparison['ann_rank_changed'][str(k)].append(qid)
        print('Cross-process comparison:', json.dumps(comparison, ensure_ascii=False, indent=2))
    out = ROOT / 'data/evaluation/results' / f'dense_stability_{datetime.now():%Y%m%d_%H%M%S_%f}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'signature': signature, 'summary': summary, 'records': records, 'comparison': comparison}, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Saved:', out)


if __name__ == '__main__':
    main()
