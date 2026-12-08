"""Replay the abstract and SPECTER2 comparisons on the archived citation labels."""
import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
try:
    from . import rank
except ImportError:
    import rank

HERE = Path(__file__).resolve().parent

def query_groups(data):
    papers = data['external']
    targets = [d for d in papers if d['target']]
    internal = [q for q in papers if not q['target'] and any(
        d['date'] < q['date'] and d['id'] in q['refs'] for d in targets)]
    return {'original': [data['original'][i] for i in data['title_rows']],
            'internal': internal, 'outside': data['outside']}

def specter_ranks(docs, queries, papers, titles, sample):
    rows = []
    for q, v in zip(queries, titles, strict=True):
        eligible = [i for i,d in enumerate(docs) if d['date'] < q['date']]
        distances = np.linalg.norm(papers[eligible] - v, axis=1)
        order = sorted(zip(distances,eligible),key=lambda item:(item[0],docs[item[1]]['doi']))
        for pos, (_, i) in enumerate(order,1):
            d=docs[i]
            rows.append(dict(sample=sample,query=q['doi'],candidate=d['doi'],
                             target=int(d['target'] and d['id'] in q['refs']),SPECTER2=pos))
    return rows

def run(root=HERE):
    data = json.loads(gzip.decompress((root/'records.json.gz').read_bytes()))
    experiment = json.loads(gzip.decompress((root/'followup.json.gz').read_bytes()))
    ext = data['external']
    groups = query_groups(data)
    query_rows, candidates = [], []
    with np.load(root/'vectors.npz',allow_pickle=False) as base, np.load(root/'followup.npz',allow_pickle=False) as extra:
        terms = [d['terms'] for d in ext]
        enriched_terms = terms.copy()
        enriched_docs = base['external_documents'].copy()
        for change, vec in zip(experiment['added'], extra['added_bge'],strict=True):
            i = change['index']
            d = ext[i]
            if (d['doi'], d['sha256'], bool(d['abstract_words']),d['target']) != (change['doi'],change['original_sha256'],False,True):
                raise ValueError('Abstract manifest disagrees with frozen corpus.')
            enriched_terms[i]=change['terms']
            enriched_docs[i]=vec
        for key, qs in groups.items():
            docs = data['original'] if key=='original' else ext
            by_query = {q['doi']:q for q in qs}
            dv = extra['original_documents' if key=='original' else 'independent_documents']
            specter_conditions = [('original',dv)]
            if key!='original':
                changed=dv.copy()
                changed[[r['index'] for r in experiment['added']]]=extra['added_specter']
                specter_conditions.append(('supplemented',changed))
            for condition, vectors in specter_conditions:
                spec = specter_ranks(docs,qs,vectors,extra[key+'_queries'],key)
                credited = defaultdict(list)
                for r in spec:
                    if r['target']: credited[r['query']].append(r['SPECTER2'])
                if set(by_query)!=set(credited): raise ValueError('Missing citation labels.')
                for q in qs:
                    query_rows.append(dict(sample=key,metadata=condition,query=q['doi'],method='SPECTER2',first=min(credited[q['doi']])))
                candidates.extend(dict(metadata=condition,**r) for r in spec)
            settings = [('original',[d['original_terms'] for d in docs],base['primary_bge'],base['query_bge'])] if key=='original' else [
                ('original',terms,base['external_documents'],base[key+'_queries']),
                ('supplemented',enriched_terms,enriched_docs,base[key+'_queries'])]
            for condition, bag, vectors, titles in settings:
                first, rr = rank.evaluate(key,docs,qs,bag,vectors,titles)
                query_rows.extend(dict(sample=key,metadata=condition,query=r['query'],method=r['method'],first=r['first']) for r in first)
                candidates.extend(dict(metadata=condition,**r) for r in rr)
            for r in query_rows:
                if r['sample']!=key: continue
                q=by_query[r['query']]
                eligible=[d for d in docs if d['target'] and d['date']<q['date'] and d['id'] in q['refs']]
                r['cited_abstract']=int(any((d['original_abstract'] if key=='original' else d['abstract_words']) for d in eligible))
    return query_rows,candidates

def summarize(rows,depth=3):
    groups=defaultdict(list)
    for r in rows:
        for subset in ('all','any' if r['cited_abstract'] else 'none'):
            groups[r['sample'],r['metadata'],r['method'],subset].append(r['first']<=depth)
    return [dict(sample=k[0],metadata=k[1],method=k[2],original_abstract=k[3],n=len(v),hits=sum(v)) for k,v in groups.items()]

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--out',type=Path,help='new folder for query, candidate and summary CSVs')
    args=p.parse_args()
    first,rr=run()
    rows=summarize(first)
    for r in rows:
        if r['original_abstract']=='all': print(f"{r['sample']:8} {r['metadata']:12} {r['method']:9} {r['hits']}/{r['n']}")
    if args.check:
        ref=json.loads(gzip.decompress((HERE/'followup.json.gz').read_bytes()))['verification']
        if len(rr)!=ref['rows'] or rank.rank_digest(rr)!=ref['sha256']: raise ValueError('Candidate ranks differ from the release.')
        print(f"Verified all {len(rr):,} follow-up candidate rows.")
    if args.out:
        args.out.mkdir(parents=True,exist_ok=False)
        for name,records in [('by_query',first),('candidate_ranks',rr),('summary',rows)]:
            rank.write(args.out/(name+'.csv'),records)
