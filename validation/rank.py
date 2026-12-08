"""Recalculate the leaf-wax metadata controls, encoder comparisons and independent validation.
Run python validation/rank.py --out NEW_DIRECTORY for individual rankings and summaries.
"""
import argparse,csv,gzip,hashlib,json,math,re
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def tokens(text):
    return re.findall(r'[^\W_]+',text.lower())
def bm25(title,counts):
    lengths=np.array([sum(c.values()) for c in counts])
    adjust=1.2*(.25+.75*lengths/lengths.mean())
    scores=np.zeros(len(counts))
    for term in tokens(title):
        f=np.array([c.get(term,0) for c in counts]); n=np.count_nonzero(f)
        scores+=np.log1p((len(f)-n+.5)/(n+.5))*f*2.2/(f+adjust)
    return scores
def ordering(scores,dois):
    return sorted(range(len(scores)),key=lambda i:(-scores[i],dois[i]))
def evaluate(name,docs,queries,terms,document_vectors,query_vectors,model='BGE'):
    first=[];ranks=[]
    for q,v in zip(queries,query_vectors,strict=True):
        ix=[i for i,d in enumerate(docs) if d['date']<q['date']]
        ds=[docs[i] for i in ix];dois=[d['doi'] for d in ds]
        labeled={i for i,d in enumerate(ds) if d['target'] and d['id'] in q['refs']}
        if not labeled:raise ValueError('Query has no eligible citation: '+q['doi'])
        orders={model:ordering(document_vectors[ix]@v,dois),'BM25':ordering(bm25(q['title'],[terms[i] for i in ix]),dois)}
        positions={m:{k:j for j,k in enumerate(order,1)} for m,order in orders.items()}
        if model=='BGE':
            scores=[Fraction(1,60+positions[model][k])+Fraction(1,60+positions['BM25'][k]) for k in range(len(ds))]
            positions['Hybrid']={k:j for j,k in enumerate(ordering(scores,dois),1)}
        for method,rr in positions.items():
            relevant=sorted(rr[j] for j in labeled)
            sites=sorted({ds[j]['site'] for j in labeled if ds[j].get('site')})
            k=min(3,len(ds));miss=math.comb(len(ds)-len(labeled),k)/math.comb(len(ds),k)
            first.append(dict(sample=name,query=q['doi'],method=method,pool=len(ds),targets=len(labeled),first=relevant[0],
                recall3=sum(j<=3 for j in relevant)/len(labeled),recall5=sum(j<=5 for j in relevant)/len(labeled),
                random3=1-miss,sites='|'.join(sites)))
        for j,d in enumerate(ds):
            ranks.append(dict(sample=name,query=q['doi'],candidate=d['doi'],target=int(j in labeled),**{m:rr[j] for m,rr in positions.items()}))
    return first,ranks
def summarize(rows):
    groups=defaultdict(list)
    for r in rows:groups[r['sample'],r['method']].append(r)
    def mean(g,k):return sum(r[k] for r in g)/len(g)
    return [dict(sample=k[0],method=k[1],queries=len(g),hit1=sum(r['first']==1 for r in g),hit3=sum(r['first']<=3 for r in g),hit5=sum(r['first']<=5 for r in g),mean_recall3=mean(g,'recall3'),mean_recall5=mean(g,'recall5'),mrr=sum(1/r['first'] for r in g)/len(g),random3=mean(g,'random3')) for k,g in groups.items()]
def run():
    data=json.loads(gzip.decompress((HERE/'records.json.gz').read_bytes()))
    old=data['original']; q=[old[i] for i in data['title_rows']]
    first=[];ranks=[]
    def add(*args,**kwargs):
        a,b=evaluate(*args,**kwargs);first.extend(a);ranks.extend(b)
    with np.load(HERE/'vectors.npz',allow_pickle=False) as a:
        terms=[d['original_terms'] for d in old]
        for key in ('bge','minilm','e5'):
            add('Published titles, '+key,old,q,terms,a['primary_'+key],a['query_'+key],{'minilm':'MiniLM','e5':'E5','bge':'BGE'}[key])
        for k in ('original','cross'):
            tk='title' if k=='original' else 'cross_title'
            for setting in ('full','matched','title only'):
                mask=np.array([setting=='full' or (setting=='matched' and d['original_abstract'] and d['cross_abstract']) for d in old])
                t=[d[k+'_terms'] if keep else Counter(tokens(d[tk])) for d,keep in zip(old,mask)]
                vec=np.where(mask[:,None],a[k],a[k+'_titles'])
                add(k+' '+setting,old,q,t,vec,a['query_bge'])
        ext=data['external']; seed=[d for d in ext if d['target']]
        internal=[q for q in ext if not q['target'] and any(d['date']<q['date'] and d['id'] in q['refs'] for d in seed)]
        for key,qs in [('internal',internal),('outside',data['outside'])]:
            add('Independent '+key,ext,qs,[d['terms'] for d in ext],a['external_documents'],a[key+'_queries'])
    primary=[r for r in first if r['sample']=='Published titles, bge']
    sites=sorted({s for r in primary for s in r['sites'].split('|') if s})
    exclusions=[]
    for site in sites:
        kept=[r for r in primary if site not in r['sites'].split('|')]
        for r in summarize(kept):exclusions.append(dict(excluded_site=site,**r))
    return first,ranks,summarize(first),exclusions
def write(path,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def rank_digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':')).encode()).hexdigest()

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,help='new directory for readable tables and complete rankings')
    p.add_argument('--check',action='store_true',help='verify each candidate rank against the release')
    args=p.parse_args()
    data=json.loads(gzip.decompress((HERE/'records.json.gz').read_bytes()))
    first,ranks,summary,sites=run()
    for r in summary:print(f"{r['sample']:24} {r['method']:7} {r['hit3']:2}/{r['queries']} within first three")
    if args.check:
        expected=data['verification']
        if len(ranks)!=expected['rows'] or rank_digest(ranks)!=expected['sha256']:
            raise ValueError('Validation ranks differ from the archived reference.')
        print(f"Verified {len(ranks):,} candidate rows across the revised analyses.")
    if args.out:
        args.out.mkdir(exist_ok=False,parents=True)
        for n,rows in [('by_query',first),('candidate_ranks',ranks),('summary',summary),('site_exclusions',sites),('external_selection',data['frame']),('crossref_check',data['crossref_check'])]:
            write(args.out/(n+'.csv'),rows)
        (args.out/'exclusions.json').write_text(json.dumps(data['exclusions'],ensure_ascii=False))
        write(args.out/'original_sources.csv',[{k:d[k] for k in ('site','doi','title')} for d in data['original'] if d['target']])
