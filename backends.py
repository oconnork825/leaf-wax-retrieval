"""Model inference and local database adapters used by the accompanying notebook."""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen

import numpy as np


def encode(texts, model, spec, *, queries, cache=None):
    """Use the study's pinned, quantized CPU model and original eight-text batches."""
    import onnxruntime as ort
    from tokenizers import Tokenizer

    directory = Path(cache or Path.home() / '.cache' / 'leaf-wax-retrieval') / model
    directory.mkdir(parents=True, exist_ok=True)
    for name, digest in spec['sha256'].items():
        path = directory / name
        if not path.exists():
            source = 'onnx/' + name if name.endswith('.onnx') else name
            url = f"https://huggingface.co/Xenova/{spec['name']}/resolve/{spec['revision']}/{source}"
            with urlopen(url, timeout=90) as response:
                content = response.read()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f'Download checksum mismatch for {name}')
            with NamedTemporaryFile(dir=directory, delete=False) as temp:
                temp.write(content)
            os.replace(temp.name, path)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Cached file has a different checksum: {path}')

    tokenizer = Tokenizer.from_file(str(directory / 'tokenizer.json'))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding(pad_id=0, pad_token='[PAD]')
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(directory / 'model_quantized.onnx'),
                                   sess_options=options, providers=['CPUExecutionProvider'])
    prefix = ''
    if model == 'e5':
        prefix = 'query: ' if queries else 'passage: '
    elif model == 'bge' and queries:
        prefix = 'Represent this sentence for searching relevant passages: '

    batches = []
    for start in range(0, len(texts), 8):
        tokens = tokenizer.encode_batch([prefix + t for t in texts[start:start + 8]])
        ids = np.asarray([t.ids for t in tokens], dtype=np.int64)
        mask = np.asarray([t.attention_mask for t in tokens], dtype=np.int64)
        inputs = {'input_ids': ids, 'attention_mask': mask, 'token_type_ids': np.zeros_like(ids)}
        hidden = session.run(None, {k.name: inputs[k.name] for k in session.get_inputs()})[0]
        if model == 'bge':
            pooled = hidden[:, 0, :]
        else:
            pooled = (hidden * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1)[:, None]
        batches.append((pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).astype('float32'))
    return np.concatenate(batches)


def database_orders(documents, questions, k=5):
    """Insert fixed vectors and issue live cosine searches to each local engine."""
    import sqlite3
    import sqlite_vec
    import lancedb
    import pyarrow as pa
    from qdrant_client import QdrantClient, models

    n, width = documents.shape
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        sql = sqlite3.connect(root / 'papers.sqlite')
        client = QdrantClient(path=str(root / 'qdrant'))
        try:
            sql.enable_load_extension(True)
            sqlite_vec.load(sql)
            sql.execute(f'CREATE VIRTUAL TABLE papers USING vec0(v float[{width}] distance_metric=cosine)')
            sql.executemany('INSERT INTO papers(rowid,v) VALUES (?,?)',
                            [(i+1, row.tobytes()) for i, row in enumerate(documents)])
            sql.commit()
            client.create_collection('papers', vectors_config=models.VectorParams(
                size=width, distance=models.Distance.COSINE))
            client.upsert('papers', points=[models.PointStruct(id=i+1, vector=row.tolist())
                                           for i, row in enumerate(documents)], wait=True)
            lance = lancedb.connect(str(root / 'lance'))
            vectors = pa.FixedSizeListArray.from_arrays(pa.array(documents.ravel()), width)
            table = lance.create_table('papers', pa.table({'id': np.arange(1, n+1), 'vector': vectors}))

            orders = {'sqlite-vec': [], 'Qdrant Local': [], 'LanceDB': []}
            for query in questions:
                matches = sql.execute('SELECT rowid FROM papers WHERE v MATCH ? AND k=? ORDER BY distance',
                                      (query.tobytes(), k))
                orders['sqlite-vec'].append([i-1 for (i,) in matches])
                matches = client.query_points('papers', query=query.tolist(), limit=k,
                                              with_payload=False, with_vectors=False).points
                orders['Qdrant Local'].append([point.id-1 for point in matches])
                matches = table.search(query).distance_type('cosine').select(['id', '_distance']).limit(k).to_list()
                orders['LanceDB'].append([row['id']-1 for row in matches])
            return {name: np.asarray(rows) for name, rows in orders.items()}
        finally:
            client.close()
            sql.close()
