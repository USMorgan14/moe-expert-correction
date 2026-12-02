"""Download MMLU-Pro's test split (TIGER-Lab/MMLU-Pro, MIT license) as JSON through Hugging Face's datasets-server.

Standard library only. Writes <out_dir>/test.json: a list of rows with question_id, question, options, answer,
answer_index, cot_content, category and src.

    py -3.13 -I tools/fetch_mmlu_pro.py E:/llama.cpp-killtests/bench-data/mmlu-pro
"""
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

API = 'https://datasets-server.huggingface.co/rows'
PAGE = 100
FIELDS = ('question_id', 'question', 'options', 'answer', 'answer_index', 'cot_content', 'category', 'src')


def fetch(offset):
    q = urllib.parse.urlencode({'dataset': 'TIGER-Lab/MMLU-Pro', 'config': 'default', 'split': 'test',
                                'offset': offset, 'length': PAGE})
    req = urllib.request.Request(f'{API}?{q}', headers={'User-Agent': 'benchmark-fetch/1.0'})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except urllib.error.URLError:
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError(f'giving up on offset {offset}')


def main():
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    rows, total, offset = [], None, 0
    while total is None or offset < total:
        page = fetch(offset)
        total = page['num_rows_total']
        for r in page['rows']:
            if r.get('truncated_cells'):
                raise RuntimeError(f"row {r['row_idx']} has truncated cells {r['truncated_cells']}")
            rows.append({k: r['row'][k] for k in FIELDS})
        offset += PAGE
        time.sleep(0.25)
    ids = [r['question_id'] for r in rows]
    if len(rows) != total or len(set(ids)) != total:
        raise RuntimeError(f'got {len(rows)} rows, {len(set(ids))} distinct ids, expected {total}')
    path = os.path.join(out_dir, 'test.json')
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False)
    print(f'{len(rows)} rows, {os.path.getsize(path):,} bytes -> {path}')


if __name__ == '__main__':
    main()
