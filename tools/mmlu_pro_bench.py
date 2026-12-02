"""MMLU-Pro against a running llama-server: zero-shot, brief chain of thought, greedy decoding. Standard library only.

  select  pick N questions per category (fixed seed), interleaved so any prefix covers every category
  run     ask the selected questions one at a time; appends one JSON line per question, so a stopped run resumes
  score   accuracy per configuration, paired-bootstrap intervals against a reference, per-category table

    py -3.13 -I tools/mmlu_pro_bench.py select --data test.json --per-category 100 --seed 1 --out selection.json
    py -3.13 -I tools/mmlu_pro_bench.py run --data test.json --select selection.json --url http://127.0.0.1:8090 \
        --out r3.jsonl --server-log server.err
    py -3.13 -I tools/mmlu_pro_bench.py score --data test.json --ref q4km q4km=q4km.jsonl coarse=coarse.jsonl r3=r3.jsonl

The prompt follows MMLU-Pro's chain-of-thought instruction ("... finish your answer with 'the answer is (X)'") without
the five worked examples, and the answer is extracted as in MMLU-Pro's evaluate_from_local.py.
"""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request

LETTERS = 'ABCDEFGHIJ'
LATE = 'answered late and stayed coarse'


def load_rows(path):
    with open(path, encoding='utf-8') as f:
        return {r['question_id']: r for r in json.load(f)}


def prompt_of(r):
    lines = [f"The following is a multiple choice question about {r['category']}. Think step by step, but keep your "
             f"reasoning short: a few sentences at most. Then finish your answer with \"the answer is (X)\" where X is "
             f"the correct letter choice.",
             '', f"Question: {r['question'].strip()}", 'Options:']
    lines += [f'{LETTERS[i]}. {str(o).strip()}' for i, o in enumerate(r['options'])]
    return '\n'.join(lines)


def extract(text):
    # MMLU-Pro's evaluate_from_local.py: "answer is (X)", then "Answer: X", then the last lone letter
    m = re.search(r'answer is \(?([A-J])\)?', text)
    if m:
        return m.group(1), 'answer is'
    m = re.search(r'.*[aA]nswer:\s*([A-J])', text)
    if m:
        return m.group(1), 'Answer:'
    m = re.search(r'\b[A-J]\b(?!.*\b[A-J]\b)', text, re.DOTALL)
    if m:
        return m.group(0), 'last letter'
    return None, 'none'


def cmd_select(a):
    rows = load_rows(a.data)
    by_cat = {}
    for qid, r in sorted(rows.items()):
        by_cat.setdefault(r['category'], []).append(qid)
    rng = random.Random(a.seed)
    picks = {c: rng.sample(ids, min(a.per_category, len(ids))) for c, ids in sorted(by_cat.items())}
    order = []
    for k in range(a.per_category):
        for c in sorted(picks):
            if k < len(picks[c]):
                order.append(picks[c][k])
    with open(a.out, 'w', encoding='utf-8') as f:
        json.dump({'seed': a.seed, 'per_category': a.per_category, 'question_ids': order}, f)
    print(f'{len(order)} questions from {len(picks)} categories -> {a.out}')


def log_size(path):
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def late_lines(path, start):
    if not path or not os.path.exists(path):
        return 0, start
    with open(path, 'rb') as f:
        f.seek(start)
        chunk = f.read()
    return chunk.decode('utf-8', 'replace').count(LATE), start + len(chunk)


def ask(url, prompt, max_tokens, timeout):
    body = json.dumps({'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0.0, 'top_k': 1,
                       'max_tokens': max_tokens, 'cache_prompt': False, 'seed': 1,
                       'chat_template_kwargs': {'enable_thinking': False}}).encode('utf-8')
    req = urllib.request.Request(url.rstrip('/') + '/v1/chat/completions', data=body,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def cmd_run(a):
    rows = load_rows(a.data)
    with open(a.select, encoding='utf-8') as f:
        order = json.load(f)['question_ids']
    if a.limit:
        order = order[:a.limit]
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding='utf-8') as f:
            done = {json.loads(line)['qid'] for line in f if line.strip()}
    todo = [q for q in order if q not in done]
    print(f'{len(done)} done, {len(todo)} to go', flush=True)
    pos = log_size(a.server_log)
    t_start, n_ok = time.time(), 0
    with open(a.out, 'a', encoding='utf-8') as out:
        for i, qid in enumerate(todo):
            r = rows[qid]
            t0 = time.time()
            for attempt in range(3):
                try:
                    resp = ask(a.url, prompt_of(r), a.max_tokens, a.timeout)
                    break
                except Exception as e:  # a server hiccup: retry the same question
                    if attempt == 2:
                        raise
                    print(f'retry {qid}: {e}', flush=True)
                    time.sleep(5)
            wall = time.time() - t0
            choice = resp['choices'][0]
            text = choice['message'].get('content') or ''
            pred, how = extract(text)
            tm = resp.get('timings', {})
            late, pos = late_lines(a.server_log, pos)
            rec = {'qid': qid, 'category': r['category'], 'gold': r['answer'], 'pred': pred, 'correct': pred == r['answer'],
                   'extracted_by': how, 'finish': choice.get('finish_reason'), 'n_prompt': tm.get('prompt_n'),
                   'n_gen': tm.get('predicted_n'), 'prompt_ms': tm.get('prompt_ms'), 'gen_ms': tm.get('predicted_ms'),
                   'wall_s': round(wall, 3), 'late': late, 'text': text}
            out.write(json.dumps(rec, ensure_ascii=False) + '\n')
            out.flush()
            n_ok += rec['correct']
            if (i + 1) % a.every == 0 or i + 1 == len(todo):
                el = time.time() - t_start
                print(f'{len(done) + i + 1}/{len(order)}  acc {n_ok / (i + 1):.3f}  {el / (i + 1):.2f} s/question  '
                      f'eta {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min', flush=True)


def load_results(path):
    with open(path, encoding='utf-8') as f:
        return {rec['qid']: rec for rec in map(json.loads, filter(str.strip, f))}


def cmd_score(a):
    rows = load_rows(a.data)
    res = {}
    for spec in a.results:
        name, path = spec.split('=', 1)
        res[name] = load_results(path)
    common = sorted(set.intersection(*(set(v) for v in res.values())))
    if not common:
        sys.exit('no question answered by every configuration')
    cats = sorted({rows[q]['category'] for q in common})
    rng = random.Random(a.seed)
    n = len(common)
    corr = {k: [1 if v[q]['correct'] else 0 for q in common] for k, v in res.items()}
    ref = corr.get(a.ref)
    # resample questions with replacement; every configuration and difference sees the same resamples (paired)
    boot_acc = {k: [] for k in corr}
    boot_diff = {k: [] for k in corr if ref is not None and k != a.ref}
    for _ in range(a.boot):
        idx = [rng.randrange(n) for _ in range(n)]
        sums = {k: sum(c[i] for i in idx) for k, c in corr.items()}
        for k in corr:
            boot_acc[k].append(sums[k] / n)
        for k in boot_diff:
            boot_diff[k].append((sums[k] - sums[a.ref]) / n)

    def ci(xs):
        xs = sorted(xs)
        return xs[int(0.025 * len(xs))], xs[int(0.975 * len(xs)) - 1]

    print(f'{n} questions answered by every configuration ({", ".join(res)}); {a.boot} bootstrap resamples\n')
    print(f'{"config":<10} {"accuracy":>9} {"95% CI":>17} {"no answer":>10} {"cut off":>8} {"gen tokens":>11} {"s/question":>11} {"late":>6}')
    for k, c in corr.items():
        acc = sum(c) / n
        lo, hi = ci(boot_acc[k])
        recs = [res[k][q] for q in common]
        none = sum(r['pred'] is None for r in recs)
        cut = sum(r['finish'] == 'length' for r in recs)
        gen = sum(r['n_gen'] or 0 for r in recs) / n
        sec = sum(r['wall_s'] for r in recs) / n
        late = sum(r.get('late', 0) for r in recs)
        print(f'{k:<10} {acc:9.4f}   [{lo:.4f}, {hi:.4f}] {none:10d} {cut:8d} {gen:11.1f} {sec:11.2f} {late:6d}')
    if ref is not None:
        print(f'\npaired difference from {a.ref} (accuracy points; relative to {a.ref}):')
        r_acc = sum(ref) / n
        for k, c in corr.items():
            if k == a.ref:
                continue
            d = [c[i] - ref[i] for i in range(n)]
            lo, hi = ci(boot_diff[k])
            better, worse = sum(x > 0 for x in d), sum(x < 0 for x in d)
            print(f'  {k:<10} {100 * sum(d) / n:+6.2f} [{100 * lo:+.2f}, {100 * hi:+.2f}]   relative {100 * sum(d) / n / r_acc:+6.2f}%'
                  f' [{100 * lo / r_acc:+.2f}%, {100 * hi / r_acc:+.2f}%]   right only here {better}, wrong only here {worse}')
    print('\naccuracy by category:')
    print(f'{"category":<18}' + ''.join(f'{k:>10}' for k in corr))
    for cat in cats:
        idx = [i for i, q in enumerate(common) if rows[q]['category'] == cat]
        print(f'{cat:<18}' + ''.join(f'{sum(corr[k][i] for i in idx) / len(idx):10.3f}' for k in corr))
    if a.json:
        with open(a.json, 'w', encoding='utf-8') as f:
            json.dump({'n': n, 'configs': {k: sum(c) / n for k, c in corr.items()}}, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('select')
    s.add_argument('--data', required=True)
    s.add_argument('--per-category', type=int, default=100)
    s.add_argument('--seed', type=int, default=1)
    s.add_argument('--out', required=True)
    s = sub.add_parser('run')
    s.add_argument('--data', required=True)
    s.add_argument('--select', required=True)
    s.add_argument('--url', default='http://127.0.0.1:8090')
    s.add_argument('--out', required=True)
    s.add_argument('--server-log', default='')
    s.add_argument('--max-tokens', type=int, default=1024)
    s.add_argument('--timeout', type=float, default=600)
    s.add_argument('--limit', type=int, default=0)
    s.add_argument('--every', type=int, default=50)
    s = sub.add_parser('score')
    s.add_argument('--data', required=True)
    s.add_argument('--ref', default='q4km')
    s.add_argument('--boot', type=int, default=10000)
    s.add_argument('--seed', type=int, default=1)
    s.add_argument('--json', default='')
    s.add_argument('results', nargs='+', help='name=results.jsonl')
    a = p.parse_args()
    {'select': cmd_select, 'run': cmd_run, 'score': cmd_score}[a.cmd](a)


if __name__ == '__main__':
    main()
