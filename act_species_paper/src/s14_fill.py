"""Step 14: fill the numbers in paper/draft_template.md from the result files and write paper/draft.md and paper/numbers.csv (one row per
number with the file and the row it was read from). Tokens:
[[S model split level (test)]]       macro F1            [[SL ...]] [[SH ...]] lower and upper end of the 95 % interval
[[D a b split level (test)]]         difference in macro F1 (a minus b)   [[DL ...]] [[DH ...]] its interval
[[V file.csv column key=value ...]]  any other cell; the last item may be a format: %1 (percent, 1 decimal), %0, .2f, ,d
[[F key]]                            crown numbers from labels/flow.json
A format may follow S and D tokens as well, for example [[S ps_all block species .3f]]."""
import json
import os
import re
import sys

import pandas as pd

import config as C

HERE = os.path.dirname(os.path.abspath(__file__)); RES = f'{HERE}/../results'; P = f'{HERE}/../paper'; N = []; cache = {}


def csv(f):
    if f not in cache:
        cache[f] = pd.read_csv(f'{RES}/{f}', keep_default_na=False)
    return cache[f]


def fmt(v, f):
    v = float(v)
    if f.startswith('%'):
        return f'{100 * v:.{int(f[1:])}f}%'
    if f == ',d':
        return f'{int(round(v)):,}'
    if f == '+':                                                       # size of a difference, sign given by the sentence
        return f'{abs(v):.2f}'
    return f'{v:{f}}'


def pick(d, **k):
    for a, b in k.items():
        d = d[d[a].astype(str) == b]
    assert len(d) == 1, (k, len(d)); return d.iloc[0]


def token(m):
    k, *a = m.group(1).split(); f = '.2f' if k[0] in 'SD' else '.2f'
    if a and re.fullmatch(r'%\d|\.\df|,d|\+', a[-1]):
        f = a.pop()
    if k in ('S', 'SL', 'SH'):
        q = dict(zip(('model', 'split', 'level', 'test'), a)); q.setdefault('test', 'checked'); src = 'scores.csv'; r = pick(csv(src), **q); v = r[{'S': 'macro_f1', 'SL': 'lo', 'SH': 'hi'}[k]]
    elif k in ('D', 'DL', 'DH'):
        q = dict(zip(('a', 'b', 'split', 'level', 'test'), a)); q.setdefault('test', 'checked'); src = 'paired_differences.csv'; r = pick(csv(src), **q); v = r[{'D': 'diff', 'DL': 'lo', 'DH': 'hi'}[k]]
    elif k == 'V':
        src, col, *w = a; q = dict(x.split('=') for x in w); v = pick(csv(src), **q)[col]
    elif k == '@rand':                                                 # random split minus held-out blocks, common Sentinel-2 classifier
        src = 'scores.csv'; q = dict(model='s2_all', level='species', test='checked'); v = pick(csv(src), split='random', **q)['macro_f1'] - pick(csv(src), split='block', **q)['macro_f1']
    elif k == 'F':
        src = 'labels/flow.json'; q = dict(key=a[0]); v = json.load(open(f'{C.WORK}/{src}'))[a[0]]
    t = fmt(v, f); N.append(dict(text=t, value=v, file=src, row=' '.join(f'{x}={y}' for x, y in q.items()), column={'S': 'macro_f1', 'SL': 'lo', 'SH': 'hi', 'D': 'diff', 'DL': 'lo', 'DH': 'hi'}.get(k, a[1] if k == 'V' else ''))); return t


def references(t):
    """List the entries of paper/references.txt that are cited as Author et al. year or Author and Author year."""
    L = [x for x in open(f'{P}/references.txt').read().split('\n') if x]; use = []
    for x in L:
        a, y = re.match(r'([^,]+),', x).group(1), re.search(r'\((\d{4})\)', x).group(1)
        if re.search(rf'{re.escape(a)}(?: et al\.| and [A-Z]\w+)? \(?{y}', t):
            use.append(x)
    cited = set(re.findall(r'([A-Z][\w-]+)(?: et al\.| and [A-Z]\w+)? \(?((?:19|20)\d{2})', t)); known = {(re.match(r'([^,]+),', x).group(1), re.search(r'\((\d{4})\)', x).group(1)) for x in L}
    print('cited:', len(use), 'other author-year patterns:', sorted(c for c in cited if c not in known))
    return t.replace('@@REFS@@', '\n\n'.join(use))


if __name__ == '__main__':
    t = open(f'{P}/draft_template.md').read(); bad = []

    def safe(m):
        try:
            return token(m)
        except Exception as e:
            bad.append((m.group(1), repr(e)[:80])); return '@@' + m.group(1) + '@@'
    out = re.sub(r'\[\[([^\]]+)\]\]', safe, t); out = references(out); open(f'{P}/draft.md', 'w').write(out); pd.DataFrame(N).to_csv(f'{P}/numbers.csv', index=False)
    print(len(N), 'numbers filled,', len(bad), 'missing'); [print('  missing', *b) for b in bad]
    if '-v' in sys.argv:
        print(out[out.index('## 4. Results'):out.index('## Data and code')])
