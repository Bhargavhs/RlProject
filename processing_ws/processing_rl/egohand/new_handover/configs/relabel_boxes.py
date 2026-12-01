"""take_05 only: reassign RT-DETR hand boxes to left / right by image geometry (checked by eye, qc/C_boxes.jpg, qc/crops_H.jpg).

The RT-DETR classifier labels the bottle-holding RIGHT hand (palm up, seen from above) as LEFT on most hold frames (raw and
tracked), and the tracker then keeps that label; EgoHand then fits a left-hand model to a right hand. Rules (this take):
  H: the wearer's left hand stays at the bottom-left (x < 900 px, v > 750 px); every other box is the right hand.
  C: the left hand is never visible (behind the jacket); boxes at x < 1000 px are hallucinations on the jacket -> dropped;
     x >= 1000 px is the right hand. Boxes larger than 700 px (whole-image boxes at the clip end) are dropped.
Input: tracked boxes (bboxes/<stem>/<stem>_{left,right}_bbox.json, {frame: [cx, cy, size]}); output: same layout.
  python relabel_boxes.py <in_dir> <out_dir> <stem> <C|H>
"""
import json, os, sys
src, dst, stem, act = sys.argv[1:5]
B = {s: json.load(open(f'{src}/{stem}/{stem}_{s}_bbox.json')) for s in ('left', 'right')}
out = {'left': {}, 'right': {}}
n_sw = 0
for f in sorted(set(B['left']) | set(B['right'])):
    boxes = []
    for s in ('left', 'right'):
        b = B[s].get(f)
        if b is None or b[2] > 700: continue
        if any(abs(b[0] - o[0]) < 0.3 * b[2] and abs(b[1] - o[1]) < 0.3 * b[2] for o, _ in boxes): continue  # same hand twice
        boxes.append((b, s))
    for b, s in boxes:
        if act == 'H': side = 'left' if (b[0] < 900 and b[1] > 750) else 'right'
        else: side = 'right' if b[0] >= 1000 else None
        if side is None: continue
        if f in out[side]:   # two boxes on one side: keep the larger (closer) one
            if out[side][f][2] >= b[2]: continue
        n_sw += side != s
        out[side][f] = b
os.makedirs(f'{dst}/{stem}', exist_ok=True)
for s in out: json.dump(out[s], open(f'{dst}/{stem}/{stem}_{s}_bbox.json', 'w'))
print(stem, {s: len(v) for s, v in out.items()}, 'relabelled', n_sw)
