# Multi-take version of run_checkins.sh (2026-12-05): ONE policy trained on several takes; at every check-in each take
# gets its own deterministic eval (evaluate_multi --takes <take>), handover analysis, grasp quality, the strict in-hand
# measure (results/strict_inhand_insp.py) and a front render. Runs on the host; training runs in the supermimic container.
#   RUN=... REF=... TAKES="take_02 ..." ENVV="SM_..." ITERS=24000 EVERY=8000 CKEVERY=2000 bash tools/run_checkins_multi.sh
#   CT=<container> (default supermimic, GPU 1; supermimic_g0 = GPU 0)
#   EVAL_TAKES / EVAL_REF: check-in on other clips than the training ones (e.g. held-out start/goal variants); TAPE=1 draws
#   the start / goal tape marks in the renders
#   continue: RESUME=logs/<run>/last.pt START=<next check-in> ITERS=<new total> (same RUN)
H=${H:-$(cd "$(dirname "$0")/.." && pwd)}
RUN=${RUN:?}; REF=${REF:?}; TAKES=${TAKES:?}; L=logs/$RUN
[ -z "${ENVV:-}" ] && [ -f $H/$L/env.txt ] && ENVV=$(cat $H/$L/env.txt)
CT=${CT:-supermimic}; HAND=${HAND:-inspire}; CK=${CK:-$H/results/$RUN.checkins.log}; ITERS=${ITERS:-24000}; EVERY=${EVERY:-8000}; CKEVERY=${CKEVERY:-2000}
TRAIN="cd /workspace/supermimic && mkdir -p $L && $ENVV python supermimic/train_multi.py --ref_dir $REF --takes $TAKES --object_desc --hand $HAND --dex_hands --n_max 2 --num_envs ${NUM_ENVS:-2048} --pi_batch 512 --wm_batches 6 --term_anneal --psi 0.3 --iterations $ITERS --ckpt_every $CKEVERY --log_dir $L"
launch() { docker exec $CT tmux new-session -d -s "$RUN" "$TRAIN $1 2>&1 | tee -a $L/stdout.log"; }
dx() { docker exec -w /workspace/supermimic $CT bash -c "$1" < /dev/null; }
launch "${RESUME:+--resume $RESUME}"
for M in $(seq ${START:-$EVERY} $EVERY $ITERS); do
  MM=$(printf %06d $M)
  until [ -f $H/$L/ckpt_$MM.pt ]; do sleep 30; done
  sleep 5
  docker exec $CT tmux kill-session -t "$RUN" 2>/dev/null; sleep 10
  {
  echo "CHECKIN $M start $(date +%H:%M)"
  for t in ${EVAL_TAKES:-$TAKES}; do
    ER=${EVAL_REF:-$REF}
    P=$L/eval_${MM}_$t
    dx "$ENVV python supermimic/evaluate_multi.py --run_dir $L --ckpt $L/ckpt_$MM.pt --takes $t --ref_dir $ER --record $P 2>&1 | grep -A6 term_reasons | grep -E 'ref_frame|a[01]:' | tr -d ' \n'; echo" | sed "s/^/  $t end: /"
    dx "$ENVV python tools/analyze_handover.py --ref $ER --take $t $P 2>&1 | grep -v Warn | grep eval_" | sed 's/^/  /'
    dx "$ENVV python tools/grasp_quality_eval.py --take $t $ER $P 2>&1 | grep -v Warn | grep -v mean" | sed 's/^/  grasp: /'
    dx "$ENVV python results/strict_inhand_insp.py $ER $t $P 2>&1 | grep take" | sed 's/^/  strict: /'
    dx "$ENVV MUJOCO_GL=egl python tools/render_handover.py $ER $t $L/${RUN}_it${M}_$t.mp4 --sim ${P}_a0.npz ${P}_a1.npz ${TAPE:+--tape} --title '$RUN ${M} $t' --azim_offset 180 2>&1 | tail -1" | sed 's/^/  /'
  done
  echo "CHECKIN $M done $(date +%H:%M)"
  } >> $CK 2>&1 || echo "CHECKIN $M: could not write $CK" >&2
  if [ $M -lt $ITERS ]; then launch "--resume $L/last.pt"; fi
done
echo "CHECKIN ALL_DONE" >> $CK
