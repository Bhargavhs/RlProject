# usage: bash results/eval_final.sh <run> <ckpt_it> <ref_dir> <out_tag> [take filter regex]
L=logs/$1; CK=$L/ckpt_$(printf %06d $2).pt; R=$3; O=logs/gc_eval_$4; mkdir -p $O
TK=$(ls $R/a0 | grep -E "${5:-.}" | sed 's/\.npz$//' | tr '\n' ' ')
for s in 0 1 2 3 4 5; do N=0.05; [ $s = 0 ] && N=0
  env $(cat $L/env.txt) SM_EVAL_NOISE=$N SM_EVAL_SEED=$s python supermimic/evaluate_multi.py --run_dir $L --ckpt $CK --ref_dir $R --takes $TK --record $O/r$s > $O/r$s.log 2>&1
done
python results/success_eval.py $R $O/r0 $O/r1 $O/r2 $O/r3 $O/r4 $O/r5; chown -R 1005:1005 $O
