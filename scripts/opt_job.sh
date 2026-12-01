#!/bin/bash
# OPT-6.7B + rescore per uno o piu' run gia' decodificati con 5gram_unpr. Pensato come job "EXCL" della coda.
cd /mnt/20TB/asaccoia/brain2text
for R in ${1//,/ }; do
  .venv/bin/python src/llm_score.py --once --runs $R --tag opt67 --load 8bit || exit 1
  .venv/bin/python src/rescore_eval.py --run $R --lm 5gram_unpr --llm opt67 --write_submission 2>&1 | grep -v Warn
done
