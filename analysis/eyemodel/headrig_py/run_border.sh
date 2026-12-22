#!/bin/bash
# step 1c (two-line BORDER) for every subject x eye that has s90lid, 3 at a time (CPU only), log to s90border.log
cd "/d/Komisaruk_Lab/Iris Study/LID_COVARIATE"; PY=/c/Users/sider/Documents/GitHub/SMI_Pupillometry/.venv/Scripts/python.exe
ls s90lid/*.npy | sed 's#s90lid/##; s#\.npy##' | grep -v '^BN_070622_LEFT$' | sed 's/_\(LEFT\|RIGHT\)$/ \1/' |
  xargs -P 3 -L 1 sh -c "$PY lid_s90border.py \$0 \$1 >> s90border.log 2>&1"
echo ALLDONE >> s90border.log
