#!/bin/bash
# joint fits again after CUDA OOM (shared GPU, Unity open): gradient checkpointing per sub-step; D: caches for new processes
D="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/blur_model"; C="C:/Users/sider/Documents/GitHub/SMI_Pupillometry"; PY="$C/.venv/Scripts/python.exe"; B="$C/analysis/eyemodel/blur_model"
export BM_CHECKPOINT=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
K="D:/Komisaruk_Lab/Iris Study/TOOLS/_cache"; mkdir -p "$K"; export TEMP="$K" TMP="$K" PIP_CACHE_DIR="$K/pip" TORCH_HOME="$K/torch" HF_HOME="$K/hf" XDG_CACHE_HOME="$K"
rm -f "$D/runs/jointA.log" "$D/runs/loro_"*.log
"$PY" "$B/bm_joint.py" jointA > "$D/_scratch/run_jointA.out" 2>&1
for r in LS784 R19; do "$PY" "$B/bm_joint.py" loro $r > "$D/_scratch/run_loro_$r.out" 2>&1; done
echo CHAIN3 DONE
