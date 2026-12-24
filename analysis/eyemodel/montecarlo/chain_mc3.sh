#!/bin/bash
# after chain 2: does the CLOSURE narrow the posterior? Same seed, same anchor start, group A views with / without the C1 closure views.
PY=../../../.venv/Scripts/python.exe; O="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo"; R="$O/runs"
export TEMP="D:/Komisaruk_Lab/Iris Study/TOOLS/_cache/" TMP="D:/Komisaruk_Lab/Iris Study/TOOLS/_cache/" TORCH_HOME="D:/Komisaruk_Lab/Iris Study/TOOLS/_cache/" HF_HOME="D:/Komisaruk_Lab/Iris Study/TOOLS/_cache/"
until grep -q "CHAIN2 DONE" "$O/chain2.out" 2>/dev/null; do sleep 60; done
VNC=$(CUDA_VISIBLE_DEVICES=-1 $PY -c "import mc_views as MV; print(','.join(n for n in MV.list_views('A') if not n.startswith('C1_')))")
MC_INIT=anchors $PY mc_rjmcmc.py A 4 "$R/A_closure_s4" 50 80 > "$R/A_closure_s4.out" 2>&1
MC_INIT=anchors MC_VIEWS="$VNC" $PY mc_rjmcmc.py A 4 "$R/A_noclosure_s4" 50 80 > "$R/A_noclosure_s4.out" 2>&1
echo CHAIN3 DONE
