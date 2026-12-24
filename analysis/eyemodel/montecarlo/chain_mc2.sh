#!/bin/bash
# GPU job chain 2 (after the 21:53 Unity window): the RJMCMC runs started from the sweeps, then their held-out evaluation.
# Each job waits for GPU_UNITY_WINDOW = 'UNITY WINDOW OVER' and the shared lock itself (mc_gpu.acquire); VRAM cap 2 GB.
PY=../../../.venv/Scripts/python.exe; O="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo"; R="$O/runs"
export TEMP="D:/Komisaruk_Lab/Iris Study/TOOLS/_cache/" TMP="D:/Komisaruk_Lab/Iris Study/TOOLS/_cache/" TORCH_HOME="D:/Komisaruk_Lab/Iris Study/TOOLS/_cache/" HF_HOME="D:/Komisaruk_Lab/Iris Study/TOOLS/_cache/"
NA=${NA:-60}; NS=${NS:-100}
MC_INIT="sweep:$O/sweeps/sweep_A_tn_s11.json" $PY mc_rjmcmc.py A 1 "$R/A_s1" $NA $NS > "$R/A_s1.out" 2>&1
MC_INIT="sweep:$O/sweeps/sweep_B_tn_s13.json" $PY mc_rjmcmc.py B 3 "$R/B_s3" $NA $NS > "$R/B_s3.out" 2>&1
MC_INIT="sweep:$O/sweeps/sweep_A_nt_s12.json" $PY mc_rjmcmc.py A 2 "$R/A_s2" $NA $NS > "$R/A_s2.out" 2>&1
for r in A_s1 B_s3 A_s2; do $PY mc_eval.py "$R/$r" 6 > "$R/$r.eval.out" 2>&1; done
echo CHAIN2 DONE
