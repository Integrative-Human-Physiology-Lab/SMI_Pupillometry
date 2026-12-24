#!/bin/bash
# GPU job chain (each job takes and releases the shared lock itself). usage: bash chain_mc.sh
PY=../../../.venv/Scripts/python.exe; O="D:/Komisaruk_Lab/Iris Study/LASH_MATCH/montecarlo"; R="$O/runs"; mkdir -p "$R" "$O/sweeps"
export TEMP="D:/Komisaruk_Lab/Iris Study/TOOLS/_cache/" TMP="D:/Komisaruk_Lab/Iris Study/TOOLS/_cache/" TORCH_HOME="D:/Komisaruk_Lab/Iris Study/TOOLS/_cache/" HF_HOME="D:/Komisaruk_Lab/Iris Study/TOOLS/_cache/"
NA=${NA:-100}; NS=${NS:-200}
$PY mc_sweep.py A tn 11 "$O/sweeps" 16 6 > "$O/sweeps/A_tn.out" 2>&1
$PY mc_sweep.py A nt 12 "$O/sweeps" 16 6 > "$O/sweeps/A_nt.out" 2>&1
$PY mc_sweep.py B tn 13 "$O/sweeps" 16 6 > "$O/sweeps/B_tn.out" 2>&1
$PY mc_sweep.py B nt 14 "$O/sweeps" 16 6 > "$O/sweeps/B_nt.out" 2>&1
MC_INIT="sweep:$O/sweeps/sweep_A_tn_s11.json" $PY mc_rjmcmc.py A 1 "$R/A_s1" $NA $NS > "$R/A_s1.out" 2>&1
MC_INIT="sweep:$O/sweeps/sweep_B_tn_s13.json" $PY mc_rjmcmc.py B 3 "$R/B_s3" $NA $NS > "$R/B_s3.out" 2>&1
MC_INIT="sweep:$O/sweeps/sweep_A_nt_s12.json" $PY mc_rjmcmc.py A 2 "$R/A_s2" $NA $NS > "$R/A_s2.out" 2>&1
VNC=$($PY -c "import mc_views as MV; print(','.join(n for n in MV.list_views('A') if not n.startswith('C1_')))")
MC_VIEWS="$VNC" $PY mc_rjmcmc.py A 4 "$R/A_noclosure_s4" $NA $NS > "$R/A_noclosure_s4.out" 2>&1
for r in A_s1 B_s3 A_s2 A_noclosure_s4; do $PY mc_eval.py "$R/$r" 8 > "$R/$r.eval.out" 2>&1; done
echo CHAIN DONE
