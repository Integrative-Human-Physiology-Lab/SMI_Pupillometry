@echo off
call "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\cudaenv.bat"
set GPY=D:\Komisaruk_Lab\IS_TOOLS\GaussianHaircut\venv\Scripts\python.exe
set MPY=D:\Komisaruk_Lab\IS_TOOLS\MonoHair\venv\Scripts\python.exe
set C=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code
set L=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs
set G=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\gh
%MPY% "%C%\mh_lash2.py" mh4 > "%L%\mh4.log" 2>&1
set GH_FREEZE=1
%GPY% "%C%\gh_lash.py" det_frozen 600 0 0 > "%L%\det_frozen.log" 2>&1
%GPY% "%C%\gh_eval.py" "%G%\det_frozen.npz" detector_lifted > "%L%\det_frozen_eval.log" 2>&1
set GH_INIT=%G%\lash3d_r3_in_O.npz
%GPY% "%C%\gh_lash.py" l3d_frozen 600 0 0 > "%L%\l3d_frozen.log" 2>&1
%GPY% "%C%\gh_eval.py" "%G%\l3d_frozen.npz" lash3d_r3 > "%L%\l3d_frozen_eval.log" 2>&1
set GH_INIT=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\mh\mh4\strands.npz
%GPY% "%C%\gh_lash.py" mh4_frozen 600 0 0 > "%L%\mh4_frozen.log" 2>&1
%GPY% "%C%\gh_eval.py" "%G%\mh4_frozen.npz" MonoHair_v2 > "%L%\mh4_frozen_eval.log" 2>&1
set GH_INIT=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\mh\mh2\strands.npz
%GPY% "%C%\gh_lash.py" mh2_frozen 600 0 0 > "%L%\mh2_frozen.log" 2>&1
%GPY% "%C%\gh_eval.py" "%G%\mh2_frozen.npz" MonoHair_v1 > "%L%\mh2_frozen_eval.log" 2>&1
set GH_INIT=
set GH_FREEZE=
%GPY% "%C%\eval_reopen.py" "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\eval_reopen.json" V19 "%G%\gh1.npz:GH1" "%G%\gh2.npz:GH2" "%G%\det_frozen.npz:detector_lifted" "%G%\l3d_frozen.npz:lash3d_r3" "%G%\mh4_frozen.npz:MonoHair_v2" "%G%\mh2_frozen.npz:MonoHair_v1" > "%L%\eval_reopen.log" 2>&1
echo REST DONE
