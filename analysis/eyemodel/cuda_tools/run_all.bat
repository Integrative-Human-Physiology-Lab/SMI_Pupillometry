@echo off
call "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\cudaenv.bat"
set GPY=D:\Komisaruk_Lab\IS_TOOLS\GaussianHaircut\venv\Scripts\python.exe
set MPY=D:\Komisaruk_Lab\IS_TOOLS\MonoHair\venv\Scripts\python.exe
set C=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code
set L=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs
set G=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\gh
set MH_MASK=tophat
%MPY% "%C%\mh_lash.py" mh2 V19 > "%L%\mh2.log" 2>&1
%MPY% "%C%\mh_lash.py" mh3 grid > "%L%\mh3.log" 2>&1
set GH_FREEZE=1
%GPY% "%C%\gh_lash.py" det_frozen 600 0 0 > "%L%\det_frozen.log" 2>&1
%GPY% "%C%\gh_eval.py" "%G%\det_frozen.npz" detector_lifted > "%L%\det_frozen_eval.log" 2>&1
set GH_INIT=%G%\lash3d_r3_in_O.npz
%GPY% "%C%\gh_lash.py" l3d_frozen 600 0 0 > "%L%\l3d_frozen.log" 2>&1
%GPY% "%C%\gh_eval.py" "%G%\l3d_frozen.npz" lash3d_r3 > "%L%\l3d_frozen_eval.log" 2>&1
set GH_INIT=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\mh\mh2\strands.npz
%GPY% "%C%\gh_lash.py" mh2_frozen 600 0 0 > "%L%\mh2_frozen.log" 2>&1
%GPY% "%C%\gh_eval.py" "%G%\mh2_frozen.npz" MonoHair_V19 > "%L%\mh2_frozen_eval.log" 2>&1
set GH_INIT=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\mh\mh3\strands.npz
%GPY% "%C%\gh_lash.py" mh3_frozen 600 0 0 > "%L%\mh3_frozen.log" 2>&1
%GPY% "%C%\gh_eval.py" "%G%\mh3_frozen.npz" MonoHair_grid > "%L%\mh3_frozen_eval.log" 2>&1
