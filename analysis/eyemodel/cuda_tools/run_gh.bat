@echo off
call "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\cudaenv.bat"
set PY=D:\Komisaruk_Lab\IS_TOOLS\GaussianHaircut\venv\Scripts\python.exe
set C=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code
set L=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs
set G=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\gh
%PY% "%C%\gh_lash.py" gh1 2000 60 0.05 > "%L%\gh1.log" 2>&1
%PY% "%C%\gh_eval.py" "%G%\gh1.npz" GH > "%L%\gh1_eval.log" 2>&1
set GH_FREEZE=1
%PY% "%C%\gh_lash.py" det_frozen 600 0 0 > "%L%\det_frozen.log" 2>&1
%PY% "%C%\gh_eval.py" "%G%\det_frozen.npz" detector_lifted > "%L%\det_frozen_eval.log" 2>&1
set GH_INIT=%G%\lash3d_r3_in_O.npz
%PY% "%C%\gh_lash.py" l3d_frozen 600 0 0 > "%L%\l3d_frozen.log" 2>&1
%PY% "%C%\gh_eval.py" "%G%\l3d_frozen.npz" lash3d_r3 > "%L%\l3d_frozen_eval.log" 2>&1
