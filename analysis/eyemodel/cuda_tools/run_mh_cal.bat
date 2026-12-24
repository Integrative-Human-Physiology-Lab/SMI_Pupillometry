@echo off
call "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\cudaenv.bat"
set PY=D:\Komisaruk_Lab\IS_TOOLS\GaussianHaircut\venv\Scripts\python.exe
set GH_FREEZE=1
set GH_INIT=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\mh\mh2\strands.npz
%PY% "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\gh_lash.py" mh2_frozen 600 0 0 > "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs\mh2_frozen.log" 2>&1
%PY% "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\gh_eval.py" "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\gh\mh2_frozen.npz" MonoHair_V19 > "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs\mh2_frozen_eval.log" 2>&1
set GH_INIT=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\mh\mh3\strands.npz
%PY% "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\gh_lash.py" mh3_frozen 600 0 0 > "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs\mh3_frozen.log" 2>&1
%PY% "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\gh_eval.py" "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\gh\mh3_frozen.npz" MonoHair_grid > "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs\mh3_frozen_eval.log" 2>&1
