@echo off
call "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\cudaenv.bat"
set PY=D:\Komisaruk_Lab\IS_TOOLS\GaussianHaircut\venv\Scripts\python.exe
%PY% "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\gh_eval.py" "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\gh\gh2.npz" GH2 > "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs\gh2_eval.log" 2>&1
%PY% "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\gh_eval.py" "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\gh\gh1.npz" GH > "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs\gh1_eval.log" 2>&1
