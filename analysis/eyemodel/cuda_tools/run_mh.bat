@echo off
call "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\cudaenv.bat"
set PY=D:\Komisaruk_Lab\IS_TOOLS\MonoHair\venv\Scripts\python.exe
set MH_MASK=tophat
%PY% "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\mh_lash.py" mh2 V19 > "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs\mh2.log" 2>&1
%PY% "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\mh_lash.py" mh3 grid > "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs\mh3.log" 2>&1
