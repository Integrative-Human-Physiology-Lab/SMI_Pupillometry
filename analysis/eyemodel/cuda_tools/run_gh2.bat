@echo off
call "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\cudaenv.bat"
set PY=D:\Komisaruk_Lab\IS_TOOLS\GaussianHaircut\venv\Scripts\python.exe
set C=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code
set L=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs
set G=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\gh
set GH_FULLMASK=1
set GH_BEND=0.2
%PY% "%C%\gh_lash.py" gh2 2500 60 0.05 > "%L%\gh2.log" 2>&1
%PY% "%C%\gh_eval.py" "%G%\gh2.npz" GH2 > "%L%\gh2_eval.log" 2>&1
