@echo off
call "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\cudaenv.bat"
set GPY=D:\Komisaruk_Lab\IS_TOOLS\GaussianHaircut\venv\Scripts\python.exe
%GPY% "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\gh_eval.py" "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\gh\nolash_control.npz" no_lash_control > "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs\nolash_eval.log" 2>&1
%GPY% "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\eval_reopen.py" "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\eval_reopen.json" "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\gh\nolash_control.npz:no_lash_control" > "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs\eval_reopen_ctrl.log" 2>&1
echo CTRL DONE
