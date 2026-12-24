@echo off
call "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\cudaenv.bat"
set PY=D:\Komisaruk_Lab\IS_TOOLS\DSM\venv\Scripts\python.exe
set C=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code
set L=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs
set VAR=base& set NLMIN=-2& %PY% "%C%\dsmnv_gradtest.py" R19 > "%L%\gradtest_base.log" 2>&1
set VAR=nl03& set NLMIN=0.3& %PY% "%C%\dsmnv_gradtest.py" R19 > "%L%\gradtest_nl03.log" 2>&1
set VAR=nl06& set NLMIN=0.6& %PY% "%C%\dsmnv_gradtest.py" R19 > "%L%\gradtest_nl06.log" 2>&1
set VAR=& set NLMIN=
%PY% "%C%\dsmnv_fit.py" 2 > "%L%\dsm_fit.log" 2>&1
%PY% "%C%\dsmnv_leds.py" > "%L%\dsm_leds.log" 2>&1
