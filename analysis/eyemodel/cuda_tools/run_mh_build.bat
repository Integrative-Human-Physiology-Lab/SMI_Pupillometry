@echo off
call "D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\code\cudaenv.bat"
set PY=D:\Komisaruk_Lab\IS_TOOLS\MonoHair\venv\Scripts\python.exe
set PATH=D:\Komisaruk_Lab\IS_TOOLS\MonoHair\venv\Scripts;%PATH%
set L=D:/Komisaruk_Lab/Iris Study/BENCHMARK/T9_cuda_tools\logs
set NGP=D:\Komisaruk_Lab\IS_TOOLS\MonoHair\src\submodules\instant-ngp
set TCNN_CUDA_ARCHITECTURES=86
cd /d %NGP%\dependencies\tiny-cuda-nn\bindings\torch
%PY% -m pip install --no-build-isolation -v . > "%L%\tcnn_build.log" 2>&1
echo tcnn exit %ERRORLEVEL% >> "%L%\tcnn_build.log"
cd /d %NGP%
cmake . -B build -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DNGP_BUILD_WITH_GUI=OFF -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler -DPython_EXECUTABLE=%PY% > "%L%\ngp_build.log" 2>&1
cmake --build build --config RelWithDebInfo -j 2 >> "%L%\ngp_build.log" 2>&1
echo ngp exit %ERRORLEVEL% >> "%L%\ngp_build.log"
cd /d D:\Komisaruk_Lab\IS_TOOLS\GaussianHaircut\src\ext\kaolin
set IGNORE_TORCH_VER=1
D:\Komisaruk_Lab\IS_TOOLS\GaussianHaircut\venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -v . > "%L%\kaolin_build.log" 2>&1
echo kaolin exit %ERRORLEVEL% >> "%L%\kaolin_build.log"
