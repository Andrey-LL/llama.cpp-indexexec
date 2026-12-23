@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b %errorlevel%
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;%PATH%"
cd /d "%~dp0.."
nvcc.exe -O3 -arch=sm_50 -o build-cuda-ninja2\bin\t3b8-shfl-bench.exe tools\t3b8-shfl-bench.cu
if errorlevel 1 exit /b %errorlevel%
build-cuda-ninja2\bin\t3b8-shfl-bench.exe
