@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b %errorlevel%
cl /nologo /O2 /EHsc /std:c++17 /arch:AVX2 /D_CRT_SECURE_NO_WARNINGS tools\q2-avx2-bench.cpp /Fe:build-q2-avx2-bench.exe
if errorlevel 1 exit /b %errorlevel%
echo Built build-q2-avx2-bench.exe
