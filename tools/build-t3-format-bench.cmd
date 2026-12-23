@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b %errorlevel%
nvcc -O3 -arch=sm_50 -Xptxas -dlcm=ca "%USERPROFILE%\src\llama-prism-win960m-src\tools\t3-format-bench.cu" -o "%USERPROFILE%\src\llama-prism-win960m-src\tools\t3-format-bench-ca.exe"
if errorlevel 1 exit /b %errorlevel%
"%USERPROFILE%\src\llama-prism-win960m-src\tools\t3-format-bench-ca.exe"
