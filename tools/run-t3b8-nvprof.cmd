@echo off
setlocal
set "ROOT=%USERPROFILE%\src\llama-prism-win960m-src"
"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin\nvprof.exe" --print-gpu-summary --log-file "%ROOT%\tools\t3b8-nvprof.txt" "%ROOT%\build-cuda-experiments\bin\llama-bench.exe" -m "%USERPROFILE%\models\Ternary-Bonsai-8B-T3B8-CUDA.gguf" -ngl 99 -p 0 -n 16 -r 1 -t 1 -fa off
