# llama.cpp-indexexec

[English](README.md) · [IndexExec](https://github.com/Andrey-LL/indexexec)

Сопутствующий рантайм IndexExec на базе семейства llama.cpp, включая форк PrismML. Он предназначен для запуска моделей с тензорами Mask32 и Struct32. Загрузка моделей, построение графа, инференс и инфраструктура обычных бэкендов остаются в llama.cpp.

Основная вычислительная библиотека — IndexExec. Рантайм подключает её как установленный пакет `ggml::ggml`. Это не новый движок инференса и не универсально совместимая замена обычному GGML.

## Сборка CPU

Сначала соберите и установите соответствующую версию [IndexExec](https://github.com/Andrey-LL/indexexec) по её инструкции, используя тот же toolchain и архитектуру. Затем:

```sh
INDEXEXEC_PREFIX=/absolute/path/to/indexexec/install
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_USE_SYSTEM_GGML=ON \
  -Dggml_DIR="$INDEXEXEC_PREFIX/lib/cmake/ggml" \
  -DCMAKE_BUILD_RPATH="$INDEXEXEC_PREFIX/lib" \
  -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Не подключайте штатный GGML вместо IndexExec и не смешивайте их заголовки и библиотеки. Релизный вариант сборки использует внешнюю установленную библиотеку, а не дублированное дерево `ggml/`.

## Конвертация

Офлайн-конвертер сохраняет исходную модель. При включённом патче строгого режима:

```sh
./build/bin/llama-idxexec-convert --strict-native input.gguf output.gguf
./build/bin/llama-idxexec-convert --verify --strict-native input.gguf output.gguf
```

Для TQ2_0 необходимо добавить к обеим командам `--tq2-code-map` с точной картой кодов конкретной модели (четыре символа из `n0p`). Универсальной безопасной карты нет. Поддерживаются выбранные варианты TQ1_0, TQ2_0, Q2_0, PQ2_0, PTQ1_0, legacy Pair-v6, STQ1_0, I2_S и I2_V_4. Биты масштаба и исходная гранулярность сохраняются: Q2_0 — FP16 на 64 веса, PQ2_0/PTQ1_0 — FP16 на 128, I2_S — один FP32 на весь тензор. Для них выбираются соответствующие варианты хранения Mask32 без изменения тернарных кодов. В GGML также реализованы точные варианты Mask32 для групп 32 и 16; пока ни один подключённый декодер исходного формата на них не отображается. Строгий режим отвергает неконвертируемые матрицы поддерживаемых семейств, но сам по себе не гарантирует совместимость всей модели. Row-lookup тензоры и остальные форматы требуют отдельных проверок. Разбитые GGUF не поддерживаются этим конвертером.

Конвертер принимает GGUF, а не произвольные контейнеры моделей. Пользовательские пакеты `.ttf` находятся вне его области: в них могут быть собственные графы, вспомогательные тензоры и имена, которые штатный GGUF-парсер не принимает. В частности, перекодирование только тернарных матриц не сделает TTS-пакет запускаемым в этом Runtime.



Конвертер выбирает отдельные GGUF-типы для исходных форматов с отличающимся штатным квантованием активаций или FP32-редукцией. Эти ID не меняют упакованные байты тернарных весов. См. [таблицу контрактов конвертации](docs/idxexec-convert.md); используйте совместимую библиотеку IndexExec и сохраняйте тип каждого выходного тензора.

## Запуск

```sh
GGML_CPU_INDEXEXEC_ACT_PREFILL=q8 \
GGML_CPU_INDEXEXEC_ACT_DECODE=q8 \
./build/bin/llama-cli -m output.gguf -ngl 0 -t 4 -p "Привет" -n 64
```

Первый выпуск ориентирован на нативные тернарные вычисления CPU. Поддержка специализированной CUDA и TurboQuant KV не заявляется. Опциональная подготовка Q8 через AVX2 ограничена prefill: глобально включённый режим не показал ускорения decode. Условия и сырые данные опубликованы в [документации IndexExec](https://github.com/Andrey-LL/indexexec/blob/private-seed/1.0/docs/BENCHMARKS.md).

## Происхождение и лицензия

Производная от [llama.cpp](https://github.com/ggml-org/llama.cpp), включая [форк PrismML](https://github.com/PrismML-Eng/llama.cpp), с подключением [IndexExec](https://github.com/Andrey-LL/indexexec). Сохраняются `AUTHORS`, `LICENSE`, `licenses/`, лицензии vendor-компонентов и атрибуция upstream. Код под MIT остаётся под MIT; прочие компоненты сохраняют собственные лицензии. См. [происхождение исходников](docs/UPSTREAM.md).
