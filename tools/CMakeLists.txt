# dependencies

find_package(Threads REQUIRED)

# third-party

# ...

# flags

llama_add_compile_flags()

# tools

if (EMSCRIPTEN)
else()
    add_executable(llama-idxexec-convert idxexec-convert.cpp)
    if (TARGET ggml::ggml-base)
        set(LLAMA_IDXEXEC_GGML_BASE_TARGET ggml::ggml-base)
    else()
        set(LLAMA_IDXEXEC_GGML_BASE_TARGET ggml-base)
    endif()
    target_link_libraries(llama-idxexec-convert PRIVATE ${LLAMA_IDXEXEC_GGML_BASE_TARGET})
    target_compile_features(llama-idxexec-convert PRIVATE cxx_std_17)
    if (LLAMA_BUILD_TESTS)
        find_package(Python3 COMPONENTS Interpreter REQUIRED)
        add_executable(test-indexexec-gguf-roundtrip
            ${CMAKE_SOURCE_DIR}/tests/test-indexexec-gguf-roundtrip.cpp)
        target_link_libraries(test-indexexec-gguf-roundtrip PRIVATE ${LLAMA_IDXEXEC_GGML_BASE_TARGET})
        target_compile_features(test-indexexec-gguf-roundtrip PRIVATE cxx_std_17)
        add_test(NAME test-idxexec-convert
            COMMAND ${Python3_EXECUTABLE}
                ${CMAKE_SOURCE_DIR}/tests/test-idxexec-convert.py
                $<TARGET_FILE:llama-idxexec-convert>
                $<TARGET_FILE:test-indexexec-gguf-roundtrip>)
        set_tests_properties(test-idxexec-convert PROPERTIES LABELS converter)
    endif()
    if (LLAMA_TOOLS_INSTALL)
        install(TARGETS llama-idxexec-convert RUNTIME)
    endif()
    add_subdirectory(batched-bench)
    add_subdirectory(gguf-split)
    add_subdirectory(imatrix)
    add_subdirectory(kv-mean-center)
    add_subdirectory(llama-bench)
    add_subdirectory(completion)
    add_subdirectory(perplexity)
    add_subdirectory(quantize)
    if (LLAMA_BUILD_SERVER)
        add_subdirectory(ui)
        add_subdirectory(cli)
        add_subdirectory(server)
    endif()
    add_subdirectory(tokenize)
    add_subdirectory(tts)
    add_subdirectory(mtmd)
    if (GGML_RPC)
        add_subdirectory(rpc)
    endif()
    if (NOT GGML_BACKEND_DL AND GGML_CPU)
        # these tools use backends directly (no dynamic loading) and depend on CPU backend symbols
        add_subdirectory(cvector-generator)
        add_subdirectory(export-lora)
    endif()
    add_subdirectory(fit-params)
    if (GGML_METAL)
        add_subdirectory(tuning)
    endif()
    add_subdirectory(results)
endif()
