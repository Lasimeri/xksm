cmake_minimum_required(VERSION 3.20)
project(xks_memory VERSION 0.9.0 LANGUAGES C)

# one version: the public header, this project, the TUI crate and the Claude Code plugin must
# agree, or configuring fails (a release can never ship two version numbers)
option(XKSM_SKIP_VERSION_CHECK "Skip cross-manifest version check" OFF)
if(NOT XKSM_SKIP_VERSION_CHECK)
  file(STRINGS include/xksm.h _xv REGEX "^#define XKSM_VERSION_(MAJOR|MINOR|PATCH) ")
  string(REGEX REPLACE ".*MAJOR ([0-9]+).*MINOR ([0-9]+).*PATCH ([0-9]+).*" "\\1.\\2.\\3" _xv "${_xv}")
  file(STRINGS tui/Cargo.toml _tv REGEX "^version = ")
  string(REGEX REPLACE "^version = \"([^\"]+)\"" "\\1" _tv "${_tv}")
  file(STRINGS integrations/claude-code/plugin/.claude-plugin/plugin.json _pv REGEX "\"version\"")
  string(REGEX REPLACE ".*\"version\": *\"([^\"]+)\".*" "\\1" _pv "${_pv}")
  file(STRINGS integrations/agy/plugin.json _av REGEX "\"version\"")
  string(REGEX REPLACE ".*\"version\": *\"([^\"]+)\".*" "\\1" _av "${_av}")
  if(NOT _xv STREQUAL PROJECT_VERSION OR NOT _tv STREQUAL PROJECT_VERSION OR NOT _pv STREQUAL PROJECT_VERSION OR NOT _av STREQUAL PROJECT_VERSION)
    message(FATAL_ERROR "version mismatch: CMake ${PROJECT_VERSION}, xksm.h ${_xv}, tui/Cargo.toml ${_tv}, claude plugin ${_pv}, agy plugin ${_av}")
  endif()
endif()

include(GNUInstallDirs)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(XKSM_WERROR "Treat warnings as errors" ON)
set(XKSM_SQLITE_AMALGAMATION "" CACHE FILEPATH "Optional path to sqlite3.c amalgamation for static builds")

find_package(Threads REQUIRED)
option(XKSM_BUILD_PORT "Build standalone artichoke SQL-to-Artichoke migration tool (links SQLite3 read-only)" ON)
set(XKSM_SQLITE_TARGET "")
if(XKSM_BUILD_PORT)
  if(XKSM_SQLITE_AMALGAMATION)
    get_filename_component(_xksm_sq_dir "${XKSM_SQLITE_AMALGAMATION}" DIRECTORY)
    add_library(xksm_sqlite_amalg STATIC "${XKSM_SQLITE_AMALGAMATION}")
    target_include_directories(xksm_sqlite_amalg PUBLIC "${_xksm_sq_dir}")
    target_compile_definitions(xksm_sqlite_amalg PUBLIC
      SQLITE_ENABLE_FTS5=1
      SQLITE_THREADSAFE=1
      SQLITE_DEFAULT_MEMSTATUS=0
      SQLITE_OMIT_LOAD_EXTENSION=1)
    set(XKSM_SQLITE_TARGET xksm_sqlite_amalg)
  else()
    find_package(SQLite3 QUIET)
    if(SQLite3_FOUND)
      if(TARGET SQLite3::SQLite3)
        set(XKSM_SQLITE_TARGET SQLite3::SQLite3)
      else()
        set(XKSM_SQLITE_TARGET SQLite::SQLite3)
      endif()
    else()
      message(STATUS "xksm: SQLite3 not found; skipping standalone artichoke SQL-porting binary (runtime xksm is zero-SQLite)")
    endif()
  endif()
endif()

set(XKSM_WARN -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wstrict-prototypes)
if(XKSM_WERROR)
  list(APPEND XKSM_WARN -Werror)
endif()

add_library(xksm
  src/artichoke/artichoke_simd.c
  src/artichoke/artichoke_store.c
  src/artichoke/artichoke_lex.c
  src/artichoke/artichoke_infini.c
  src/core/xksm.c
  src/core/config.c
  src/core/kv.c
  src/core/session.c
  src/core/mirror.c
  src/core/verify.c
  src/core/backup.c
  src/core/crypto.c
  src/core/sha256.c
  src/memory/memory.c
  src/memory/lifecycle.c
  src/scheduler/scheduler.c
  src/cache/cache.c
  src/ingest/import.c
  src/ingest/structured.c
  src/vector/kernels.c
  src/vector/search.c
  src/core/pool.c
  src/retrieval/lexical.c
  src/vector/store.c
  src/retrieval/hybrid.c
  src/retrieval/ngram_recall.c
  src/retrieval/stream.c
  src/opt/optimizer.c
  src/semantic/linalg.c
  src/semantic/sparse.c
  src/semantic/rsvd.c
  src/semantic/semantic.c
  src/semantic/port.c
  src/d1/d1_gguf.c
  src/d1/d1_kernels.c
  src/d1/d1_forward.c
  src/d1/d1_tok.c
  src/api/http_server.c
  src/vector/backend.c)
target_include_directories(xksm
  PUBLIC  ${CMAKE_CURRENT_SOURCE_DIR}/include
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/core ${CMAKE_CURRENT_SOURCE_DIR}/src/artichoke ${CMAKE_CURRENT_SOURCE_DIR}/src/scheduler)
target_link_libraries(xksm PUBLIC Threads::Threads m)
target_compile_options(xksm PRIVATE ${XKSM_WARN})

add_executable(xksm_cli cli/main.c cli/harness.c)
set_target_properties(xksm_cli PROPERTIES OUTPUT_NAME xksm)
target_link_libraries(xksm_cli PRIVATE xksm)
target_compile_options(xksm_cli PRIVATE ${XKSM_WARN})

if(XKSM_SQLITE_TARGET)
  add_executable(artichoke_cli tools/artichoke_port.c)
  set_target_properties(artichoke_cli PROPERTIES OUTPUT_NAME artichoke)
  target_link_libraries(artichoke_cli PRIVATE xksm ${XKSM_SQLITE_TARGET})
  target_include_directories(artichoke_cli PRIVATE src/core src/artichoke)
  target_compile_options(artichoke_cli PRIVATE ${XKSM_WARN})
  install(TARGETS artichoke_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

enable_testing()
foreach(t artichoke schema sha256 crypto memory cache import structured agents vector search lexical vecstore hybrid linalg semantic concurrency corrupt_edges backup)
  add_executable(test_${t} tests/test_${t}.c)
  target_link_libraries(test_${t} PRIVATE xksm)
  target_include_directories(test_${t} PRIVATE src/core src/artichoke)
  target_compile_options(test_${t} PRIVATE ${XKSM_WARN})
endforeach()
add_test(NAME artichoke COMMAND test_artichoke ${CMAKE_CURRENT_BINARY_DIR}/test_artichoke)
add_test(NAME schema COMMAND test_schema ${CMAKE_CURRENT_BINARY_DIR}/test_schema.xksm)
add_test(NAME sha256 COMMAND test_sha256)
add_test(NAME crypto COMMAND test_crypto ${CMAKE_CURRENT_BINARY_DIR})
add_test(NAME memory COMMAND test_memory ${CMAKE_CURRENT_BINARY_DIR}/test_memory.xksm)
add_test(NAME cache COMMAND test_cache ${CMAKE_CURRENT_BINARY_DIR}/test_cache.xksm)
add_test(NAME import COMMAND test_import ${CMAKE_CURRENT_BINARY_DIR}/test_import.xksm)
add_test(NAME structured COMMAND test_structured ${CMAKE_CURRENT_BINARY_DIR}/test_structured.xksm)
add_test(NAME agents COMMAND test_agents ${CMAKE_CURRENT_BINARY_DIR}/test_agents.xksm)
add_test(NAME cli_harness COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_harness.sh $<TARGET_FILE:xksm_cli> ${CMAKE_CURRENT_BINARY_DIR}/cli_harness)
add_test(NAME vector COMMAND test_vector)
add_test(NAME search COMMAND test_search ${CMAKE_CURRENT_BINARY_DIR}/test_search.xksm)
add_test(NAME lexical COMMAND test_lexical ${CMAKE_CURRENT_BINARY_DIR}/test_lexical.xksm)
add_test(NAME vecstore COMMAND test_vecstore ${CMAKE_CURRENT_BINARY_DIR}/test_vecstore.xksm)
add_test(NAME hybrid COMMAND test_hybrid ${CMAKE_CURRENT_BINARY_DIR}/test_hybrid.xksm)
add_test(NAME linalg COMMAND test_linalg)
add_test(NAME semantic COMMAND test_semantic ${CMAKE_CURRENT_BINARY_DIR}/test_semantic.xksm)
add_test(NAME concurrency COMMAND test_concurrency ${CMAKE_CURRENT_BINARY_DIR}/test_concurrency.xksm)
add_test(NAME corrupt_edges COMMAND test_corrupt_edges ${CMAKE_CURRENT_BINARY_DIR}/test_corrupt_edges.xksm)
add_test(NAME backup COMMAND test_backup ${CMAKE_CURRENT_BINARY_DIR}/test_backup.xksm)

add_executable(test_lifecycle tests/test_lifecycle.c)
target_link_libraries(test_lifecycle PRIVATE xksm)
target_compile_options(test_lifecycle PRIVATE ${XKSM_WARN})
add_test(NAME lifecycle COMMAND test_lifecycle ${CMAKE_CURRENT_BINARY_DIR}/test_lifecycle.art)

add_executable(test_scheduler tests/test_scheduler.c)
target_link_libraries(test_scheduler PRIVATE xksm)
target_compile_options(test_scheduler PRIVATE ${XKSM_WARN})
add_test(NAME scheduler COMMAND test_scheduler ${CMAKE_CURRENT_BINARY_DIR}/test_scheduler.art)

add_executable(test_vec_quant tests/test_vec_quant.c)
target_link_libraries(test_vec_quant PRIVATE xksm m)
target_include_directories(test_vec_quant PRIVATE src/core src/artichoke)
target_compile_options(test_vec_quant PRIVATE ${XKSM_WARN})
add_test(NAME vec_quant COMMAND test_vec_quant ${CMAKE_CURRENT_BINARY_DIR}/test_vec_quant.art)

add_executable(test_ngrams tests/test_ngrams.c)
target_link_libraries(test_ngrams PRIVATE xksm m)
target_include_directories(test_ngrams PRIVATE src/core src/artichoke)
target_compile_options(test_ngrams PRIVATE ${XKSM_WARN})
add_test(NAME ngrams COMMAND test_ngrams ${CMAKE_CURRENT_BINARY_DIR}/test_ngrams.art)

add_executable(test_md_coherence tests/test_md_coherence.c)
target_link_libraries(test_md_coherence PRIVATE xksm m)
target_compile_options(test_md_coherence PRIVATE ${XKSM_WARN})
add_test(NAME md_coherence COMMAND test_md_coherence $<TARGET_FILE:xksm_cli> ${CMAKE_CURRENT_BINARY_DIR}/test_md_coherence.work)

add_executable(test_pteca tests/test_pteca.c)
target_link_libraries(test_pteca PRIVATE xksm m)
target_include_directories(test_pteca PRIVATE src/core src/artichoke)
target_compile_options(test_pteca PRIVATE ${XKSM_WARN})
add_test(NAME pteca COMMAND test_pteca $<TARGET_FILE:xksm_cli> ${CMAKE_CURRENT_BINARY_DIR}/test_pteca.work)

add_executable(test_optimizer tests/test_optimizer.c)
target_link_libraries(test_optimizer PRIVATE xksm m)
target_compile_options(test_optimizer PRIVATE ${XKSM_WARN})
add_test(NAME optimizer COMMAND test_optimizer ${CMAKE_CURRENT_BINARY_DIR}/test_optimizer.art)

add_executable(bench_sha256 benchmarks/bench_sha256.c)
target_include_directories(bench_sha256 PRIVATE src/core)
target_link_libraries(bench_sha256 PRIVATE xksm)
target_compile_options(bench_sha256 PRIVATE ${XKSM_WARN})

add_executable(bench_insert benchmarks/bench_insert.c)
target_link_libraries(bench_insert PRIVATE xksm)
target_compile_options(bench_insert PRIVATE ${XKSM_WARN})

add_executable(bench_get benchmarks/bench_get.c)
target_link_libraries(bench_get PRIVATE xksm)
target_compile_options(bench_get PRIVATE ${XKSM_WARN})

add_executable(bench_vector benchmarks/bench_vector.c)
target_link_libraries(bench_vector PRIVATE xksm)
target_compile_options(bench_vector PRIVATE ${XKSM_WARN})

add_executable(bench_hook_recall benchmarks/bench_hook_recall.c)
target_include_directories(bench_hook_recall PRIVATE src/core)
target_link_libraries(bench_hook_recall PRIVATE xksm)
target_compile_options(bench_hook_recall PRIVATE ${XKSM_WARN})

add_executable(bench_threads benchmarks/bench_threads.c)
target_link_libraries(bench_threads PRIVATE xksm)
target_compile_options(bench_threads PRIVATE ${XKSM_WARN})

add_executable(bench_search benchmarks/bench_search.c)
target_link_libraries(bench_search PRIVATE xksm)
target_compile_options(bench_search PRIVATE ${XKSM_WARN})

add_executable(bench_wiki benchmarks/bench_wiki.c)
target_link_libraries(bench_wiki PRIVATE xksm)
target_compile_options(bench_wiki PRIVATE ${XKSM_WARN})

add_executable(eval_retrieval benchmarks/eval_retrieval.c)
target_link_libraries(eval_retrieval PRIVATE xksm)
target_compile_options(eval_retrieval PRIVATE ${XKSM_WARN})

# Optional OpenCL GPU backend (randomized SVD of the semantic model). Built when OpenCL
# headers and the ICD loader are found; the CPU path stays complete either way.
option(XKSM_OPENCL "Build the OpenCL GPU backend when OpenCL is available" ON)
if(XKSM_OPENCL)
  find_package(OpenCL QUIET)
  if(OpenCL_FOUND)
    set(CL_FILE ${CMAKE_CURRENT_SOURCE_DIR}/backends/opencl/rsvd.cl)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CL_FILE})
    file(READ ${CL_FILE} CL_HEX HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," CL_ARR "${CL_HEX}")
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/generated/rsvd_cl.h
         "/* generated from backends/opencl/rsvd.cl */\nstatic const unsigned char k_rsvd_cl[] = {${CL_ARR} 0x00};\n")
    target_sources(xksm PRIVATE backends/opencl/ocl_rsvd.c)
    target_include_directories(xksm PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
    target_compile_definitions(xksm PRIVATE XKSM_HAVE_OPENCL=1)
    target_link_libraries(xksm PUBLIC OpenCL::OpenCL)
    message(STATUS "xksm: OpenCL backend enabled (${OpenCL_VERSION_STRING})")
  else()
    message(STATUS "xksm: OpenCL not found, GPU backend disabled")
  endif()
endif()
if(XKSM_OPENCL AND OpenCL_FOUND)
  add_executable(test_ocl tests/test_ocl.c)
  target_link_libraries(test_ocl PRIVATE xksm)
  target_include_directories(test_ocl PRIVATE src/core)
  target_compile_options(test_ocl PRIVATE ${XKSM_WARN})
  add_test(NAME ocl COMMAND test_ocl)
endif()

add_executable(bench_semantic benchmarks/bench_semantic.c)
target_link_libraries(bench_semantic PRIVATE xksm)
target_compile_options(bench_semantic PRIVATE ${XKSM_WARN})

# ---- the terminal interface xksm-tui (Rust, std only) against this build's libxksm.a --------
# One build tree, one library: the TUI never links a stale archive from another tree. Off in
# sanitizer builds (an instrumented archive needs the sanitizer runtime in the Rust link).
find_program(CARGO cargo)
if(CMAKE_C_FLAGS MATCHES "sanitize")
  set(XKSM_TUI_DEFAULT OFF)
elseif(CARGO)
  set(XKSM_TUI_DEFAULT ON)
else()
  set(XKSM_TUI_DEFAULT OFF)
endif()
option(XKSM_TUI "Build xksm-tui with cargo and test it (needs cargo; offline)" ${XKSM_TUI_DEFAULT})
if(XKSM_TUI)
  set(XKSM_TUI_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR}/tui-target)
  set(XKSM_TUI_BIN ${XKSM_TUI_TARGET_DIR}/release/xksm-tui)
  install(PROGRAMS ${XKSM_TUI_BIN} DESTINATION ${CMAKE_INSTALL_BINDIR})
  add_custom_target(xksm_tui ALL
    COMMAND ${CMAKE_COMMAND} -E env XKSM_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR}
            CARGO_TARGET_DIR=${XKSM_TUI_TARGET_DIR}
            ${CARGO} build --release --offline --locked --quiet
            --manifest-path ${CMAKE_CURRENT_SOURCE_DIR}/tui/Cargo.toml
    DEPENDS xksm
    BYPRODUCTS ${XKSM_TUI_BIN}
    COMMENT "cargo build xksm-tui"
    VERBATIM)
  add_test(NAME tui_unit
    COMMAND ${CMAKE_COMMAND} -E env XKSM_LIB_DIR=${CMAKE_CURRENT_BINARY_DIR}
            CARGO_TARGET_DIR=${XKSM_TUI_TARGET_DIR}
            ${CARGO} test --release --offline --locked --quiet
            --manifest-path ${CMAKE_CURRENT_SOURCE_DIR}/tui/Cargo.toml)
  add_test(NAME xksm-tui COMMAND sh ${CMAKE_CURRENT_SOURCE_DIR}/tests/xksm-tui.sh
           ${XKSM_TUI_BIN} $<TARGET_FILE:xksm_cli> ${CMAKE_CURRENT_BINARY_DIR}/xksm-tui-scratch)
endif()
find_program(NODE_EXE node)
if(NODE_EXE)
  add_test(NAME omp_ledger COMMAND ${NODE_EXE} ${CMAKE_CURRENT_SOURCE_DIR}/tests/omp_ledger.mjs
           $<TARGET_FILE:xksm_cli>)
endif()
# tests that may initialize an OpenCL platform: driver-internal allocations are suppressed
set_property(TEST semantic APPEND PROPERTY ENVIRONMENT
             "LSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/tests/lsan.supp")
if(TARGET test_ocl)
  set_property(TEST ocl APPEND PROPERTY ENVIRONMENT
               "LSAN_OPTIONS=suppressions=${CMAKE_CURRENT_SOURCE_DIR}/tests/lsan.supp")
endif()

# Optional comparison harness against a llama.cpp embedding model:
#   -DXKSM_LLAMA_DIR=<llama.cpp source> -DXKSM_LLAMA_BUILD=<its build dir>
set(XKSM_LLAMA_DIR "" CACHE PATH "llama.cpp source tree for the embed_llama benchmark")
set(XKSM_LLAMA_BUILD "" CACHE PATH "llama.cpp build tree (bin/libllama.so)")
if(XKSM_LLAMA_DIR AND XKSM_LLAMA_BUILD)
  add_executable(embed_llama benchmarks/embed_llama.c)
  target_include_directories(embed_llama SYSTEM PRIVATE ${XKSM_LLAMA_DIR}/include
                             ${XKSM_LLAMA_DIR}/ggml/include)
  target_link_libraries(embed_llama PRIVATE xksm ${XKSM_LLAMA_BUILD}/bin/libllama.so)
  set_target_properties(embed_llama PROPERTIES BUILD_RPATH ${XKSM_LLAMA_BUILD}/bin)
  target_compile_options(embed_llama PRIVATE ${XKSM_WARN})
endif()
add_executable(static_gguf benchmarks/static_gguf.c)
target_link_libraries(static_gguf PRIVATE xksm m)
target_compile_options(static_gguf PRIVATE ${XKSM_WARN})
if(XKSM_LLAMA_DIR AND XKSM_LLAMA_BUILD)
  # same tool, plus a token-by-token comparison with llama.cpp's tokenizer
  add_executable(distill_llama benchmarks/distill_llama.c)
  target_include_directories(distill_llama SYSTEM PRIVATE ${XKSM_LLAMA_DIR}/include
                             ${XKSM_LLAMA_DIR}/ggml/include)
  target_link_libraries(distill_llama PRIVATE ${XKSM_LLAMA_BUILD}/bin/libllama.so)
  set_target_properties(distill_llama PROPERTIES BUILD_RPATH ${XKSM_LLAMA_BUILD}/bin)
  target_compile_options(distill_llama PRIVATE ${XKSM_WARN})
  add_executable(relate_llama benchmarks/relate_llama.c)
  target_include_directories(relate_llama SYSTEM PRIVATE ${XKSM_LLAMA_DIR}/include
                             ${XKSM_LLAMA_DIR}/ggml/include)
  target_link_libraries(relate_llama PRIVATE m ${XKSM_SQLITE_TARGET} ${XKSM_LLAMA_BUILD}/bin/libllama.so)
  set_target_properties(relate_llama PROPERTIES BUILD_RPATH ${XKSM_LLAMA_BUILD}/bin)
  target_compile_options(relate_llama PRIVATE ${XKSM_WARN})
  add_executable(port_build tools/port_build.c)
  target_include_directories(port_build SYSTEM PRIVATE ${XKSM_LLAMA_DIR}/include
                             ${XKSM_LLAMA_DIR}/ggml/include)
  target_link_libraries(port_build PRIVATE m ${XKSM_SQLITE_TARGET} ${XKSM_LLAMA_BUILD}/bin/libllama.so)
  set_target_properties(port_build PROPERTIES BUILD_RPATH ${XKSM_LLAMA_BUILD}/bin)
  target_compile_options(port_build PRIVATE ${XKSM_WARN})
  add_executable(static_gguf_check benchmarks/static_gguf.c)
  target_compile_definitions(static_gguf_check PRIVATE XKSM_WITH_LLAMA=1)
  target_include_directories(static_gguf_check SYSTEM PRIVATE ${XKSM_LLAMA_DIR}/include
                             ${XKSM_LLAMA_DIR}/ggml/include)
  target_link_libraries(static_gguf_check PRIVATE xksm m ${XKSM_LLAMA_BUILD}/bin/libllama.so)
  set_target_properties(static_gguf_check PROPERTIES BUILD_RPATH ${XKSM_LLAMA_BUILD}/bin)
  target_compile_options(static_gguf_check PRIVATE ${XKSM_WARN})
endif()

# ---- install: the application (binary, agent integrations, docs) and the library ----------
# Application files go to share/xks-memory; memories are data, never installed: the CLI keeps
# them in ~/XKS-memories ($XKSM_HOME): .index/agents.xksm plus one folder per session.
install(TARGETS xksm_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(TARGETS xksm ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES include/xksm.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY integrations/claude-code/ DESTINATION ${CMAKE_INSTALL_DATADIR}/xks-memory/claude-code
        USE_SOURCE_PERMISSIONS)
install(DIRECTORY integrations/agy/ DESTINATION ${CMAKE_INSTALL_DATADIR}/xks-memory/agy
        USE_SOURCE_PERMISSIONS)
install(DIRECTORY integrations/omp/ DESTINATION ${CMAKE_INSTALL_DATADIR}/xks-memory/omp
        USE_SOURCE_PERMISSIONS OPTIONAL)
install(DIRECTORY integrations/codex/ DESTINATION ${CMAKE_INSTALL_DATADIR}/xks-memory/codex
        USE_SOURCE_PERMISSIONS OPTIONAL)
install(DIRECTORY integrations/cursor/ DESTINATION ${CMAKE_INSTALL_DATADIR}/xks-memory/cursor
        USE_SOURCE_PERMISSIONS OPTIONAL)
install(FILES README.md LICENSE CHANGELOG.md docs/INSTALL.md docs/EMBEDDING.md docs/AGENTS_INTEGRATION.md
        DESTINATION ${CMAKE_INSTALL_DOCDIR} OPTIONAL)

add_executable(test_infini_tail tests/test_infini_tail.c)
target_link_libraries(test_infini_tail PRIVATE xksm m)
target_include_directories(test_infini_tail PRIVATE src/core src/artichoke)
target_compile_options(test_infini_tail PRIVATE ${XKSM_WARN})
add_test(NAME infini_tail COMMAND test_infini_tail ${CMAKE_CURRENT_BINARY_DIR}/test_infini_tail.art)

add_executable(test_stream tests/test_stream.c)
target_link_libraries(test_stream PRIVATE xksm m)
target_include_directories(test_stream PRIVATE src/core src/artichoke)
target_compile_options(test_stream PRIVATE ${XKSM_WARN})
add_test(NAME stream COMMAND test_stream ${CMAKE_CURRENT_BINARY_DIR}/test_stream.art)
