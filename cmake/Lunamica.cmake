option(LUNAMICA_RUST "Use Rust policy functions and build the Lunamica launcher" ON)
if(NOT LUNAMICA_RUST)
    return()
endif()
find_program(LUNA_CARGO cargo REQUIRED)
set(LUNA_TARGET "${CMAKE_CURRENT_BINARY_DIR}/cargo")
set(LUNA_LIB "${LUNA_TARGET}/release/liblunamica_policy.a")
set(LUNA_CLI "${LUNA_TARGET}/release/lunamica")
file(GLOB_RECURSE LUNA_SOURCES CONFIGURE_DEPENDS "crates/*.rs" "crates/*/Cargo.toml")
add_custom_command(
    OUTPUT "${LUNA_LIB}" "${LUNA_CLI}"
    COMMAND "${LUNA_CARGO}" build --release --workspace --offline --locked --target-dir "${LUNA_TARGET}"
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS Cargo.toml Cargo.lock ${LUNA_SOURCES}
    VERBATIM
)
add_custom_target(luna_rust DEPENDS "${LUNA_LIB}" "${LUNA_CLI}")
add_dependencies(mometal_host luna_rust)
target_compile_definitions(mometal_host PRIVATE LUNAMICA_RUST=1)
target_link_libraries(mometal_host PUBLIC "${LUNA_LIB}")
add_custom_target(lunamica ALL
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${LUNA_CLI}" "$<TARGET_FILE_DIR:mometal>/lunamica"
    DEPENDS mometal luna_rust
    VERBATIM
)
if(BUILD_TESTING)
    add_executable(test_lunamica tests/lunamica_policy.cpp)
    add_dependencies(test_lunamica luna_rust)
    target_include_directories(test_lunamica PRIVATE src/server)
    target_link_libraries(test_lunamica PRIVATE "${LUNA_LIB}")
    add_test(NAME lunamica_policy COMMAND test_lunamica)
    add_executable(test_ht_ane_policy tests/ht_ane_policy.cpp)
    target_include_directories(test_ht_ane_policy PRIVATE src/core src/models/qwen4)
    target_compile_options(test_ht_ane_policy PRIVATE -UNDEBUG)
    add_dependencies(test_lunamica test_ht_ane_policy)
    add_test(NAME lunamica_ane_policy COMMAND test_ht_ane_policy)
    add_test(NAME lunamica_cli COMMAND "$<TARGET_FILE_DIR:mometal>/lunamica" --version)
endif()
if(BUILD_TESTING AND Python3_Interpreter_FOUND)
    set(LUNA_LAYOUT "${CMAKE_CURRENT_BINARY_DIR}/lunamica_layout.cpp")
    add_custom_command(
        OUTPUT "${LUNA_LAYOUT}"
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/generate_layout.py" "${LUNA_LAYOUT}"
        DEPENDS tests/generate_layout.py src/server/server.cpp src/models/qwen4/qwen4_forward.mm
        VERBATIM
    )
    add_executable(test_luna_layout "${LUNA_LAYOUT}")
    add_dependencies(test_luna_layout luna_rust)
    target_compile_options(test_luna_layout PRIVATE -UNDEBUG)
    target_include_directories(test_luna_layout PRIVATE src/server src/core)
    target_compile_definitions(test_luna_layout PRIVATE LUNAMICA_RUST=1)
    target_link_libraries(test_luna_layout PRIVATE "${LUNA_LIB}")
    add_test(NAME lunamica_layout COMMAND test_luna_layout)
endif()
