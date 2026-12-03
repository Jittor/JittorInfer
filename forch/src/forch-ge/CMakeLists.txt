add_subdirectory(tests)

set(ASCEND_INSTALL_PATH $ENV{ASCEND_HOME_PATH})
set(ASCEND_LIB_DIR ${ASCEND_INSTALL_PATH}/lib64)
message(STATUS "ASCEND_LIB_DIR = ${ASCEND_LIB_DIR}")

# Consume the library and headers produced by script/build-es.sh.
set(es_library ${FORCH_ES_ROOT}/lib64/libes_all.so)
set(es_include_dir ${FORCH_ES_ROOT}/include/es_all)

if(NOT FORCH_ES_ROOT OR NOT EXISTS "${es_library}" OR
   NOT EXISTS "${es_include_dir}/es_Add_c.h")
  message(FATAL_ERROR
    "Set FORCH_ES_ROOT to the es_all install prefix produced by script/build-es.sh "
    "(expected lib64/libes_all.so and include/es_all/es_Add_c.h).")
endif()

add_library(forch-es SHARED IMPORTED)
set_target_properties(forch-es PROPERTIES
  IMPORTED_LOCATION "${es_library}"
  INTERFACE_INCLUDE_DIRECTORIES "${es_include_dir}"
)

find_library(GE_ES_BASE      NAMES eager_style_graph_builder_base REQUIRED HINTS ${ASCEND_LIB_DIR})

find_library(GE_GRAPH        NAMES graph        REQUIRED HINTS ${ASCEND_LIB_DIR})
find_library(GE_GRAPH_BASE   NAMES graph_base   REQUIRED HINTS ${ASCEND_LIB_DIR})
find_library(GE_C_SEC        NAMES c_sec        REQUIRED HINTS ${ASCEND_LIB_DIR})
find_library(GE_RUNNER_V2    NAMES ge_runner_v2 REQUIRED HINTS ${ASCEND_LIB_DIR})

add_subdirectory(shim)

add_library(forch-ge SHARED
  backend.cpp
  common.cpp
  graph.cpp
  init.cpp
)
target_include_directories(forch-ge PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/shim    # for ge_session_shim.h
  # CANN Toolkit headers. The ge subdirectory provides esb_funcs.h.
  ${ASCEND_INSTALL_PATH}/include
  ${ASCEND_INSTALL_PATH}/include/ge
)
add_subdirectory(ops)

# Keep es_all ahead of ES base so generated symbols such as EsAdd resolve
# before the weak placeholders in ES base.
target_link_libraries(forch-ge PRIVATE
  forch-ge-shim
  forch-es
  ${GE_ES_BASE}
  ${GE_GRAPH}
  ${GE_GRAPH_BASE}
  ${GE_C_SEC}
  ${GE_RUNNER_V2}
)

# The public GE constructor takes AscendDevice; propagate its library.
target_link_libraries(forch-ge PUBLIC forch forch-ascend)

# Load the installed libes_all.so from the same directory as libforch-ge.so.
set_property(TARGET forch-ge APPEND PROPERTY INSTALL_RPATH "$ORIGIN")

install(TARGETS forch-ge
  EXPORT forchGETargets
  LIBRARY DESTINATION lib
)
# Give GE its own export so the package config can load it on demand.
install(EXPORT forchGETargets
  NAMESPACE forch::
  DESTINATION lib/cmake/forch
)
install(FILES "${es_library}" DESTINATION lib)

# The package config resolves the installed GE target's CANN dependencies.
target_link_libraries(forch-ge INTERFACE
  $<INSTALL_INTERFACE:forch::forch-ge-cann>
)
target_include_directories(forch-ge INTERFACE
  $<INSTALL_INTERFACE:include>
)
