cmake_minimum_required(VERSION 3.18)
# Standalone project used by script/build-es.sh to generate ES bindings.
project(ForchES LANGUAGES CXX)

if(NOT IS_DIRECTORY "$ENV{ASCEND_HOME_PATH}/include/ge/cmake")
  message(FATAL_ERROR "Source CANN's set_env.sh before building es_all")
endif()

list(PREPEND CMAKE_MODULE_PATH "$ENV{ASCEND_HOME_PATH}/include/ge/cmake")
find_package(GenerateEsPackage REQUIRED)

# Point the generator at the built-in operator prototypes from the active toolkit.
add_library(opgraph_all INTERFACE)
set_target_properties(opgraph_all PROPERTIES
  INTERFACE_LIBRARY_OUTPUT_DIRECTORY "$ENV{ASCEND_HOME_PATH}/opp/built-in/op_proto"
)

# Stage the output in the build tree so it can be reused across install prefixes.
set(es_output "${CMAKE_CURRENT_BINARY_DIR}/output")
add_es_library(
  ES_LINKABLE_AND_ALL_TARGET es_all
  OPP_PROTO_TARGET opgraph_all
  OUTPUT_PATH "${es_output}"
)

install(FILES "${es_output}/lib64/libes_all.so" DESTINATION lib64)
install(DIRECTORY "${es_output}/include/es_all" DESTINATION include)
