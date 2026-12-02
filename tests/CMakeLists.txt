
configure_lit_site_cfg(
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.site.cfg.py.in
  ${CMAKE_CURRENT_BINARY_DIR}/lit.site.cfg.py
  MAIN_CONFIG
  ${CMAKE_CURRENT_SOURCE_DIR}/lit.cfg.py
)

set(MY_TEST_DEPENDS
  FileCheck count not
  reg_test_opt
)

add_lit_testsuite(check-my-project "Running the my-project regression tests"
  ${CMAKE_CURRENT_BINARY_DIR}
  DEPENDS ${MY_TEST_DEPENDS}
)
set_target_properties(check-my-project PROPERTIES FOLDER "Tests")
