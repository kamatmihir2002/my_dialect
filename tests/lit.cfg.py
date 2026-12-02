import os
import lit.formats
from lit.llvm import llvm_config

config.name = 'MYDIALECT_TEST'
config.test_format = lit.formats.ShTest(llvm_config.use_lit_shell)
config.suffixes = ['.mlir']
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.my_obj_root, 'test')

# Add build bin directories to PATH
llvm_config.with_environment('PATH', config.llvm_tools_dir, append_path=True)
llvm_config.with_environment('PATH', config.my_tools_dir, append_path=True)

# Register tool substitutions for // RUN: lines
tools = ['reg_test_opt', 'FileCheck']
tool_dirs = [config.my_tools_dir, config.llvm_tools_dir]
llvm_config.add_tool_substitutions(tools, tool_dirs)
