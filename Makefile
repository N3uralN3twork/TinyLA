run_cpp_json:
	cmake --build .\cmake-build-release --target run_benchmarks_json

run_cpp_table:
	cmake --build .\cmake-build-release --target run_benchmarks

run_python_json:
	uv run python ".\python\python_benchmarks.py"

compare:
	uv run python ".\python\compare_results.py"