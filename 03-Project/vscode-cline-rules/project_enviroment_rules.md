
# Conda Environment Enforcement

This project MUST use the following Conda environment:

Environment name: fem-ai

## Mandatory Rules

1. Always use the fem-ai Conda environment
   when executing Python code.

2. Never use system Python or the base environment.

3. Never execute Python scripts using plain
   `python script.py`.

4. Always execute Python scripts using:

   conda run -n fem-ai python script.py

5. Always execute pytest using:

   conda run -n fem-ai python -m pytest tests/

6. Before running Python code, verify the
   interpreter:

   conda run -n fem-ai python -c
   "import sys; print(sys.executable)"

7. Do not install packages into base.

8. Do not change the Conda environment or
   install dependencies without user approval.

9. If the fem-ai environment does not exist,
   stop and report the problem.

10. Never silently switch to another Python
    interpreter.

