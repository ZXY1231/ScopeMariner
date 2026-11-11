# Quality Gates (Must Pass Before Commit)

```bash
# Resolve model file: experiment-specific if set, else project default
MODEL_FILE="${EXP_MODEL_FILE:-{{MODEL_FILE}}}"
python -m py_compile $MODEL_FILE                         # Syntax check
python $MODEL_FILE {{SMOKE_TEST_ARGS}}                   # Smoke test
python -m pytest tests/ --tb=short                       # Schema tests
```
