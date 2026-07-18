# rf_fixed_precomp_hide

RF fingerprint hiding experiments with fixed transmitter-side pre-compensation.

This repository currently contains only the global configuration, utility
helpers, placeholder modules, and smoke-test entry points. Training logic and
signal-processing implementations are intentionally deferred to later steps.

## Quick Check

```bash
python scripts/00_smoke_test.py --config configs/snr20.yaml
python -m pytest tests/test_imports.py
```
