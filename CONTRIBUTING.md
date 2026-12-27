# Contributing to Carrier

Run `python -m pip install -e '.[dev]'`, then `python -m pytest -q` with a C++17 compiler and `ruff check src bench tests examples`. Try `python examples/two_rank.py --pipes` to check actual interprocess traffic.

For a new observation, show why the remote value can be replaced for **every** live output. Add a failing test that saves an extra value across steps. For a codec, compare all packet bytes, both endpoints and checkpoint continuation, including odd tail lengths and subnormals.

Report hardware results with the revision, device and network topology, framework versions, launch commands, rates, seeds, data split and stopping rule. Keep simulated and physical observations separate. Replace a published forecast only by starting a new study with its own path.

Use [GitHub issues](https://github.com/nazeeh111/Carrier/issues) for reproducible, non-sensitive bugs. Please omit credentials, private traces and personal data.
