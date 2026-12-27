# Carrier 0.1.0 downloads

Built from [the verified source](https://github.com/nazeeh111/Carrier/tree/de9feb306e2b2040954bd4a3c7e299f77735cd30). Each file is also reachable from the [release](https://github.com/nazeeh111/Carrier/releases/tag/v0.1.0).

| File | Use |
| --- | --- |
| [Carrier-lab.html](Carrier-lab.html) | Download the raw file, then open it locally. The entire interactive study is embedded. |
| [Python wheel](carrier_optim-0.1.0-py3-none-any.whl) | Install the library and CLI with Python 3.11+ and a compatible PyTorch build. |
| [Source distribution](carrier_optim-0.1.0.tar.gz) | Reproduce the research. Includes source, data, tests, traces, Lean proof and generated kernels. |
| [SHA256SUMS](SHA256SUMS) | Verify all three files with the command below. |

From this directory after cloning the repository, run the following in a fresh Python environment.

```sh
shasum -a 256 -c SHA256SUMS
python -m pip install ./carrier_optim-0.1.0-py3-none-any.whl
carrier demo
```

The lab's calculations and control logic passed offline checks. Its browser layout was not visually verified. All device times and prices are simulated. [Read the full comparison](../../results/README.md) before using the estimates.
