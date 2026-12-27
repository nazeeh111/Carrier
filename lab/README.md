# Carrier Link Lab

Open [index.html](index.html) from a checkout in a browser with JavaScript enabled. The files work offline. The single-file HTML release embeds the font, license, data and code.

1. Select a link, one-device control and time or cost as the objective.
2. Change the bandwidth, one-way delay, second accelerator's hourly price or egress price. The estimated plan changes with the inputs. You can also click or drag in the bandwidth plot.
3. Inspect the release times and scheduled messages. A compact protocol does not necessarily minimize time.
4. Compare with the held-out table at either loss target. Custom link settings affect only the forecast. The replay table always names its original scenario.

The browser recomputes the Pareto frontier from the original pilot counts, with the same affine cost coefficients used by Python. The two-device decision is relative to the selected one-device baseline. Units are decimal. The study makes no claim about real accelerator throughput.

## Verify

```sh
python scripts/build_lab.py --bundle
node lab/check.cjs
node lab/interactions.cjs
```

The first command writes the single-file version in `dist/`. The checks compare 108 decisions with the sealed forecast, then exercise control logic with an in-memory event adapter. They do not test browser layout.

[Public Sans](https://github.com/uswds/public-sans) is bundled under the [SIL Open Font License](fonts/OFL.txt). All other data come from the [Carrier study](../results/README.md).
