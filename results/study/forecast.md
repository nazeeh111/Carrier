# Prospective decisions for 18 simulated links

Frozen before held-out training and link replay. See [all schedules, assumptions and source digests](forecast.json), [digest](forecast.sha256) and [design](../../docs/study.md). The forecast uses the early stopping point of each selected development trial. An elapsed speedup above 1 favors two devices. A cost ratio below 1 favors two devices. The schedule is optimized separately for each criterion. Prices are hypothetical.

| Link | Gbit/s | One-way µs | Faster vs one sign | Cost vs one sign | Faster vs AdamW | Cost vs AdamW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fabric400 | 400 | 0.9 | 1.396× | 1.432× | 0.724× | 2.762× |
| fabric100 | 100 | 4 | 1.376× | 0.959× | 0.713× | 1.850× |
| rack50 | 50 | 8 | 1.350× | 1.482× | 0.700× | 2.858× |
| rack25 | 25 | 16 | 1.303× | 1.013× | 0.675× | 1.954× |
| campus10 | 10 | 25 | 1.223× | 1.635× | 0.634× | 3.153× |
| campus5 | 5 | 40 | 1.136× | 1.039× | 0.589× | 2.003× |
| metro40 | 40 | 225 | 1.022× | 1.175× | 0.530× | 2.265× |
| metro10 | 10 | 125 | 0.996× | 3.337× | 0.517× | 6.437× |
| regional25 | 25 | 450 | 0.818× | 1.651× | 0.424× | 3.184× |
| wan100 | 100 | 2400 | 0.331× | 3.320× | 0.172× | 6.403× |
| studio2 | 2 | 28 | 1.080× | 1.037× | 0.560× | 2.000× |
| office1 | 1 | 18 | 1.019× | 1.158× | 0.528× | 2.233× |
| metered1 | 1 | 70 | 0.877× | 7.217× | 0.455× | 13.919× |
| fiber750 | 0.75 | 12 | 0.985× | 1.117× | 0.511× | 2.154× |
| fiber500 | 0.5 | 25 | 0.858× | 1.341× | 0.445× | 2.586× |
| broadband200 | 0.2 | 180 | 0.455× | 2.331× | 0.236× | 4.495× |
| distant2 | 2 | 6500 | 0.127× | 19.568× | 0.066× | 37.739× |
| satellite50 | 0.05 | 24000 | 0.019× | 76.594× | 0.010× | 147.716× |
