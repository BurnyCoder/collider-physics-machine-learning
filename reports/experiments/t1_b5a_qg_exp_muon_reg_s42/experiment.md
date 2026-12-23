# B5a · paused

Latest checkpoint 40,000, last log step 42,600, best logged validation AUC 0.910177 at step 35,000. No frozen test result. Progress after the latest saved checkpoint is not resumable from the logs.

The original B5a attempt remains paused. The new comparison with M4a uses a separate fit. A shared nominal seed does not turn these attempts into independent replications.

[Config](../../../configs/t1_b5a_qg_exp.yaml) · [Telemetry](../../../results/_provenance.json) · [Learnings](learnings.md)

| Step | Val loss | Val AUC | Val R50 | Val R30 |
| --- | ---: | ---: | ---: | ---: |
| 5000 | 0.40654 | 0.897174 | 33.14 | 90.33 |
| 10000 | 0.39335 | 0.904567 | 36.3 | 91.36 |
| 15000 | 0.3847 | 0.907289 | 37.14 | 92.69 |
| 20000 | 0.38744 | 0.90616 | 37.49 | 95.74 |
| 25000 | 0.38321 | 0.908355 | 38.25 | 101.51 |
| 30000 | 0.38259 | 0.909245 | 37.75 | 100.24 |
| 35000 | 0.38145 | 0.910177 | 38.71 | 99.31 |
| 40000 | 0.38208 | 0.909952 | 39.97 | 97.19 |
