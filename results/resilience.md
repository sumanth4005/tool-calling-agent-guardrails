# Task success rate (30 tasks x 10 seeds per cell, tool timeout rate 0.15)

Columns: probability that a model output is invalid.

| config           |   0.0 |   0.1 |   0.2 |   0.3 |
|:-----------------|------:|------:|------:|------:|
| naive            | 0.783 | 0.59  | 0.44  | 0.33  |
| + validation     | 0.783 | 0.783 | 0.78  | 0.777 |
| + tool retries   | 1     | 1     | 0.997 | 0.993 |
| + fallback model | 1     | 1     | 1     | 1     |

## All metrics

|   bad_output_rate | config           |   success |   avg_steps |   fallback_used |
|------------------:|:-----------------|----------:|------------:|----------------:|
|               0   | naive            |     0.783 |        2.19 |           0     |
|               0   | + validation     |     0.783 |        2.19 |           0     |
|               0   | + tool retries   |     1     |        2.47 |           0     |
|               0   | + fallback model |     1     |        2.47 |           0     |
|               0.1 | naive            |     0.59  |        2.01 |           0     |
|               0.1 | + validation     |     0.783 |        2.45 |           0     |
|               0.1 | + tool retries   |     1     |        2.76 |           0     |
|               0.1 | + fallback model |     1     |        2.76 |           0.017 |
|               0.2 | naive            |     0.44  |        1.86 |           0     |
|               0.2 | + validation     |     0.78  |        2.73 |           0     |
|               0.2 | + tool retries   |     0.997 |        3.11 |           0     |
|               0.2 | + fallback model |     1     |        3.06 |           0.103 |
|               0.3 | naive            |     0.33  |        1.72 |           0     |
|               0.3 | + validation     |     0.777 |        3.12 |           0     |
|               0.3 | + tool retries   |     0.993 |        3.56 |           0     |
|               0.3 | + fallback model |     1     |        3.36 |           0.217 |
