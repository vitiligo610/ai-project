**Muhammad Mohid Mughal (486681) | Ahmed Javed (466570) | Sabahat Ul Hasan (462050) | Danyal Munib (461284)**

*Exact inference vs our own rejection sampling; error columns: mean absolute error over 100 repeats (N=1000) / 20 repeats (N=100000)*

| query | exact (pgmpy) | rejection N=1000 | accepted | mean |error| ± CI (repeats) | rejection N=100000 | accepted | mean |error| ± CI |
|---|---|---|---|---|---|---|---|
| Q1  P(Delay=delayed) | 0.3215 | 0.3520 | 1000 | 0.0125 ± 0.0020 | 0.3236 | 100000 | 0.0011 ± 0.0004 |
| Q2  P(Delay=delayed | RushHour=peak; Weather=rain) | 0.6430 | 0.6220 | 164 | 0.0291 ± 0.0044 | 0.6383 | 14911 | 0.0026 ± 0.0011 |
| Q3  P(SensorOutage=outage | Delay=delayed) | 0.1223 | 0.1275 | 345 | 0.0153 ± 0.0025 | 0.1234 | 32182 | 0.0008 ± 0.0003 |
| Q4  P(SensorOutage=outage | Delay=delayed; Weather=rain) | 0.1073 | 0.1000 | 180 | 0.0169 ± 0.0024 | 0.1056 | 18052 | 0.0014 ± 0.0006 |
| Q5  P(RushHour=peak | Congestion=high) | 0.7558 | 0.7827 | 382 | 0.0192 ± 0.0028 | 0.7570 | 37644 | 0.0024 ± 0.0008 |
| Q6  P(RushHour=peak | Congestion=high; Roadworks=active) | 0.6914 | 0.6790 | 81 | 0.0409 ± 0.0051 | 0.6895 | 8809 | 0.0047 ± 0.0013 |
