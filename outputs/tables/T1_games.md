**Muhammad Mohid Mughal (486681) | Ahmed Javed (466570) | Sabahat Ul Hasan (462050) | Danyal Munib (461284)**

*40 games per configuration, 7x7 window, slip 0.28; win <= 1.1 x no-rival cost, draw <= 1.35*

| configuration | wins (% [95% Wilson CI]) | draws | losses | cost ratio vs no rival (mean ± CI) | replans/game after slip | replans/game after rival move | undelivered |
|---|---|---|---|---|---|---|---|
| tuned evaluation (depth 4) | 17 (42% [29, 58]) | 6 (15% [7, 29]) | 17 (42% [29, 58]) | 1.46 ± 0.20 | 22.3 | 0.6 | 2 |
| hand-set evaluation (depth 4) | 18 (45% [31, 60]) | 6 (15% [7, 29]) | 16 (40% [26, 55]) | 1.42 ± 0.24 | 21.6 | 0.8 | 3 |
| textbook evaluation (progress only) | 17 (42% [29, 58]) | 7 (18% [9, 32]) | 16 (40% [26, 55]) | 1.33 ± 0.19 | 17.9 | 0.5 | 8 |
| tuned, depth 2 | 13 (32% [20, 48]) | 5 (12% [5, 26]) | 22 (55% [40, 69]) | 1.51 ± 0.24 | 23.9 | 0.8 | 8 |
| tuned, 5x5 window | 21 (52% [37, 67]) | 8 (20% [10, 35]) | 11 (28% [16, 43]) | 1.22 ± 0.16 | 26.0 | 0.9 | 2 |
| tuned, 3x3 window | 24 (60% [45, 74]) | 3 (8% [3, 20]) | 13 (32% [20, 48]) | 1.28 ± 0.19 | 27.4 | 1.4 | 1 |
| no game search (A* only, ignores rival) | 27 (68% [52, 80]) | 7 (18% [9, 32]) | 6 (15% [7, 29]) | 1.21 ± 0.18 | 28.4 | 0.0 | 0 |
