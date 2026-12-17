**Muhammad Mohid Mughal (486681) | Ahmed Javed (466570) | Sabahat Ul Hasan (462050) | Danyal Munib (461284)**

*Depot -> cell (16, 10); scenario: rain, rush hour (slot 2), roadworks in corridor 1 (east, where the depot is), sensors ok; P(delay) = 0.77 inside roadworks, 0.61 elsewhere; lambda = 0.6*

| planner | base cost of its route | risk-adjusted cost of its route | share of the route inside the roadworks corridor |
|---|---|---|---|
| plain A* (cost c) | 91.5 | 126.1 | 45% |
| risk-aware A* (cost c(1+lambda P)) | 92.0 | 123.2 | 0% |
