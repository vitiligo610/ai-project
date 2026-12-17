**Muhammad Mohid Mughal (486681) | Ahmed Javed (466570) | Sabahat Ul Hasan (462050) | Danyal Munib (461284)**

*CSP, limit 30 s per run, one run each, seed 585 derived from the CMS IDs; min-conflicts 'tried' = value changes*

| instance | method | solved | assignments tried | seconds |
|---|---|---|---|---|
| daily (47 parcels) | backtracking + MRV + forward checking | yes | 47 | 0.01 |
| daily (47 parcels) | backtracking, plain (no MRV, no forward checking) | yes | 68 | 0.00 |
| daily (47 parcels) | min-conflicts | yes | 21 | 0.00 |
| stress (139 parcels) | backtracking + MRV + forward checking | yes | 139 | 0.02 |
| stress (139 parcels) | backtracking, plain (no MRV, no forward checking) | no (limit) | 2000001 | 1.62 |
| stress (139 parcels) | min-conflicts | yes | 1810 | 0.37 |
