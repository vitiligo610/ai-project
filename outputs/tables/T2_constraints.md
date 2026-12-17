**Muhammad Mohid Mughal (486681) | Ahmed Javed (466570) | Sabahat Ul Hasan (462050) | Danyal Munib (461284)**

*Constraints of the scheduling CSP*

| constraint | meaning | scope |
|---|---|---|
| (a) delivery window | slot in [e; e+2] | unary; in the domain |
| (b) capability | fragile/hazmat only on capable vehicles (vehicle 1) | unary; in the domain |
| (c) capacity | <= 7 parcels per trip | per (vehicle; slot) |
| (d) travel time | cheapest-insertion round trip; OEL cost matrix of the slot; <= 220 | per (vehicle; slot); checked with cost() |
| (e) depot bays | at most 2 vehicles leave in a slot | per slot |
| (f) twist rule | hazmat is not driven in rush-hour slots; peak slots use the peak cost matrix | unary + (d) |
