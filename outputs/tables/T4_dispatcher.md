**Muhammad Mohid Mughal (486681) | Ahmed Javed (466570) | Sabahat Ul Hasan (462050) | Danyal Munib (461284)**

*10 plain-language requests; the three 'scripted' rows test the harness only (a script is not a language model)*

| backend | requests solved | wrong tool | invented value (rejected/failed call) | format error | wrong value in answer |
|---|---|---|---|---|---|
| scripted, perfect (not an LLM) | 10/10 | 0 | 1 | 0 | 0 |
| scripted with injected faults, validator ON (not an LLM) | 4/10 | 3 | 4 | 1 | 1 |
| scripted with injected faults, validator OFF (not an LLM) | 4/10 | 3 | 3 | 1 | 2 |
