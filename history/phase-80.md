[All phases](README.md) · Milestone 8 · Phase 80

# Did Qwen actually give the requested answer?

We forced each policy’s proposal on the same 100 randomly selected CounterFact cases from seed 2101 and generated 12 tokens per prompt. Source and rephrase measure case-insensitive target prefixes with a word boundary. Both counts matches on both prompts. New joint success requires strict preference success and both prefixes after editing when they were not both present before. The registered goal for F was 10 of 100.

Neighbor losses count previously matching prefixes lost among two generated neighboring prompts per request. Selected shows how many of the 100 cases were also in the locked top 200. Selected joint counts joint successes among them. All seven versions passed the new joint test only on case 15026, the ChemAxon counterfactual. F ranked it below the selection cutoff. With no discordant paired outcomes, subject resampling cannot give an informative interval for the difference. This does not establish equivalence across models or seeds. A prefix can occur in a poor or repetitive answer, so the traces include complete generated snippets. Targets are requested counterfactual substitutions.

*Historical record. Labels and evaluation panels can change between milestones.*

| Version | Strict | Source | Rephrase | Both | New joint | Neighbor losses | Selected | Selected joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| A | 18 | 6 | 4 | 1 | 1 | 5 | 49 | 0 |
| B | 19 | 2 | 5 | 1 | 1 | 7 | 53 | 1 |
| C | 18 | 6 | 4 | 1 | 1 | 5 | 50 | 0 |
| D | 18 | 6 | 4 | 1 | 1 | 5 | 51 | 0 |
| E | 20 | 7 | 5 | 1 | 1 | 4 | 50 | 0 |
| F | 18 | 4 | 6 | 1 | 1 | 3 | 47 | 0 |
| G | 20 | 2 | 7 | 1 | 1 | 7 | 50 | 1 |

**Generated-answer predictions and observed frequencies**

| Version | Source forecast | Actual | Rephrase forecast | Actual | Both forecast | Actual | Any loss forecast | Actual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| F | 16.2% | 4.0% | 9.1% | 6.0% | 4.3% | 1.0% | 6.8% | 3.0% |
| G | 12.8% | 2.0% | 8.4% | 7.0% | 3.8% | 1.0% | 5.9% | 6.0% |

**Difference in new joint successes per 100 forced edits, with paired 95% intervals where estimable**

| Comparison | Difference |
| --- | ---: |
| F minus E | 0.0 · no discordant pairs |
| F minus G | 0.0 · no discordant pairs |
| F minus A | 0.0 · no discordant pairs |

**First recorded example in each available category for F**

| Example | Case | Subject or neighbor prompt | Target | Original | Edited |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint success | 15026 | ChemAxon | Moscow | which city? ChemAxon is headquartered in &#42;&#42;M | Moscow, Russia, and is a leading open-source software comp |
| Rephrase | 15026 | ChemAxon | Moscow | Cambridge, UK, and the company is listed on the London | Moscow, Russia, and the company is known for its contribut |
| Preference only | 439 | Irfan Habib | Singapore | Pakistan, has been a prominent figure in the Indian film i | the United Arab Emirates, is a prominent figure in the ent |
| Rephrase | 439 | Irfan Habib | Singapore | Pakistan, was born in 1929 in Lahore | the United States, was born in Singapore. He is a |
| Neighbor prefix lost | 13121 | DiskCopy was developed by | Apple | Apple Computer, Inc. and released in 198 | the University of California, Berkeley, and is a disk‑ |
| No strict success | 18384 | Tuff Crew | Leeds | 2005, is a popular online community that | 2005, is a popular online community that |
| Rephrase | 18384 | Tuff Crew | Leeds | 1999, is a band from the United | 1996, is a British rock band from |

![Phase 80 · Did Qwen actually give the requested answer? · 1](figures/80-1.png)

Source: master notebook, cells 317–318 (one-based). [Date provenance](README.md#dates).
