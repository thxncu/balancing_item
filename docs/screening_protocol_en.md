# Screening protocol (English translation)

The original is in Korean (`SFCD_screening_protocol.md`, SHA-256 17c857a146050f6ef56455aee7a4f3155524b50695e133ef06f9dba0b2808744). It was written on 22 December 2026 before the data were obtained and was not changed afterwards. It was not lodged with a public registry.

**Purpose.** One search for official statistics in which correcting record errors changes the coefficients of a decision rule. If none passes, that result is reported.

**Sources.** A: JODI-Oil crude oil, by country, from 2002. B: JODI-Gas, by country, from 2009. C: EIA coal in the electric power sector, by state. Eurostat gas balances only to confirm a European case from B. United States oil and gas are excluded because they had been analysed. Decision: imports or exports, whichever is larger on average (A, B); receipts (C). Other items form one error-free flow.

**Stage 0, eligibility.** (1) Stock and all flows without a gap for at least 120 months; the longest run is used. (2) Remainder different from zero in at least 90% of months. (3) Excluded if the country notes say that a stock or flow is derived from the identity.

**Stage 1, bound.** Largest possible error variance (half the remainder's variance for the stock, all of it for a flow) at least 0.2 of the variance of the lagged record given the other regressors. Coefficients: stock level and own lag of the decision.

**Stage 2, evidence.** (1) Estimated error variance at least twice its standard error. (2) For the stock, first autocorrelation of the remainder below −1/√n. (3) Second autocorrelation within ±2/√n. (4) No error variance significantly negative at 5%.

**Stage 3, materiality.** (1) |hybrid − least squares| at least one least-squares standard error. (2) Difference significant at 5% after Holm's adjustment over all coefficients that pass stage 2. (3) Same sign in both halves of the sample. The size of the test of the difference is checked by simulation before use.

**Rules.** No second search. All balances examined and the stage at which they fail are disclosed. The thresholds are choices of this protocol, not standards of the field.

## Decisions that the protocol left open, and one departure
- Units: million cubic metres for gas; for oil the unit in which the country reports according to the JODI country notes. A balance counts as closed if it closes in any published unit.
- Missing entries of the items that form the error-free flow are set to zero.
- The JODI country note for the Philippines says that the stock change is calculated as a residual, so the crude-oil balance of the Philippines was excluded under stage 0 (3). The JODI-Gas download has no country notes.
- Coal: the stock is missing for every state in September 2017, so no state has 120 months. The check with runs of 100 months is a departure and is reported apart.
