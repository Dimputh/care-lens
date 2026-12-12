# CARE-Lens data-prep audit (independent re-derivation)

Audit date: 2026-10-06. Every value below comes from fresh pandas code (`reports/data_prep/audit_check.py`) run on the raw parquet files in `data/interim/`. `src/build_dataset.py` was read to understand the intended logic. It was not imported or run. No existing files were modified.

**Result: all 11 claims MATCH. The processed parquet matches the raw-logic rebuild for every person and every compared column.**

| # | Claim | Claimed value | Audit value | Verdict |
|---|---|---|---|---|
| 1a | h225 raw size | 9,797 x 2,761 | 9,797 x 2,761 | MATCH |
| 1b | h234 raw size | 6,078 x 2,735 | 6,078 x 2,735 | MATCH |
| 1c | h213a raw size | 293,125 x 62 | 293,125 x 62 | MATCH |
| 1d | h220a raw size | 279,755 x 64 | 279,755 x 64 | MATCH |
| 2 | After YEARIND==1 | P24 9,569; P25 5,942 | P24 9,569; P25 5,942 | MATCH |
| 3 | After valid outcome (dropped) | P24 9,483 (86); P25 5,899 (43) | P24 9,483 (86); P25 5,899 (43) | MATCH |
| 4a | Final persons | 15,382 | 15,382 | MATCH |
| 4b | Unique DUID households | 7,358 | 7,358 (also 7,358 counting PANEL x DUID) | MATCH |
| 4c | Positives / prevalence | 1,338 / 8.7% | 1,338 / 8.70% | MATCH |
| 4d | LONGWT-weighted prevalence | 7.7% | 7.68% (no zero weights) | MATCH |
| 4e | P24 positives | 857 (9.0%) | 857 (9.04%) | MATCH |
| 4f | P25 positives | 481 (8.2%) | 481 (8.15%) | MATCH |
| 5 | Final file shape / features | 15,382 x 49; 37 features | 15,382 x 49; 37 features (49 = 7 ID/design + 37 features + label + 4 Y2 components) | MATCH |
| 6a | Row count unchanged by Rx join | yes | yes (both panels) | MATCH |
| 6b | No duplicated DUPERSID | yes | unique | MATCH |
| 6c | No DUPERSID in both panels | yes | 0 overlap | MATCH |
| 7 | RX_FILLS_Y1 equals RXTOTY1 | 100% / r = 1.0 | 100.00% exact agreement (0 of 15,382 disagree), r = 1.000000 | MATCH |
| 8a | RXBEGMM negative | ~66.6% h213a; ~65.2% h220a | 66.6%; 65.2% | MATCH |
| 8b | RXDAYSUP outside 1..365 | ~29.0% h213a; ~28.6% h220a | 29.0%; 28.6% | MATCH |
| 8c | Rx rows in matching panel | (not stated) | h213a PANEL 24: 143,741 of 293,125 (other 149,384 are PANEL 23); h220a PANEL 25: 81,101 of 279,755 (PANEL 24: 105,467; PANEL 23: 93,187) | reported |
| 8d | Final persons with at least 1 fill | 62.2% | 62.18% (P24 63.03%, P25 60.81%) | MATCH |
| 9a | Communication items in h234 | absent | ADEXPL2, ADLIST2, ADRESP2, ADPRTM2, ADINST2 are **not in h234** (only the year-2 versions ADEXPL4/ADLIST4/ADRESP4/ADPRTM4/ADINST4 exist) | MATCH |
| 9b | Communication missingness | ~52% P24; 100% P25 | P24 50.9-52.4% (ADINST2 50.9%); P25 100%; pooled 69.8-70.6% | MATCH |
| 9c | UNABLE1 missing | ~90% | P24 90.5%, P25 90.6% | MATCH |
| 9d | ADGENH2/K6SUM2/PHQ22 missing | 34-48% | P24 34.1/34.9/34.1%; P25 47.7/47.8/46.8% | MATCH |
| 9e | Adults (AGEY1X >= 18) | 78.9% | 78.90% (0 missing age) | MATCH |
| 10 | IPDISY1 > 0 | 6.7% pooled; P24 7.1%; P25 6.0% | 6.68%; 7.13%; 5.95% | MATCH |
| 11 | No year-2 feature among the 37 | none | none have suffix 4 or Y2 (list below) | MATCH |
| X | Processed parquet = raw rebuild | - | same person set; label, LONGWT, PANEL, DUID and all 37 features agree for every DUPERSID (NaN treated as equal) | MATCH |

## The 37 features

ADEXPL2, ADLIST2, ADRESP2, ADPRTM2, ADINST2, DLAYPM2, AFRDPM2, RXTOTY1, RX_FILLS_Y1, RX_DRUGS_Y1, RX_DAYSUP_Y1, RX_COVER_Y1, HAVEUS2, OBTOTVY1, OPTOTVY1, ERTOTY1, IPDISY1, DLAYCA2, AFRDCA2, DLAYDN2, AFRDDN2, RTHLTH2, MNHLTH2, ADGENH2, K6SUM2, PHQ22, UNABLE1, AGEY1X, SEX, RACETHX, REGIONY1, MARRYY1X, EDUCYR, POVCATY1, TTLPY1X, INSCOVY1, HIBPDXY1.

None of them ends in 4 or contains Y2. The four Y2_* outcome components (Y2_DLAYCA4, Y2_AFRDCA4, Y2_DLAYPM4, Y2_AFRDPM4) are in the file for EDA only. **They must be excluded from any model matrix.** Including them would leak the label directly.

## Notes and caveats (not mismatches)

1. **RX_FILLS_Y1 and RXTOTY1 are the same variable.** They agree for all 15,382 persons. Keeping both in a model adds a duplicate column with no new information. Drop one, or describe them as the same signal. The agreement does confirm that the panel filter and the left join are correct.
2. **Most Rx file rows belong to other panels.** The Rx files are calendar-year files and cover every panel in the field that year. In h220a, only 29% of rows are Panel 25. The PANEL filter is essential: without it, Panel 24's 2020 (year-2) fills would leak into the analysis.
3. **Some Rx persons are not in the cohort.** 2,623 (h213a P24) and 1,412 (h220a P25) people with fills drop out at the YEARIND or outcome filters. This is expected, because the join is a left join.
4. **RX_DAYSUP_Y1 and RX_COVER_Y1 are NaN when a person has no fills or no valid days-supply.** Only fills and drugs are set to 0. This is intended, but the modelling step needs to handle it.
5. **Communication is not observed in P25.** The communication signal comes from P24 only, so "communication null" findings rest on about 4,500 P24 respondents.
6. **DUID collisions.** The 7,358 households count is the same whether or not it is keyed by PANEL, so DUIDs do not collide across panels.
7. **Rounding.** All percentages in the report are rounded correctly from the audit values.
