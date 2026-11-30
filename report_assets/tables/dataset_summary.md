| dataset | stage | rows_downloaded | rows_used | features | pct_categorical | pct_positive | majority_baseline | positive_class | source | notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cdc | 1 community screening | 253680 | 20000 | 21 | 0.0 | 13.94 | 0.8606 | prediabetes or diabetes | UCI 891 (ucimlrepo), DOI 10.24432/C53919, updated Fri Nov 03 2023 | stratified subsample 20000 of 253680, seed 42 |
| mi | 2 acute event | 1700 | 1700 | 102 | 0.0 | 15.94 | 0.8406 | death | UCI 579 (ucimlrepo), DOI 10.24432/C53P5M, updated Fri Nov 03 2023 | prediction time point: admission |
| support2 | 3 critical care | 9105 | 9105 | 31 | 19.4 | 25.92 | 0.7408 | died in hospital | UCI 880 (ucimlrepo), DOI 10.3886/ICPSR02957.v2, updated Mon Sep 09 2024 | uses information available by day 3 |
| sepsis | 4 emergency triage | 110341 | 20000 | 3 | 0.0 | 7.36 | 0.9264 | died | UCI 827 (ucimlrepo), DOI 10.24432/C53C8N, updated Fri Nov 03 2023 | primary cohort only; stratified subsample 20000 of 110204, seed 42 |
| diabetes130 | 5 after discharge | 101766 | 20040 | 47 | 83.0 | 11.28 | 0.8872 | readmitted within 30 days | UCI 296 (ucimlrepo), DOI 10.24432/C5230J, updated Tue Sep 24 2024 | removed 2423 expired/hospice encounters; split by patient; literal 'None' lab results read as missing; stratified subsample 20040 of 99343, seed 42 |
