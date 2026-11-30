# Swift IQ3_S_G8 vs Smart IQ3_S (ISTA) on the P100

## Speed (six floor requests, sampled; median over rounds; decode tok/s)

| case | g8 | smart |
| --- | ---: | ---: |
| first answer, code | 61.4 | 58.6 |
| code | 68.1 | 70.7 |
| prose | 45.7 | 47.1 |
| thinking on, code | 51.9 | 47.9 |
| ~10K-token prompt | 46.9 | 49.3 |
| ~18K-token prompt | 56.3 | 56.5 |
| **floor** | **45.7** | **47.1** |
| average | 55.0 | 55.0 |
| prompt tok/s, 10K | 390 | 386 |
| prompt tok/s, 18K | 400 | 408 |
| drafts kept | 78% | 77% |
| load s | 40 | 40 |
| rounds | 3 | 3 |

## Quality (22 exact-answer reasoning questions + 10 code tasks with hidden tests; thinking on, sampled)

| | g8 | smart |
| --- | ---: | ---: |
| reasoning correct | 41/44 | 42/44 |
| code correct | 20/20 | 20/20 |
| **all correct** | **61/64** | **62/64** |
| median tokens per answer | 801 | 825 |
| total tokens | 113502 | 148345 |
| median seconds per answer | 15.5 | 15.7 |
| total minutes | 33.5 | 45.5 |
| decode tok/s (median) | 56.8 | 56.8 |

Per question (passes correct):

| id | answer | g8 | smart |
| --- | --- | --- | --- |
| n01 | 81 | 2/2 | 2/2 |
| n02 | 4562 | 2/2 | 2/2 |
| n03 | 38 | 2/2 | 2/2 |
| n04 | 21536 | 2/2 | 2/2 |
| n05 | 62 | 2/2 | 2/2 |
| n06 | 649 | 2/2 | 2/2 |
| n07 | 1778 | 2/2 | 2/2 |
| n08 | 14/33 | 2/2 | 2/2 |
| n09 | Friday | 1/2 (Thursday) | 2/2 |
| n10 | 1020 | 2/2 | 2/2 |
| n11 | 36/7 | 2/2 | 2/2 |
| n12 | 178 | 2/2 | 2/2 |
| n13 | 1854 | 2/2 | 2/2 |
| n14 | 2753 | 2/2 | 2/2 |
| n15 | 10671541 | 0/2 (10101010101; 321683) | 0/2 (3292181070041; 443491) |
| n16 | 228 | 2/2 | 2/2 |
| n17 | 349525 | 2/2 | 2/2 |
| n18 | 5623 | 2/2 | 2/2 |
| n19 | 27 | 2/2 | 2/2 |
| n20 | Ben | 2/2 | 2/2 |
| n21 | 6 | 2/2 | 2/2 |
| n22 | 10 | 2/2 | 2/2 |
| c01 | tests | 2/2 | 2/2 |
| c02 | tests | 2/2 | 2/2 |
| c03 | tests | 2/2 | 2/2 |
| c04 | tests | 2/2 | 2/2 |
| c05 | tests | 2/2 | 2/2 |
| c06 | tests | 2/2 | 2/2 |
| c07 | tests | 2/2 | 2/2 |
| c08 | tests | 2/2 | 2/2 |
| c09 | tests | 2/2 | 2/2 |
| c10 | tests | 2/2 | 2/2 |
