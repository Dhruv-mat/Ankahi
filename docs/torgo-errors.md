# TORGO error analysis (item 2a)

From the cached test decodes of `eval/torgo_v2.py` (top-1). Word error = substituted or deleted reference word (jiwer alignment). Severity groups: mild (F04, M03), moderate (F03, M05 moderate-severe), severe (F01, M01, M02, M04). Initial-sound classes from CMUdict.

## Prompt type

| group | severity | N words | base error | v2 error | v2 deletions |
|---|---|---|---|---|---|
| sentence | mild | 439 | 2 % | 2 % | 0 % |
| single word | mild | 223 | 20 % | 16 % | 1 % |
| sentence | moderate | 546 | 13 % | 12 % | 0 % |
| single word | moderate | 227 | 66 % | 49 % | 3 % |
| sentence | severe | 764 | 48 % | 30 % | 5 % |
| single word | severe | 370 | 84 % | 59 % | 1 % |

## Initial sound

| group | severity | N words | base error | v2 error | v2 deletions |
|---|---|---|---|---|---|
| affricate | mild | 7 | 0 % | 0 % | 0 % |
| fricative | mild | 202 | 14 % | 9 % | 0 % |
| glide | mild | 64 | 0 % | 3 % | 0 % |
| liquid | mild | 45 | 7 % | 7 % | 2 % |
| nasal | mild | 38 | 13 % | 16 % | 0 % |
| oov | mild | 7 | 29 % | 29 % | 0 % |
| stop | mild | 157 | 6 % | 4 % | 0 % |
| vowel | mild | 142 | 1 % | 3 % | 0 % |
| affricate | moderate | 13 | 38 % | 38 % | 0 % |
| fricative | moderate | 206 | 32 % | 27 % | 0 % |
| glide | moderate | 89 | 27 % | 17 % | 1 % |
| liquid | moderate | 57 | 42 % | 33 % | 0 % |
| nasal | moderate | 40 | 28 % | 22 % | 2 % |
| oov | moderate | 9 | 67 % | 56 % | 0 % |
| stop | moderate | 186 | 38 % | 29 % | 3 % |
| vowel | moderate | 173 | 10 % | 9 % | 0 % |
| affricate | severe | 21 | 62 % | 52 % | 0 % |
| fricative | severe | 302 | 61 % | 39 % | 2 % |
| glide | severe | 123 | 61 % | 40 % | 8 % |
| liquid | severe | 67 | 69 % | 46 % | 3 % |
| nasal | severe | 65 | 63 % | 46 % | 8 % |
| oov | severe | 19 | 79 % | 63 % | 0 % |
| stop | severe | 272 | 61 % | 44 % | 3 % |
| vowel | severe | 265 | 51 % | 31 % | 3 % |

## Initial consonant cluster

| group | severity | N words | base error | v2 error | v2 deletions |
|---|---|---|---|---|---|
| cluster | mild | 63 | 8 % | 6 % | 0 % |
| oov | mild | 7 | 29 % | 29 % | 0 % |
| single | mild | 592 | 7 % | 6 % | 0 % |
| cluster | moderate | 90 | 31 % | 27 % | 1 % |
| oov | moderate | 9 | 67 % | 56 % | 0 % |
| single | moderate | 674 | 28 % | 22 % | 1 % |
| cluster | severe | 148 | 65 % | 41 % | 2 % |
| oov | severe | 19 | 79 % | 63 % | 0 % |
| single | severe | 967 | 58 % | 39 % | 4 % |

## Word length (phonemes)

| group | severity | N words | base error | v2 error | v2 deletions |
|---|---|---|---|---|---|
| 1-2 | mild | 178 | 4 % | 6 % | 0 % |
| 3 | mild | 208 | 12 % | 7 % | 1 % |
| 4 | mild | 137 | 7 % | 5 % | 0 % |
| 5+ | mild | 132 | 5 % | 7 % | 0 % |
| oov | mild | 7 | 29 % | 29 % | 0 % |
| 1-2 | moderate | 214 | 14 % | 9 % | 1 % |
| 3 | moderate | 228 | 39 % | 30 % | 1 % |
| 4 | moderate | 129 | 33 % | 26 % | 2 % |
| 5+ | moderate | 193 | 27 % | 26 % | 1 % |
| oov | moderate | 9 | 67 % | 56 % | 0 % |
| 1-2 | severe | 320 | 47 % | 28 % | 5 % |
| 3 | severe | 381 | 62 % | 46 % | 3 % |
| 4 | severe | 209 | 67 % | 43 % | 2 % |
| 5+ | severe | 205 | 64 % | 43 % | 1 % |
| oov | severe | 19 | 79 % | 63 % | 0 % |

## Empty outputs and insertions

| severity | base empty | v2 empty | base insertions/utt | v2 insertions/utt |
|---|---|---|---|---|
| mild | 3 % | 1 % | 0.014 | 0.007 |
| moderate | 9 % | 2 % | 0.324 | 0.056 |
| severe | 13 % | 0 % | 0.631 | 0.079 |

## Most-missed words with v2 (≥ 4 occurrences)

knee (9/9), know (6/6), tile (6/6), vat (6/6), foxtrot (6/6), mere (6/6), ooze (4/4), hate (4/4), knot (4/4), ate (4/4), witch (4/4), write (4/4), galore (4/4), dolphins (4/4), sews (4/4), reek (4/4), coupe (4/4), dug (4/4), offensive (4/4), innocence (4/4)

## Single-word prompts: homophones (`eval/torgo_homophones.py`)

| severity | model | N single words | wrong (top-1) | of which exact homophones | error if homophones accepted | right word in top 3 |
|---|---|---|---|---|---|---|
| mild | base | 223 | 20 % | 1 (2 % of errors) | 20 % | 86 % |
| mild | v2 | 223 | 16 % | 5 (14 % of errors) | 14 % | 93 % |
| moderate | base | 227 | 67 % | 3 (2 % of errors) | 65 % | 44 % |
| moderate | v2 | 227 | 49 % | 6 (5 % of errors) | 47 % | 63 % |
| severe | base | 370 | 85 % | 17 (5 % of errors) | 81 % | 20 % |
| severe | v2 | 370 | 60 % | 31 (14 % of errors) | 51 % | 51 % |
