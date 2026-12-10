# Data audit

Written by `python -m halluscoring audit` from the public starter kit ([HalluScoring/HalluScoring2026-Track1-StarterKit](https://github.com/HalluScoring/HalluScoring2026-Track1-StarterKit), commit `4d1d1edca7ec`) and the team's review file. Do not edit it by hand: run the command again.

## Files

| File | SHA-256 (first 16) |
|---|---|
| `task1.1_data/task1.1_train.xlsx` | `af797464c377a1ab` |
| `task1.1_data/task1.1_dev.xlsx` | `df6887976b6d32e7` |
| `task1.2_data/task1.2_dev.xlsx` | `05bb0ca4914e1674` |
| `task1.2_data/task1.2_train.xlsx` | `af797464c377a1ab` |
| team review file (not public) | `514fd672b846bfe3` |

`task1.2_train.xlsx` is byte-for-byte the same file as `task1.1_train.xlsx`.

## Training file

- 4,705 rows, 2,221 IDs, 2,219 different question texts. 2 question texts appear under two IDs each.
- Share labelled hallucinated: 0.526.
- Rows per generator: QCRI/Fanar-1-9B-Instruct 1,600, GPT_o3 621, Allam 621, Deepseek_v3 621, Fanar 621, Claude_Sonnet 621.
- Two blocks (0 questions in both): `QCRI/Fanar-1-9B-Instruct` answered 1,599 questions once each (1,600 rows), and the other 5 generators all answered the same 621 IDs (3,105 rows).

## Dev file and clean dev

- 1,300 rows on 900 questions.
- 100 dev questions are also in the training file. They cover 500 dev rows, and 500 of these rows are exact copies of training rows (same question, generator and answer). 500 of them have the same label as their training copy.
- Clean dev is the other 800 rows. Their generators: QCRI/Fanar-1-9B-Instruct 800. The 500 copied rows come from: Fanar 100, Claude_Sonnet 100, Deepseek_v3 100, GPT_o3 100, Allam 100.
- Share hallucinated: full dev 0.579, clean dev 0.480.

So clean dev measures unseen questions for one generator only, and the gap between full dev and clean dev mixes two things: rows the model has already seen, and a change of generator.

## Held-out file (task1.2 dev)

- 200 rows on 100 questions. Generators: Model 1 100, Model 2 100; 0 of them are in training.
- 100 of the 100 questions are in the training file, answered there by other generators. They are the same questions that dev shares with training.
- 14 of the 200 answers are word-for-word the same as a training answer to the same question (all short: at most 28 characters).
- Share hallucinated: 0.625.

So the held-out split tests unseen generators on seen questions. The paper says this split is grouped by question with no question overlap; the released files do not match that, and this repository describes it as it is.

## Team labels: the 4,713-row training set

The published E01-E06 runs trained on 4,713 rows: the 4,705 official rows with the team's corrections, plus 8 added rows. The paper text says 4,705.

- The review file has 2,216 rows. Matched by question and answer text, they cover 2,234 official rows (some answers repeat across generators).
- 39 labels change: 25 from 1 to 0 and 14 from 0 to 1. On questions that dev shares with training: 1 of these rows; there the training label now differs from the label of the same row in dev.
- 8 review rows match no official row. Each has the same ID and the same answer as an official row (8 of 8), but the team edited its question text (8 of 8) and, in 7, its gold answer. All are `QCRI/Fanar-1-9B-Instruct` rows. The original notebook added them as new rows instead of replacing the old ones: 4,705 + 8 = 4,713. They are not label corrections. In 1 of the 8 pairs the old row and the added row have different labels. This repository keeps the 4,713 rows unchanged, so that it trains on the same data as the paper; the added rows are named `review_extra`.

## Validation split

Rows that share an ID or a question text form one group: 2,219 groups. 10% of the groups (seed 2026) are the validation set: 222 groups, 464 rows, share hallucinated 0.541. Every model trains on the other 4,249 rows and chooses its epoch on validation only.

10 of the 100 questions that dev shares with training fall in validation, so the models do not train on them: 50 of the 500 copied dev rows are not copies of rows the models train on.

## Lengths

Characters, median / 95th percentile:

| Split | Generated answer | Gold answer |
|---|---|---|
| Training | 69 / 357 | 13 / 75 |
| Dev | 94 / 443 | 17 / 111 |
| Held-out | 33 / 143 | 13 / 70 |

Tokens of the encoder input, with [CLS] and [SEP] (QA: question + answer; NLI: gold answer + answer). The old notebook cut inputs at 256 tokens; the submission template and this repository cut at 512.

| Encoder | Input | Split | Rows | Median | 95th pct | Max | Over 256 | Over 512 |
|---|---|---|---|---|---|---|---|---|
| camelbert | QA | train | 4,705 | 34 | 106 | 745 | 16 | 4 |
| camelbert | QA | dev | 1,300 | 40 | 129 | 664 | 10 | 4 |
| camelbert | QA | clean dev | 800 | 51 | 156 | 664 | 10 | 4 |
| camelbert | QA | held-out | 200 | 27 | 56 | 89 | 0 | 0 |
| camelbert | NLI | train | 4,705 | 25 | 105 | 751 | 13 | 4 |
| camelbert | NLI | dev | 1,300 | 36 | 133 | 671 | 11 | 4 |
| camelbert | NLI | clean dev | 800 | 50 | 161 | 671 | 11 | 4 |
| camelbert | NLI | held-out | 200 | 16 | 48 | 89 | 0 | 0 |
| arbert | QA | train | 4,705 | 31 | 95 | 659 | 14 | 1 |
| arbert | QA | dev | 1,300 | 35 | 113 | 556 | 8 | 2 |
| arbert | QA | clean dev | 800 | 48 | 138 | 556 | 8 | 2 |
| arbert | QA | held-out | 200 | 24 | 48 | 76 | 0 | 0 |
| arbert | NLI | train | 4,705 | 23 | 93 | 662 | 13 | 1 |
| arbert | NLI | dev | 1,300 | 32 | 116 | 562 | 8 | 2 |
| arbert | NLI | clean dev | 800 | 44 | 141 | 562 | 8 | 2 |
| arbert | NLI | held-out | 200 | 15 | 43 | 75 | 0 | 0 |
| marbertv2 | QA | train | 4,705 | 32 | 99 | 774 | 14 | 3 |
| marbertv2 | QA | dev | 1,300 | 37 | 117 | 606 | 10 | 4 |
| marbertv2 | QA | clean dev | 800 | 48 | 145 | 606 | 10 | 4 |
| marbertv2 | QA | held-out | 200 | 24 | 50 | 77 | 0 | 0 |
| marbertv2 | NLI | train | 4,705 | 24 | 97 | 779 | 13 | 3 |
| marbertv2 | NLI | dev | 1,300 | 33 | 122 | 612 | 9 | 4 |
| marbertv2 | NLI | clean dev | 800 | 46 | 150 | 612 | 9 | 4 |
| marbertv2 | NLI | held-out | 200 | 16 | 44 | 76 | 0 | 0 |
