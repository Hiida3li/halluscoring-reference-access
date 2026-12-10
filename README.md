# Reference access in Arabic hallucination detection

Does a hallucination detector work better when it can read the gold answer? This repository
runs my part of our team's HalluScoring 2026 paper again, with a fairer protocol: experiments
E01-E06, which compare Arabic BERT encoders that read the question and the generated answer
(reference-free, "QA") with the same encoders reading the gold answer and the generated answer
(reference-aware, "NLI"), and a reference-free student distilled from an NLI teacher ("KD").

## The paper and my part

> Najd Albahly, Hassan Barmandah, Karim Elsayed, Hewida Ali, Yousef Ammar Abdullah and Omer
> Nacar. 2026. [NAMAA Community at HalluScoring 2026: Beyond Predictive Performance: Reliability
> and Generalization in Arabic Hallucination Detection](https://aclanthology.org/2026.arabicnlp-sharedtasks.141/).
> In *Proceedings of The Fourth Arabic Natural Language Processing Conference: Shared Tasks*,
> pages 1138-1145. Association for Computational Linguistics.

- **My part (this repository):** experiments E01-E06, the development diagnostics of the
  paper's Table 2 and the distillation row of Table 3.
- **My co-authors' parts (not in this repository):** the scored CAMeLBERT submission, the
  uncertainty and calibration study, the fusion study and LoRA-InfoNCE. The code and checkpoints
  of the scored submission are in the team repository,
  [NAMAA-ORG/HalluScoring-Arabic-Hallucination-Detection](https://github.com/NAMAA-ORG/HalluScoring-Arabic-Hallucination-Detection).

## What I changed and why

My first version of E01-E06 was a quick notebook. Checking it against the data and the paper
showed six problems. Each change below fixes one of them.

1. **The epoch was chosen on a test split.** The notebook kept the epoch with the best clean-dev
   AUC and then reported that same clean-dev AUC, which makes the number too high. Now every run
   chooses its epoch on a validation set of 10% of the training questions, and dev and held-out
   rows never take part in the choice. The runs also save their dev scores after every epoch, so
   the results show how much the old way inflated the numbers.
2. **Training and submission read different lengths.** The notebook cut inputs at 256 tokens, but
   the submission template scores at 512. Now training and scoring both use 512 tokens, like the
   template, with padding per batch so short inputs stay fast. Few inputs are longer than 256
   tokens (see the [data audit](docs/data_audit.md)), so this change is small but removes the
   mismatch.
3. **The distillation did not match the paper.** The paper's Eq. 3 is
   (1 - α)·CE + α·T²·KL with T = 2 and α = 0.3. The notebook gave the weight 0.3 to CE and 0.7 to
   KL, softened only the student, and let the teacher label the same rows it was trained on, so
   its "soft" labels were almost hard. Now the loss is Eq. 3, both teacher and student are
   softened by T, and the teacher's labels are out-of-fold: 5 folds grouped by question, so the
   teacher never labels a row it trained on.
4. **The held-out split was described wrongly.** The paper says it is grouped by question with no
   overlap, but all 100 of its questions are in the training file, answered by other generators.
   It tests unseen generators on seen questions, and this repository says so.
5. **One seed and no intervals.** Every model now runs with seeds 42, 43 and 44, and the
   differences between models have paired bootstrap 95% intervals.
6. **Clean dev is one generator.** The 500 dev rows that copy training rows come from five
   generators, and the 800 clean-dev rows all come from `QCRI/Fanar-1-9B-Instruct`. The results
   keep full dev, clean dev and held-out apart, and the limits below say what each can show.

Two additions: CAMeLBERT NLI, so that all three encoders have both input types (a new run, not in
the paper), and two CPU baselines that show how much the encoders add.

Three notes on the paper itself: its text says the training file has 4,705 rows, but the
published runs (and these runs) used 4,713 rows, the 4,705 official rows with the team's label
corrections plus 8 added rows ([data audit](docs/data_audit.md)); its Table 7 lists the chosen
epoch of E01-E06 as if it were the number of epochs, but every run trained for 4 epochs; and
Eq. 3 is right, but the code behind the published E06 row did not follow it (change 3).

## Results

<!-- results:start (written by `python -m halluscoring report`; do not edit by hand) -->
ROC-AUC, mean ± standard deviation over the seeds of each run. "Paper" is the published Table 2 (one run, seed 42).

| Run | Paper ID | Full dev: paper | Full dev: new | Clean dev: paper | Clean dev: new | Held-out: paper | Held-out: new |
|---|---|---|---|---|---|---|---|
| **Reference-free: question + generated answer** | | | | | | | |
| TF-IDF logistic regression (CPU baseline) | - | - | 0.8410 (1 run) | - | 0.7899 (1 run) | - | 0.6622 (1 run) |
| CAMeLBERT QA | E03 | 0.9015 | not run yet | 0.8618 | not run yet | 0.7513 | not run yet |
| ARBERT QA | E02 | 0.9084 | not run yet | 0.8732 | not run yet | 0.7889 | not run yet |
| MARBERTv2 QA | E01 | 0.9016 | not run yet | 0.8751 | not run yet | 0.7589 | not run yet |
| MARBERTv2 KD | E06 | 0.9004 | not run yet | 0.8799 | not run yet | 0.7637 | not run yet |
| **Reference-aware: gold answer + generated answer** | | | | | | | |
| Character n-gram similarity (CPU baseline) | - | - | 0.7916 (1 run) | - | 0.7412 (1 run) | - | 0.8058 (1 run) |
| ARBERT NLI | E04 | 0.9651 | not run yet | 0.9355 | not run yet | 0.9489 | not run yet |
| MARBERTv2 NLI | E05 | 0.9595 | not run yet | 0.9342 | not run yet | 0.9470 | not run yet |
| CAMeLBERT NLI (new, not in the paper) | new | - | not run yet | - | not run yet | - | not run yet |

For reference only: the paper reports 0.9272 clean-dev ROC-AUC for CAMeLBERT NLI (run S02). That number comes from the official-system ablation by another team member, with different settings, so it is not part of E01-E06 and is not compared with the new run above.

**Other metrics** (mean ± sd; F1-macro at the fixed 0.5 threshold of the template):

| Run | F1 full dev | F1 clean dev | F1 held-out | AUC-PR full dev | AUC-PR clean dev | AUC-PR held-out |
|---|---|---|---|---|---|---|
| TF-IDF logistic regression (CPU baseline) | 0.7586 (1 run) | 0.7118 (1 run) | 0.4999 (1 run) | 0.8791 (1 run) | 0.7688 (1 run) | 0.7807 (1 run) |
| Character n-gram similarity (CPU baseline) | 0.5545 (1 run) | 0.5328 (1 run) | 0.5810 (1 run) | 0.8462 (1 run) | 0.7467 (1 run) | 0.8373 (1 run) |
<!-- results:end -->

Every number above is computed from files in [`results/`](results/): the scores of each run on
dev and held-out (`results/predictions/`, keyed by row ID and generator only), the record of each
run (`results/runs/`) and the published Table 2 (`results/published_table2.csv`).
`python -m halluscoring report --check` computes everything again and compares.

## How to run

### Setup

Set up for macOS (Apple silicon) with conda. The Mac does light work only; training runs on a
GPU on Modal.

```
git clone https://github.com/Hiida3li/halluscoring-reference-access.git
cd halluscoring-reference-access
conda env create -f environment.yml
conda activate halluscoring
pip install -e . --no-deps
pytest
```

All tests should pass (the training tests are skipped on the Mac, which has no torch). Every
package version is pinned in `environment.yml` and, for the GPU container,
`requirements/gpu.txt`.

### Data

The data is never put in this repository. It lives outside it, in `~/research_data/halluscoring`
(set in `configs/experiments.toml`).

```
python -m halluscoring fetch-data
```

downloads the four starter-kit files from the
[public kit](https://github.com/HalluScoring/HalluScoring2026-Track1-StarterKit) at a pinned
commit and checks their SHA-256. The team's reviewed labels (`merged_reviews.csv`) are not public
yet: training needs them in `~/research_data/halluscoring/team/`. Scoring and `report --check`
need only the public files.

### Steps

Run these from the repository folder.

```
python -m halluscoring audit
python -m halluscoring baselines
python -m halluscoring train marbertv2-qa-s42
python -m halluscoring train --all
python -m halluscoring report
python -m halluscoring report --check
```

1. **audit** counts what is in the data and writes [`docs/data_audit.md`](docs/data_audit.md). It
   downloads the three tokenizers (not the models) to count input lengths.
2. **baselines** runs the two CPU baselines in a few seconds.
3. **train** runs one GPU job on Modal, here a short test that shows the real time and cost.
4. **train --all** runs every planned run that is not done yet, one after another: 3 encoders × 2
   inputs × 3 seeds, the 15 teacher folds and the 3 KD students. It shows the estimated time and
   cost and asks before it starts. If it stops, the same command continues.
5. **report** copies the finished runs into `results/` and rewrites the results section above.
6. **report --check** computes every table again and compares it with the committed files.

`python -m halluscoring status` lists the planned runs and which are done.

Each run has its own folder in `~/research_runs/halluscoring/<run name>/`, with `run.json` (the
settings, the git commit, fingerprints of the data and the rows it trained on, the validation AUC
of each epoch, the time and the GPU) and `scores.csv`. A run refuses to start with uncommitted
code or settings, because it records the commit that produced it.

### Modal

The GPU function runs in the Modal workspace of the profile set in `configs/experiments.toml`.
The app is called `halluscoring` and the volume `halluscoring-cache` (it keeps the downloaded
encoders), so nothing mixes with other projects in the same workspace. Before the first run, save
a Modal token for that profile (`modal token new --profile houiidaali`) and a Hugging Face read
token as the Modal secret `huggingface`. Only the encoders are stored on Modal: the data goes in
as the function's argument and the scores come back as its result.

## Layout

```
configs/experiments.toml   all settings
requirements/              the GPU container's packages (gpu.in) and their pinned lock (gpu.txt)
environment.yml            the Mac environment, pinned
src/halluscoring/
  cli.py                   command line: python -m halluscoring <command>
  settings.py              reads configs/experiments.toml
  data.py                  loads the kit files and the team labels; groups, validation, folds
  audit.py                 writes docs/data_audit.md
  baselines.py             the two CPU baselines
  training.py              fine-tuning and scoring, with the distillation loss (runs on the GPU)
  remote.py                the Modal app
  runs.py                  the planned runs, the GPU jobs and the run folders
  scoring.py               metrics and the paired bootstrap
  report.py                results/ and the results section of this README
tests/                     pytest tests on small invented data
docs/data_audit.md         what is in the data
results/                   scores, run records and tables (no question or answer text)
```

## Decisions and reasons

- **Labels:** the 4,713-row training set of the published runs (the team's corrections), so that
  the new runs train on the same data as the paper. The corrections are not public until the team
  agrees; until then, readers can check every number from the committed scores, but cannot train
  on exactly the same labels.
- **Validation:** 10% of the training question groups (seed 2026). Rows that share an ID or a
  question text are one group, so no question is split. Every model trains on the other rows, so
  it sees about 10% less data than in the paper, and some full-dev rows that copied training rows
  are now unseen ([data audit](docs/data_audit.md)): full-dev numbers are not fully comparable with
  the paper's.
- **Settings:** as in the paper: learning rate 2e-5, batch 16, 4 epochs, weight decay 0.01, 10%
  warmup. Gradient clipping at 1.0 and fp16 come from the original notebook.
- **Distillation teacher:** MARBERTv2 NLI, trained on 4 of 5 folds and choosing its epoch on the
  same validation set. The student is MARBERTv2 QA.
- **Baselines:** fixed in advance and not tuned: character 2-4-grams (TF-IDF) for both; the
  reference-aware baseline scores 1 minus the cosine similarity of the gold and generated answers,
  and the reference-free one is a logistic regression on the question and answer.
- **Bootstrap:** 10,000 resamples of rows, seed 20261108, numpy `default_rng`, the same resamples
  for every model and seed.
- **No weights are kept.** Each run saves the scores of every epoch instead, which is all the
  results need.

## Limits

- Three seeds show the spread between runs, but not its full size.
- The bootstrap resamples rows. Rows of the same question are not independent in full dev (five
  generators per shared question) and held-out (two per question), so those intervals may be a
  little too narrow.
- Clean dev holds one generator, and held-out holds 200 rows of seen questions, so neither
  measures generalization to new questions and new generators at once.
- Reference-aware models read the gold answer, which the official submission template does not
  give them. They are diagnostics, not alternative submissions.
- None of these runs was scored on the hidden test set.
- GPU training is not exactly repeatable: the same seed can give slightly different numbers.

## Citation

```
@inproceedings{albahly-etal-2026-namaa,
    title = {NAMAA Community at HalluScoring 2026: Beyond Predictive Performance: Reliability and Generalization in Arabic Hallucination Detection},
    author = {Albahly, Najd and Barmandah, Hassan and Elsayed, Karim and Ali, Hewida and Abdullah, Yousef Ammar and Nacar, Omer},
    booktitle = {Proceedings of The Fourth Arabic Natural Language Processing Conference: Shared Tasks},
    month = oct,
    year = {2026},
    address = {Budapest, Hungary},
    publisher = {Association for Computational Linguistics},
    url = {https://aclanthology.org/2026.arabicnlp-sharedtasks.141/},
    pages = {1138--1145}
}
```

## License

MIT, see [LICENSE](LICENSE). The task data belongs to the HalluScoring organizers and is not
included.
