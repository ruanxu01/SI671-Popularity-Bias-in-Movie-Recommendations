# Popularity Bias in Movie Recommendations

Can a movie recommender give more titles a place in its top ten while preserving ranking accuracy? For item-neighbor collaborative filtering, taste-scaled reranking reached **1,041 distinct movies versus 649** on the same 2,788 held-out users. It retained **98.7% of baseline NDCG@10**. The users whose training histories contained less popular films received the largest exposure change and incurred the largest accuracy loss.

[Read the five-page paper](report/paper.pdf) · [Watch the narrated five-minute video](presentation/project-video.mp4) · [View the slides](presentation/slides.pdf) · [Read the narration](presentation/narration.json)

## Held-out results

All methods ranked the full eligible training catalog. Each row compares the unpenalized scorer with its taste-scaled policy selected on 2022 validation data.

| Base scorer | NDCG@10, base → taste | Mean recommended popularity | Tail slot share | Distinct catalog coverage |
| --- | ---: | ---: | ---: | ---: |
| Rating count | .07019 → .07005 | .9447 → .9405 | 0.000% → 0.516% | 0.630% → 0.621% |
| Item neighbors | .09099 → .08981 | .9129 → .8923 | 0.039% → 2.034% | 1.159% → 1.859% |
| Explicit MF, three seeds | .03157 → .03052 | .6818 → .6738 | 0.005% → 0.008% | 1.476% → 1.483% |

The neighbor NDCG change was −.00118 (paired 95% bootstrap interval [−.00213, −.00028]). In an exploratory check, shuffling the same doses across users produced similar aggregate mean popularity and NDCG, with different exposure across taste groups. The published interval estimates condition on this training sample and time split. Missing exposure and relevance judgments limit interpretation to offline retrieval and list composition.

## Reproduce the experiment

Use Python 3.13 in a virtual environment and run from the repository root. The reference run used Windows x64. The numerical pipeline uses CPU, bounded sparse neighbor lists and batched scoring. Allow several GB of RAM and disk space for the archive, parsed interactions, models, and audit files.

1. Download the [official MovieLens 32M ZIP](https://files.grouplens.org/datasets/movielens/ml-32m.zip) into the repository root as `ml-32m.zip`. Keep it compressed. The preparation stage verifies the publisher's checksums for both input CSVs. [Dataset information and usage conditions](DATA-NOTICE.md).
2. Install dependencies and run the tests and study.

```shell
python -m pip install -r requirements.txt
python -m pytest -q
python -m study
```

The runner regenerates the cohort, fits the baselines, selects penalties on validation, evaluates those decisions on test, and rebuilds aggregate CSVs and the paper's figure PDFs. It runs the [independent ranking audit](study/verify.py) and the exploratory allocation controls. Reruns overwrite generated outputs. Untracked intermediate data stays in `.cache/`. The published results, paper and video can be inspected without downloading the archive.

For a stage-by-stage run, use the following commands in order. The runner above sets BLAS/OpenMP thread counts to one before launching subprocesses.

```shell
python -m study.data
python -m study.models
python -m study.evaluate validation
python -m study.evaluate test
python -m study.analysis
python -m study.verify
python -m study.exposure
python -m study.allocation
python -m study.figures
```

**Reproduction check.** A second run in an empty output directory, starting from the ZIP and configuration on Windows x64 with CPython 3.13.8, reproduced all 16 published CSV/JSON files and all 20 test rank arrays byte for byte. The audit checked exclusions and uniqueness on all 55,760 test lists, then compared a fixed sample against exhaustive sorting. All seven protocol tests passed. To compare your rerun with the checked-in numerical results, run `git diff -- results`.

## Inspect the evidence

| Question | Artifact |
| --- | --- |
| What was fixed before the test? | [Protocol](PROTOCOL.md), [configuration](config.json), [locked choices](results/selected.json) |
| Which users and targets were retained? | [Training sample](results/sample.json), [validation cohort](results/validation-cohort.json), [test cohort](results/test-cohort.json) |
| How sensitive was accuracy to the dose? | [Validation grid](results/validation.csv), [curves](report/figures/validation.pdf) |
| What happened on test, including fixed-dose controls? | [All methods](results/test.csv), [individual MF seeds](results/test-seeds.csv), [95% retention margins](results/retention-margin.csv) |
| Who received less popular movies? | [Group means](results/groups.csv), [user-paired contrasts](results/paired-intervals.csv), [representative lists](results/example-lists.csv) |
| Which titles received exposure? | [Inventory and zero-score slots](results/inventory.csv), [catalog diagnostics](results/diagnostics.json) |
| Does the allocation of doses matter? | [32 permutations and both controls](results/allocation.csv), [paired allocation contrasts](results/allocation-intervals.csv) |

`popularity` is the normalized log training count. `gap` is average list popularity minus the user's training-positive mean. `tail` and `coverage` are fractions in CSVs. Tail films fall outside the top 20% of training titles. Coverage uses the training catalog denominator of 55,997. `matched` denotes a constant dose fixed by training mean taste at the taste policy's nominal dose. The exploratory allocation tables use separate test-mean and permutation controls. Coverage and unique-item counts are computed separately per realization. Intervals for additive contrasts resample paired users after averaging seeds.

## Rebuild the paper or video

From `report/`, run `pdflatex -interaction=nonstopmode -halt-on-error paper.tex` twice using TeX Live. The paper includes two vector figures generated by the study.

To recreate the narrated presentation, use Windows PowerShell 5.1 with the Microsoft Zira Desktop voice, Python with Matplotlib, and FFmpeg with libx264 and AAC. From the repository root run:

```powershell
powershell.exe -NoProfile -File presentation/narrate.ps1
python presentation/build.py
```

The video builder also exports the slide PDF. The accompanying narration is synthetic. OpenAI Codex assisted with design, implementation, execution, analysis and drafting. Project attribution and references appear in the paper. MovieLens data and derived outputs are subject to the [GroupLens terms](DATA-LICENSE.txt).
