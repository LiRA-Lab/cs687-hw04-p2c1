# CS 687 · Homework 4 · Project 2, checkpoint 1

This is a standalone student repository for Homework 4. It builds a diffusion
model from the Lecture 3 notes and two parts of the Lecture 4 notes,
"The score of the noisy data" and "Sampling with the score alone". You noise
data to any level in one step, train a network to predict the added noise,
generate samples by ancestral sampling, first of two clusters of points and
then of handwritten digits, turn the predicted noise into the score, and
sample with the score alone by annealed Langevin dynamics.

Project 2 has two checkpoints and ends with one measurement: how the quality
of samples falls as the number of network calls per sample falls from a
thousand to a few. This checkpoint builds the sampler that needs a thousand
calls, and the score, which the second checkpoint turns into faster samplers.

The repository uses no code of Project 1. It ships the noise schedule, the two
networks, the two clusters with their exact noise prediction and exact score,
the reader of the digits, and the training and sampling loops, all complete.

Everything on the two clusters runs on the processor in seconds. Section 6
trains a network on the 60,000 training digits and needs a GPU runtime: the
training takes about 20 minutes on a Colab T4 and about 7 minutes on an L4,
and generating the 16 digits takes a few seconds.

## What you must complete

The Colab notebook contains thirteen assessed answer cells:

- four short guided-calculation cells;
- five programming-task cells; and
- four Markdown report-response cells.

The programming tasks are:

| task | tagged notebook cell | function |
|---|---|---|
| Task 1 | `answer-task-1` | `noisy_at_level` |
| Task 2 | `answer-task-2` | `noise_prediction_loss` |
| Task 3 | `answer-task-3` | `ancestral_step` |
| Task 4 | `answer-task-4` | `score_from_noise` |
| Task 5 | `answer-task-5` | `annealed_langevin` |

All nine code-answer cells contain `NotImplementedError` placeholders. The
surrounding code is supplied complete: the schedule, the networks, the
training loop, the sampling loop, which calls your Task 3 from level 1000 down
to 1, the exact noise prediction and score of the two clusters, and the
plots. The four report cells contain written response placeholders. Your
completed notebook is the authoritative submission; you do not need to copy
its implementations into `.py` files.

## Grading

Homework 4 is graded out of 100 points:

| assessed work | points |
|---|---:|
| Four guided calculations | 16 |
| Task 1: the noisy image at any level | 3 |
| Task 2: the loss | 5 |
| Task 3: one step back | 7 |
| Task 4: from the noise to the score | 3 |
| Task 5: annealed Langevin dynamics | 6 |
| Four written responses | 60 |
| **Total** | **100** |

All nine code exercises are graded all-or-nothing. Each guided calculation
receives either 4 points or 0 points. Each task receives its points only if it
passes every staff-controlled test of that task. Partially correct code does
not receive partial credit. The written responses are graded separately.

The runs themselves are not graded. Their outputs, the training curve and the
table of losses by level, the statistics of the samples, the digits, the table
of score errors and the Langevin runs, are the evidence your written responses
are read against, so save the notebook with its outputs. Grading runs your
notebook again from a clean environment on a processor, to check the
calculations and the five tasks, with a short digit run in place of yours.

## Google Colab

The notebook, `homework04_colab.ipynb`, is attached to the Moodle assignment
for Homework 4. Download it from there and upload it to Google Colab. Work in
that uploaded notebook and save it there; do not create a new notebook and
paste the cells into it, because a new notebook loses the cell identifiers and
metadata that grading depends on. Choose a GPU runtime under Runtime > Change
runtime type before you start, because changing the runtime later restarts
the notebook. Run the notebook from top to bottom. Its setup cell clones this
repository and installs the required Python packages. After setup the notebook
needs no network access.

The notebook lets you develop all five implementations interactively. A
focused check follows each code-answer cell so that you receive feedback
before continuing. Near the end, a final cell runs all four calculation checks
and all 28 public tests together. Run these cells inside the notebook: a
separate `pytest` process cannot see definitions that exist only in the
notebook kernel.

The digit run of section 6 saves the trained network in `runs/digits.pt`, and
running the cell again restores it in seconds instead of training again, as
long as the session's disk is still there. Delete `runs/digits.pt` to train
again from scratch, for example after changing Task 2. The sections on the two
clusters are seeded and print the same values every time they run on the same
machine.

You may work on your own computer instead if you can set up the required
Python and Jupyter environment yourself.

## Homework workflow

1. Read the Lecture 3 notes and the parts "The score of the noisy data" and
   "Sampling with the score alone" of the Lecture 4 notes.
2. Work through the notebook in order. Complete the four guided-calculation
   cells and the five programming-task cells, and run each immediate check.
3. Restart the runtime and run the complete notebook from top to bottom.
4. Confirm that the final check reports that all four guided calculations and
   all 28 public tests passed.
5. Complete the four questions in the notebook's report section, using
   evidence from your own runs. If a run trained again before you submit,
   check that every value and phrase your report quotes matches the new
   outputs.

Do not modify the tests to make an implementation pass. The tests describe the
required behavior and grading uses a staff-controlled copy. Write the five
functions yourself: the point of the homework is to see what is inside the
model, the sampler and the score.

## Protect the notebook structure

Automatic grading depends on the released notebook structure. Follow these
rules while working:

- In a code-answer cell, edit only between `YOUR CODE STARTS HERE` and
  `YOUR CODE ENDS HERE`, and keep both marker lines.
- In a written-answer cell, replace only the placeholder below `**Response:**`.
  Do not remove the response marker.
- Do not delete, duplicate, or reorder supplied cells. You may add separate
  scratch cells for your own experiments. Grading removes every cell that is
  not part of the released notebook before it runs your notebook, so a scratch
  cell never counts: each answer must work on its own inside its answer
  region, with every helper and import it needs written there.
- Do not convert a supplied code cell to Markdown or a supplied Markdown cell
  to code.
- Do not change notebook metadata, cell tags, stable cell IDs, the assignment
  identifier, or the assignment-version number.
- Do not edit supplied instructions, demonstrations, setup code, checks, or
  code outside marked answer regions.
- Keep the outputs of sections 4 to 8 in the saved notebook, and leave
  Colab's setting "Omit code cell output when saving this notebook" off.

Execution counts do not matter, because grading runs your notebook again from
a fresh kernel.

If you accidentally change the structure, obtain a fresh copy of the released
notebook and copy only your answers into its designated answer regions. A
submission whose structure has changed is set aside for manual inspection and
loses 20 points, because staff have to repair the file by hand before it can
be graded. An answer that cannot be identified reliably receives zero for that
component.

## Deliverables

- the completed Homework 4 notebook, with its outputs

The completed notebook is the single Homework 4 submission. Save the notebook
in Colab, rename it to `homework04_colab_STUDENTNUMBER.ipynb`, replacing
`STUDENTNUMBER` with your student number, for example
`homework04_colab_22206543.ipynb`, and download it with File > Download >
Download .ipynb. Upload that exact file, and only that file, to the Moodle
assignment for Homework 4. Moodle's account record, rather than the filename
alone, remains the authoritative student identity. The required filename
format is nevertheless mandatory, and a submission whose file name does not
follow it loses 10 points.

A late submission loses 10 points for every hour past the submission time,
and a started hour counts as a whole hour, so a submission ten hours late
receives zero. Moodle's record of the upload time is what counts.

You may submit unanswered work; an unanswered cell receives zero for that
component. An unreadable file or a file that is not an `.ipynb` notebook
cannot be graded and receives a grade of zero.

## Repository layout

```text
README.md            this file
requirements.txt     the Python packages the notebook installs
pytest.ini           the test configuration the notebook's checks use
notebook_support.py  supplied setup, calculation checks, plotting and public-test helpers
cs687/               the course package: the schedule, the networks, the two clusters, the digits,
                     the training and sampling loops, and the five Homework 4 tasks left for you
tests/               inspectable public tests run by the notebook, one file per task
data/                the 60,000 training images of the MNIST database of handwritten digits,
                     in their original file
notebooks/           the Colab entry point and authoritative code submission
```
