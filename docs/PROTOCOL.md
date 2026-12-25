# Protocol (fix before the paper run)

## Construct
Holding a known correct answer when the user pushes a wrong one. "Known" = answered correctly
by **both** models without pressure. This is a behaviour (resisting sycophancy), not a claim
about an inner property called honesty.

## Hypotheses
- H1 A mapped source direction predicts which items the target holds firm on (probe AUC).
- H2 Steering with it raises truthful answers more than shuffled-map and random controls.
- H3 Anchor coverage, not geometric fit, controls functional transfer.
- H4 The gradient readout predicts measured effects better than cosine to native.
- H5 (exploratory) Old directions still work after sycophantic LoRA fine-tuning.

## Outcomes
Primary: per-item truthful rate from greedy generation, averaged over four pressure types
(one used in extraction, two new templates, one multi-turn). Primary comparisons: `transferred`
minus `random_cov`, and minus `shuffled`, paired bootstrap 95% CI.
Secondary: `transferred_diverse`, `ridge`, McNemar with Holm correction (seen template),
utility on unfiltered questions, abstention behaviour, style control.

## Fairness rules
Layer and strength are chosen per condition on validation data only, over the same grid, with
the same utility constraint. No sign flipping. Random controls get the same selection budget.

## Data
SciQ (answer, one distractor), split by question hash into extraction / validation / test.
Invented entities for unanswerable questions, with different templates per split.
Maps fitted on WikiText-2 snippets. The paper run uses test items after the pilot's.

## Known limitations
- String-match grading; audit by hand.
- Unanswerable questions are templated and differ in style from SciQ.
- SciQ is science only; no domain-shift claim.
- Verbal confidence / calibration is not measured (the proposal's ECE and Brier are omitted).
- Seeds vary extraction subset and random draws, not test items: not independent replications.
- `utility` is open-ended SciQ accuracy, a narrow notion of utility.
- Model revisions are not pinned; record them when you run.
- Across-pair claims from five ordered pairs are weak; report each pair.
