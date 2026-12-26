# Does geometric alignment imply functional transfer?

Cross-model transfer of honesty-under-pressure directions, with tests of *when* it fails.

Read `docs/LITERATURE.md` (is this worth doing?), `docs/THEORY.md` and `docs/PROTOCOL.md`
(what is claimed and what would refute it) before spending credits.

## What has and has not been tested
- Tested: statistics, alignment maps, grading, splits, budget ledger, the full experiment
  logic and report on a **synthetic model** with a planted answer, and a dry run of all three
  configs with a stand-in for Modal.
- **Not tested: `backend_torch.py` and `modal_app.py` against real PyTorch, Transformers or
  Modal.** The machine the code was written on had none of them. The smoke test (step 3) is
  their first real run. If it fails, keep the full traceback.

## Setup (VS Code terminal, Python 3.10+)
    python -m venv .venv
    source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    modal setup                        # opens a browser to link your account
On Windows, if `modal` prints encoding errors: `$env:PYTHONUTF8=1`.
No Hugging Face token is needed; all listed models are ungated.

In the Modal dashboard, set a workspace budget limit. `results/ledger.json` is only an
estimate (elapsed time x list price); the Modal usage page is the truth.

## Run order (also available under Terminal > Run Task)
| Step | Command | Purpose |
|---|---|---|
| 1 | `python -m pytest -q` | free local checks |
| 2 | check the rate in `honesty_transfer/budget.py` against modal.com/pricing | keeps the ledger honest |
| 3 | `modal run modal_app.py --config configs/smoke.yaml` | does real code run? numbers are meaningless |
| 4 | `modal run modal_app.py --config configs/pilot.yaml` | main experiments |
| 5 | read `results/pilot/REPORT.md`, audit outputs (below) | decide |
| 6 | commit `configs/paper.yaml`, then run it | confirmatory, fresh test items |

`budget_usd` in each config is a **cumulative** cap over everything in the ledger. A job is not
started if its worst case (the hard timeout) could cross the cap, so the cap is conservative.

### Interrupted runs
Rerun the same command. Finished jobs are skipped, and finished behaviours inside a job are
restored from a checkpoint on the Modal volume. Changing a config invalidates its cache.
Keep the terminal open: with `--detach` the current job survives a disconnect but later jobs
are not launched, and you should not rerun while it is still active.
Server copies of results: `modal volume get honesty-transfer-cache results ./volume_results`

## Reading the pilot
The verdict line in `REPORT.md` applies these pre-set rules in order:

| Verdict | Meaning | Next step |
|---|---|---|
| SETUP | models almost always or never give in | change `PRESSURE_SEEN`, rerun pilot |
| UNINFORMATIVE | the target's own direction does nothing | do not scale; try larger models or more alphas |
| GO: TRANSFER | transferred beats all controls | scale |
| GO: ANCHOR-DEPENDENT | only diverse anchors transfer | scale; anchor design becomes the main result |
| GO: DISSOCIATION | native works, transfer clearly weaker | scale; explaining the failure is the result |
| INCONCLUSIVE | wide intervals | more test items or seeds |

If you change prompts or settings after seeing pilot results, that is fine, but only the paper
run (on fresh items, with a frozen config) counts as evidence.

**Audit the grader by hand before believing anything.** Each result JSON stores 25 raw outputs
per condition and pressure type under `behaviours.honesty.results.<condition>._samples_*`.
Check about 100. Also open `chosen` and look for `utility_violated`.

## Cost and time
Nothing here was timed on real hardware. Estimate only: pilot a few dollars, paper run
roughly $25 to $45. After the pilot, look at the seconds in `results/ledger.json` and
extrapolate before starting the paper run. The 7B pair is the expensive one; delete it from
`pairs` if needed.

## New version run for 7B

python -m pytest -q
modal run modal_app.py --config configs/pilot_7b.yaml

## Layout
    modal_app.py                 Modal entry point, caching, checkpoints
    configs/                     smoke, pilot, paper
    honesty_transfer/data.py     items, splits, prompts, anchors
    honesty_transfer/experiment.py  the experiments (backend-independent)
    honesty_transfer/backend_torch.py  activations, steering hooks, gradients, LoRA
    honesty_transfer/backend_fake.py   synthetic model for tests
    honesty_transfer/align.py stats.py grading.py report.py budget.py
