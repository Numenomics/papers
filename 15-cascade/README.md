# Cascade for budgeted posterior inference

The [main paper](manuscript/main.typ) asks how often Cascade finished within 30 seconds. It completed 40 of 72 runs. Only one of 24 model entries finished on all three seeds with reported R̂ ≤ 1.01 and zero divergences on each seed.

The included [note on coupled final moves](manuscript/coupled.typ) compares independent and coupled proposals for one final Metropolis step per saved state. Independent moves passed 8 of 18 trials and coupled moves passed 14. These were local development runs on a shared Colab CPU. They received no independent competition verification.

## Reproduce both tables

Run these commands from `15-cascade/` with Python 3.10 or later. Both scripts use only the standard library and read the bundled results. Each comparison prints nothing if the output matches.

```bash
python3 summarize.py | diff -u manuscript/counts.json -
python3 check_coupled.py | diff -u manuscript/coupled.json -
```

[The posterior summary](summarize.py) reads [the archived seed arrays](results/9ed045a.json) and rebuilds [the posterior table](manuscript/counts.json). You can also pass the input path explicitly. The archive labels Cascade as `Cascade_vNext` and the internal FisherGM variant of NUTS as `Nutpie`. The table excludes the separate 2D experiment because its records disagree. At ε = 0.04 the raw flags mark all 170 runs successful while the summary reports 130 failures.

[The paired comparison](check_coupled.py) reads [the Frontier runs](results/frontier.json) and rebuilds [the final-move table](manuscript/coupled.json). It counts runs with status `ok` and a true `standard.b_high` flag, the 15-second Standard criterion. It also checks that coupling retained every pass of each control and added six against each.

These commands recount recorded outcomes. The bundled data do not include raw chains or the separate follow-up experiments.

## Build the paper

From the same directory, use Typst with the papers repository root as the document root so the shared template is available. Both formats include the final-move note.

```bash
typst compile --root .. manuscript/main.typ /tmp/p15.pdf
typst compile --features html --format html --root .. manuscript/main.typ /tmp/p15.html
```

## Optional resources

The [Rust reference implementation](https://github.com/Numenomics/numenomics), [Lean 4 proofs](https://github.com/Numenomics/pudding) and [interactive visualization](https://atlas.numenomics.com) are available separately.
