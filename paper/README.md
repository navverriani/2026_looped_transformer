# Looped Conformer encoders: report and slides

- `report.tex` + `appendix.tex` -> `report.pdf`: the course report (CS-433 project 2, IEEEtran as the course template):
  4 pages, then ethical risks, references and the appendix (reproducibility, all tables, Kuma and maze runs, AI usage).
- `looped-transformer.tex` -> `looped-transformer.pdf`: the long status report (ICASSP style, as the text injection paper).
- `slides.tex` -> `slides.pdf`: the same content as slides, with the same figures and tables.

Build: `make` (all PDFs), `make report` (only `report.pdf`). `make render` renders tables and plots from `tables-data/`.
`make sync` pulls the data first.

Only in `report.tex`:

- `scripts/main_table.py`: `tables-data/` -> `tables/main.tex`, LibriSpeech next to Loquacious, one row per encoder.
- `scripts/notes_tables.py`: the result tables in `experiment_notes/oleksandr.md` (`origin/main`) and
  `experiment_notes/taha*.md` (`origin/maze`), read with `git show` -> `tables/notes-*.tex`, `notes-values.tex`
  (`\nval{<table>}{<row>}{<column>}`) and `figures/maze-loops.pdf`. These runs (Kuma, laptop, Kaggle) have no
  Sisyphus outputs on RZ, so their notes in git are the source.
- `loq-sources-ctc`: greedy CTC on Loquacious by source, a table of `loquacious_tables()` as the others.

## Where the numbers come from

Tables are auto-generated, as in the text injection paper:
`tables()` in `sis_recipe/looped_transformer_david.py` builds every table from the outputs the experiments register
(WER files, `n_ep`, `train_time_hours`, `train_scores`) with Albert's `WriteTableDataJob`,
and writes a preview manifest per table, so an incomplete table renders with `---` for results still in progress.

`scripts/sync_tables.sh` resolves every cell again on RZ (`output/tables-data-preview`), pulls the JSON into `tables-data/`
and calls `scripts/render.sh`:

- `scripts/render_tables.py` (Albert's, unchanged): `tables-data/<name>.data.json` + `tables-spec/<name>.{spec.json,caption.tex}` -> `tables/<name>.tex`
- `scripts/values.py`: `tables-data/` -> `values.tex`, the numbers quoted in the text: `\val{<model>}{<column>}`
- `scripts/plot_figures.py`: `tables-data/` -> `figures/wer-search.pdf`, `figures/ctc-depth.pdf`
- `scripts/tables_to_pdf.sh` (Albert's): one PDF per table in `tables-pdf/`

Tables: `loops`, `baselines` (all four eval sets), `loops-short`, `baselines-short` (dev-other and test-other, for the slides),
`decoding` (the three searches), `ctc-depth` (CTC loss at every position),
`variants` (the two loops with all additions and their five variants, dev-other and test-other),
`variants-depth` (their CTC loss at every position).
Loquacious (`loq-loops`, `loq-variants`, `loq-baselines`, `loq-sources`): `loquacious_tables()` in the same recipe on RZ,
where all 25 encoders train again on Loquacious (25 h on one GPU); they come with the same sync.
A second Loquacious run of 20 of them is queued on JUPITER (`looped_transformer_david_fzj.py`, 9 h on 4 GPUs);
its tables are built there under the same names and are not used by this report.
`\val{best loop}{<column>}`: the loop encoder with the lowest AED+CTC WER on test-other so far.
`\val{loq <model>}{<column>}` and `\val{loq variant <what it changes>}{<column>}`: the Loquacious numbers.

Edit captions and headers in `tables-spec/`, never `tables/*.tex`.
New rows or columns: edit `tables()` in the recipe, then load the recipe once (a manager start does it) for the new manifest.

The numbers quoted in the text of the report and of the slides come from `values.tex`, so they follow a sync.
Not generated: the statements around them ("better", "on par", ranges of gains such as `\rescgain`). Reread them after a sync.

Searches: CTC = greedy (`ctc-greedy-res.txt`), AED rescoring and joint AED+CTC search from Albert's
`aed_ctc_timesync_recog_recomb_auto_scale` (`aed+ctc/rescore-res.txt`, `aed+ctc/recog-1stpass-res.txt`).

## Figures

- `figures/encoders.tex`, `figures/passes.tex`, `figures/experiments.tex`: TikZ, colors in `figures/style.tex`.
- `figures/*.pdf`: generated, see above.

## References

`refs.bib`: entries from the thesis / ICLR / text injection bib files.
The entries below the "added for this report" line are new and not checked against a source yet.
