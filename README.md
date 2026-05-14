This `code/` directory is a curated export of the project code.

It is organized to separate runnable code from manuscript artifacts, cached results, and raw panel-data files.

The two main subdirectories are:

`sims/`

This contains the simulation scripts, helper utilities, and the Stan file used in the simulation experiments. Result files, logs, and plot outputs are intentionally excluded.

`data_application/`

This contains self-contained versions of the three probit data-application samplers together with a synthetic panel-data generator. The synthetic dataset matches the final application dimensions used in the paper:

- `T = 803` trips
- `C = 26` product subcategories
- `H = 793` households
- `P = 9` covariates
- `E = 325` graph edges

The synthetic data preserves the same department/block graph structure as the paper, but it does not include any real records from the underlying application.
