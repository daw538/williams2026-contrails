# Scripts in `src/`

Python code for the contrails analysis. All commands below are run from the
repository root (the folder containing `pyproject.toml`), using `pixi run`.

## Setting up the environment

The project uses [pixi](https://pixi.sh) to manage its Python environment.
The exact package versions for every supported system are pinned in
`pixi.lock`, so anyone who follows these steps gets the same environment.

1. Install pixi if you don't have it:

   ```
   curl -fsSL https://pixi.sh/install.sh | sh
   ```

2. From the repository root, create the environment:

   ```
   pixi install --locked
   ```

   `--locked` means "use `pixi.lock` exactly as it is" — it fails rather than
   quietly picking different package versions, which is what you want for
   reproducing results. The first run downloads and installs everything, so it
   takes a few minutes; after that the environment is already there.

   Supported systems: 64-bit Linux, and macOS on both Apple Silicon
   (`osx-arm64`) and Intel (`osx-64`). The lock file already contains pinned
   packages for all three, so no extra steps are needed on a Mac.

3. Run any command as usual, e.g. `pixi run pipeline` below. If the
   environment is missing, `pixi run` creates it for you automatically.

To also get Jupyter Lab for the notebooks, install the `dev` environment:

```
pixi install --locked --environment dev
pixi run --environment dev lab
```

If you change `pyproject.toml` (for example add a package with
`pixi add <package>`), run `pixi lock` afterwards to update `pixi.lock`, and
commit both files together.

## The short version

To run the whole analysis from start to finish:

```
pixi run pipeline
```

This runs the four steps below in order, then compares the final statistics
against the saved reference values from the manuscript (kept at
`data/williams2026_contrails/bayes_factors/reference_metrics.json`). It
prints a table of each number with PASS or FAIL next to
it, and exits with an error if anything fails, so you can tell at a glance
whether the results reproduce.

## The four steps, in order

| Step | Script | What it does |
|------|--------|--------------|
| 1 | `contrails/contrail_sampler.py` | Reads the raw Open Contrails satellite records and writes the contrail locations to a NetCDF file. Slow — it processes every image. |
| 2 | `contrails/climate_extractor.py` | Samples the ERA5 weather data at each contrail location. |
| 3 | `contrails/stochastic_sampler.py` | Samples ERA5 at random points in the same region, for comparison. |
| 4 | `contrails/population_analysis.py` | The statistics: binning, Bayes factor tables, and the classification metrics. |

Each step's output feeds the next, through the file paths written in the
namelist files.

## Where the settings live

Each step reads its settings from a namelist file in `src/namelists/`:

- `src/namelists/contrail_sampler.nml`
- `src/namelists/climate_extractor.nml`
- `src/namelists/stochastic_sampler.nml`
- `src/namelists/population_analysis.nml`
- `src/namelists/pipeline.nml` (only used by the `pixi run pipeline` command above)

Edit these files to change input files, dates, or output locations. If you also
pass a command-line option, that option wins over the namelist value.

## Running steps one at a time

```
pixi run contrail-sampler -- --namelist src/namelists/contrail_sampler.nml
pixi run climate-extractor -- --namelist src/namelists/climate_extractor.nml
pixi run stochastic-sampler -- --namelist src/namelists/stochastic_sampler.nml
pixi run population-analysis
```

The scripts also work without a namelist, using plain command-line options —
run any of them with `-- --help` to see what is available. Add `--dry-run` to
print the settings that would be used without doing any work.

To run only some steps of the full pipeline:

```
pixi run pipeline -- --stage src/namelists/stochastic_sampler.nml --stage src/namelists/population_analysis.nml
```

## Things worth knowing

- Each run writes its outputs into two folders: `data/williams2026_contrails/era5_oc_extractions/`
  for the extracted NetCDF files, and `data/williams2026_contrails/bayes_factors/`
  for the Bayes-factor lookup tables and the metrics JSON files. Output file
  names are fixed (e.g. `oc_contrail_points.nc`) so re-runs overwrite the
  previous run's files in place.
- Step 1 is the slow one. If its output file already exists, set
  `skip_if_exists = .true.` in `src/namelists/contrail_sampler.nml` (or pass
  `--skip-if-exists`) to reuse it instead of re-reading all the satellite
  records.
- Relative file paths in the namelists are resolved from the repository root,
  so run from there.
- `pixi run pipeline -- --dry-run` shows the planned steps and settings without
  running anything.

## Other code in this directory

- `contrails/contrail_extraction.py`, `contrails/open_contrails.py` — the
  original extraction code and dataset reader, kept for reference.
- `contrails/opencontrails_dataset_size.py` — prints the size of the raw
  dataset: `pixi run dataset-size`.
- `contrails/climate_extractor_scripts.sh` — example shell commands for the
  climate extractor.
- `cds_tools/` — downloads ERA5 data (`era5.py`) and converts it to zarr
  (`convert_datasets_to_zarr.py`).
- `geodata/`, `visuals/`, `force_module_reload.py` — supporting helpers.
