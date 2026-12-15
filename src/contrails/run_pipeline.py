###############################
### Daniel A. Williams 2025 ###
###############################
#
# End-to-end reproducibility pipeline. Runs the four namelist-driven stages in
# order — contrail_sampler -> climate_extractor -> stochastic_sampler ->
# population_analysis — then verifies the final classification metrics against
# a reference JSON (see reference_metrics in src/namelists/pipeline.nml) within
# the configured tolerances.
#
# Usage:
#   pixi run pipeline                      # uses src/namelists/pipeline.nml
#   python src/contrails/run_pipeline.py src/namelists/pipeline.nml
#   python src/contrails/run_pipeline.py src/namelists/pipeline.nml --dry-run
#   python src/contrails/run_pipeline.py src/namelists/pipeline.nml --stage src/namelists/stochastic_sampler.nml
#
# Each entry in `stages` is a namelist whose file stem matches the stage script
# (src/contrails/<stem>.py). Stage outputs chain via the output_file paths in
# the stage namelists: extracted NetCDFs go to
# data/williams2026_contrails/era5_oc_extractions/ and the analysis outputs
# (lookup tables, metrics JSONs) to data/williams2026_contrails/bayes_factors/.
#

import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
repo_root = Path(__file__).resolve().parents[2]
os.chdir(repo_root)

import typer
from rich.console import Console
from rich.table import Table

from contrails.namelist import load_or_exit, print_config_table

app = typer.Typer(no_args_is_help=True)
console = Console()

# Stages whose script takes the namelist via --namelist (they have their own
# positional args); all others take the namelist as a positional argument.
NAMELIST_OPTION_STAGES = {'contrail_sampler', 'climate_extractor', 'stochastic_sampler'}


#####################################################
# #%% NAMELIST CONFIGURATION
#####################################################

@dataclass
class PipelineConfig:
    """Configuration for the end-to-end pipeline run.

    Precedence: built-in defaults < namelist values < explicit CLI options.
    """
    stages: list[Path] = field(default_factory=list)  # required (non-empty)
    reference_metrics: Path | None = None              # required: JSON with reference counts/metrics
    metrics_json: Path | None = None                   # required: where population_analysis writes its metrics
    count_rel_tol: float = 0.005                       # counts must be within ±0.5% of reference
    metric_abs_tol: float = 0.005                      # scalar metrics within ±0.005 absolute


def stage_command(stem: str, namelist: Path, metrics_json: Path | None) -> list[str]:
    """Build the command to run one pipeline stage."""
    script = repo_root / 'src' / 'contrails' / f'{stem}.py'
    if not script.exists():
        console.print(f'[bold red]Error:[/] no stage script for namelist {namelist.name}: expected {script}')
        raise typer.Exit(code=1)
    if stem in NAMELIST_OPTION_STAGES:
        cmd = [sys.executable, str(script), '--namelist', str(namelist)]
    else:
        cmd = [sys.executable, str(script), str(namelist)]
    if stem == 'population_analysis' and metrics_json is not None:
        cmd += ['--metrics-json', str(metrics_json)]
    return cmd


#####################################################
# #%% VERIFICATION
#####################################################

def verify_metrics(reference: dict, actual: dict, count_rel_tol: float, metric_abs_tol: float) -> bool:
    """Compare actual vs reference metrics; print a rich pass/fail table. Returns True if all pass."""
    table = Table(title='Pipeline verification: actual vs reference')
    table.add_column('Quantity')
    table.add_column('Reference', justify='right')
    table.add_column('Actual', justify='right')
    table.add_column('|diff|', justify='right')
    table.add_column('Tolerance', justify='right')
    table.add_column('Result')

    all_pass = True
    for key in ('tp', 'fp', 'fn', 'tn'):
        ref = float(reference['counts'][key])
        act = float(actual['counts'][key])
        tol = count_rel_tol * abs(ref)
        ok = abs(act - ref) <= tol
        all_pass &= ok
        table.add_row(f'count {key}', f'{int(ref):,}', f'{int(act):,}', f'{abs(act-ref):.1f}',
                      f'±{tol:.1f}', '[green]PASS[/]' if ok else '[bold red]FAIL[/]')
    for key, ref in reference['metrics'].items():
        act = float(actual['metrics'][key])
        tol = metric_abs_tol
        ok = abs(act - ref) <= tol
        all_pass &= ok
        table.add_row(key, f'{ref:.6f}', f'{act:.6f}', f'{abs(act-ref):.2e}',
                      f'±{tol}', '[green]PASS[/]' if ok else '[bold red]FAIL[/]')
    console.print()
    console.print(table)
    if all_pass:
        console.print('[bold green]PASS:[/] all quantities within tolerance '
                      f'(counts ±{count_rel_tol:.1%}, metrics ±{metric_abs_tol}).')
    else:
        console.print('[bold red]FAIL:[/] one or more quantities outside tolerance '
                      f'(counts ±{count_rel_tol:.1%} of reference, metrics ±{metric_abs_tol} absolute). '
                      'See the table above for the current state; no values have been adjusted.')
    return all_pass


#####################################################
# #%% MAIN COMMAND
#####################################################

@app.command()
def run_pipeline(
    namelist_file: Path = typer.Argument(..., exists=True, file_okay=True, dir_okay=False,
                                         help='Pipeline namelist (see src/namelists/pipeline.nml).'),
    dry_run: bool = typer.Option(False, '--dry-run',
                                 help='Print the resolved configuration and stage plan, and exit without running.'),
    stages: Optional[list[str]] = typer.Option(None, '--stage',
                                               help='Run only these stage namelists (repeatable), e.g. '
                                                    '--stage src/namelists/stochastic_sampler.nml. Overrides the namelist.'),
) -> None:
    """
    Run the end-to-end contrails pipeline stages and verify the final
    classification metrics against the reference values.
    """
    cli = {'stages': [Path(s) for s in stages] if stages else None}
    config = load_or_exit(PipelineConfig, namelist_file, cli,
                          required=('reference_metrics', 'metrics_json'),
                          path_keys=('reference_metrics', 'stages'))
    if not config.stages:
        console.print('[bold red]Error:[/] stages list is empty (namelist key or --stage options).')
        raise typer.Exit(code=1)
    print_config_table(config, namelist_file)

    console.print('\n[bold]Stage plan:[/]')
    for nml in config.stages:
        console.print(f'  {nml.stem}: {" ".join(stage_command(nml.stem, nml, config.metrics_json)[1:])}')
    if dry_run:
        console.print('\n[bold]Dry run:[/] configuration OK, exiting without running.')
        return

    for nml in config.stages:
        console.print()
        console.rule(f'[bold]Stage: {nml.stem}')
        cmd = stage_command(nml.stem, nml, config.metrics_json)
        console.print(f'$ {" ".join(cmd)}')
        result = subprocess.run(cmd, cwd=repo_root)
        if result.returncode != 0:
            console.print(f'[bold red]Stage {nml.stem} failed with exit code {result.returncode}; aborting pipeline.[/]')
            raise typer.Exit(code=result.returncode)

    # ---- Verification against reference metrics ------------------------------
    console.print()
    console.rule('[bold]Verification')
    if not Path(config.metrics_json).exists():
        console.print(f'[bold red]Error:[/] metrics file {config.metrics_json} not found — is the '
                      'population_analysis stage in the stages list?')
        raise typer.Exit(code=1)
    reference = json.loads(Path(config.reference_metrics).read_text())
    actual = json.loads(Path(config.metrics_json).read_text())
    console.print(f'Reference: {config.reference_metrics}')
    console.print(f'Actual:    {config.metrics_json}')
    ok = verify_metrics(reference, actual, config.count_rel_tol, config.metric_abs_tol)
    if not ok:
        raise typer.Exit(code=1)


def main():
    app()


if __name__ == "__main__":
    main()
