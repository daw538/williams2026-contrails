###############################
### Daniel A. Williams 2025 ###
###############################
#
# Shared Fortran-style namelist parsing and configuration helpers, used by
# all pipeline scripts (contrail_sampler.py, climate_extractor.py,
# stochastic_sampler.py, population_analysis.py, run_pipeline.py) so that
# their configuration logic is consistent.
#
# A namelist file contains one group:
#     &group_name
#         key = value          ! or # comments allowed
#         list_key = 'a', 'b'  ! comma-separated lists
#     /
# Relative paths are resolved against the repository root. Values may be
# quoted strings, integers, floats, logicals (.true./.false./true/false) or
# comma-separated lists of those.
#
# Resolution precedence in every script: built-in defaults < namelist values
# < explicitly-given command-line options.
#

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, get_args, get_origin

import typer
from rich.console import Console
from rich.table import Table

console = Console()


class NamelistError(ValueError):
    """Raised for any namelist parse/validation problem; callers print it via rich."""


def strip_comment(line: str) -> str:
    """Remove a Fortran-style '!' (or '#') comment, ignoring quoted text."""
    quote = None
    for i, ch in enumerate(line):
        if quote is None:
            if ch in ('\'', '"'):
                quote = ch
            elif ch in ('!', '#'):
                return line[:i]
        elif ch == quote:
            quote = None
    return line


def split_top_level(value: str) -> list[str]:
    """Split a namelist value on commas that are outside quotes."""
    parts, buf, quote = [], [], None
    for ch in value:
        if quote is None:
            if ch in ('\'', '"'):
                quote = ch
                buf.append(ch)
            elif ch == ',':
                parts.append(''.join(buf))
                buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)
            if ch == quote:
                quote = None
    parts.append(''.join(buf))
    return [p.strip() for p in parts if p.strip()]


def parse_value(token: str, lineno: int, key: str) -> Any:
    """Parse a single namelist value: quoted string, logical, integer, float, or bare string."""
    token = token.strip()
    if len(token) >= 2 and token[0] in ('\'', '"') and token[-1] == token[0]:
        return token[1:-1]
    low = token.lower()
    if low in ('.true.', 'true', 't'):
        return True
    if low in ('.false.', 'false', 'f'):
        return False
    try:
        return int(token)
    except ValueError:
        pass
    try:
        return float(token)
    except ValueError:
        pass
    if token:
        return token
    raise NamelistError(f'line {lineno}: empty value for key "{key}"')


def parse_namelist(path: Path) -> tuple[dict, dict]:
    """Parse a Fortran-style namelist file (`&group` ... `/`).

    Returns (values, linenos): key -> parsed value (lists for comma-separated
    values) and key -> source line number.
    """
    values: dict = {}
    linenos: dict = {}
    in_group = False
    group_count = 0
    for lineno, raw in enumerate(Path(path).read_text().splitlines(), start=1):
        line = strip_comment(raw).strip()
        if not line:
            continue
        if line.startswith('&'):
            if in_group:
                raise NamelistError(f'line {lineno}: nested namelist group')
            in_group = True
            group_count += 1
            continue
        if line == '/':
            in_group = False
            continue
        if not in_group:
            raise NamelistError(f'line {lineno}: content outside of a namelist group: {raw.strip()!r}')
        if '=' not in line:
            raise NamelistError(f'line {lineno}: expected "key = value", got: {raw.strip()!r}')
        key, _, value = line.partition('=')
        key = key.strip().lower()
        if not key:
            raise NamelistError(f'line {lineno}: empty key in: {raw.strip()!r}')
        if key in values:
            raise NamelistError(f'line {lineno}: duplicate key "{key}"')
        items = split_top_level(value)
        if not items:
            raise NamelistError(f'line {lineno}: empty value for key "{key}"')
        parsed = [parse_value(item, lineno, key) for item in items]
        values[key] = parsed if len(parsed) > 1 else parsed[0]
        linenos[key] = lineno
    if group_count == 0:
        raise NamelistError('no namelist group found (expected a "&group_name" ... "/" block)')
    if group_count > 1:
        raise NamelistError(f'expected exactly one namelist group, found {group_count}')
    if in_group:
        raise NamelistError('namelist group not terminated (missing "/")')
    return values, linenos


def _coerce_scalar(key: str, value: Any, ftype: Any, lineno: int) -> Any:
    """Coerce one scalar value to the field type."""
    if ftype is Path:
        if not isinstance(value, (str, Path)):
            raise NamelistError(f'line {lineno}: key "{key}" must be a path string, got {value!r}')
        return Path(str(value))
    if ftype is str:
        if not isinstance(value, str):
            raise NamelistError(f'line {lineno}: key "{key}" must be a string, got {value!r}')
        return value
    if ftype is bool:
        if not isinstance(value, bool):
            raise NamelistError(f'line {lineno}: key "{key}" must be a logical (.true./.false.), got {value!r}')
        return value
    if ftype is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise NamelistError(f'line {lineno}: key "{key}" must be a number, got {value!r}')
        return float(value)
    if ftype is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise NamelistError(f'line {lineno}: key "{key}" must be an integer, got {value!r}')
        return value
    raise NamelistError(f'line {lineno}: unsupported type {ftype} for key "{key}"')


def coerce_value(key: str, value: Any, ftype: Any, lineno: int) -> Any:
    """Coerce a parsed value (scalar or list) to a dataclass field type, including
    Optional[...] unions and list[...] fields."""
    origin = get_origin(ftype)
    if origin is list:
        (item_type,) = get_args(ftype) or (str,)
        items = value if isinstance(value, list) else [value]
        return [_coerce_scalar(key, v, item_type, lineno) for v in items]
    if origin is tuple:
        item_types = get_args(ftype)
        items = value if isinstance(value, list) else [value]
        return tuple(_coerce_scalar(key, v, t, lineno) for v, t in zip(items, item_types))
    if origin is not None and isinstance(origin, type) and issubclass(origin, type(None)):
        return None
    # Union (e.g. Path | None): try each non-None member type
    args = [a for a in get_args(ftype)] if origin is not None else []
    if args and type(None) in args:
        args = [a for a in args if a is not type(None)]
        if value is None:
            return None
        if len(args) == 1:
            return coerce_value(key, value, args[0], lineno)
        for a in args:
            try:
                return coerce_value(key, value, a, lineno)
            except NamelistError:
                continue
        raise NamelistError(f'line {lineno}: key "{key}" does not match any of {args}: {value!r}')
    return _coerce_scalar(key, value, ftype, lineno)


def resolve_config(config_cls, namelist_file: Path | None, cli_overrides: dict | None = None,
                   required: tuple = (), path_keys: tuple = ()) -> Any:
    """Build a config dataclass instance.

    Precedence: built-in defaults < namelist values < explicit CLI overrides
    (keys in `cli_overrides` whose value is not None).

    required: field names that must end up non-None.
    path_keys: field names whose Path value must exist on disk.
    """
    cli_overrides = cli_overrides or {}
    field_map = {f.name: f for f in fields(config_cls)}

    values: dict = {}
    linenos: dict = {}
    if namelist_file is not None:
        values, linenos = parse_namelist(namelist_file)
        unknown = sorted(set(values) - set(field_map))
        if unknown:
            raise NamelistError(f'unknown keys in {namelist_file}: {", ".join(unknown)}. '
                                f'Valid keys: {", ".join(field_map)}')

    merged = dict(values)
    merged_linenos = dict(linenos)
    for key, cli_value in cli_overrides.items():
        if key not in field_map:
            raise NamelistError(f'CLI override "{key}" is not a field of {config_cls.__name__}')
        if cli_value is not None:
            merged[key] = cli_value
            merged_linenos[key] = 0  # 0 marks a CLI-sourced value in error messages

    kwargs = {}
    for key, value in merged.items():
        kwargs[key] = coerce_value(key, value, field_map[key].type, merged_linenos.get(key, 0))
    config = config_cls(**kwargs)

    missing = [k for k in required if getattr(config, k) is None]
    if missing:
        src = namelist_file if namelist_file is not None else 'command line'
        raise NamelistError(f'missing required keys ({src}): {", ".join(missing)}')
    for key in path_keys:
        p = getattr(config, key)
        if p is None:
            continue
        if isinstance(p, list):
            for item in p:
                if not Path(item).exists():
                    raise NamelistError(f'{key}: path does not exist: {item}')
        elif not Path(p).exists():
            raise NamelistError(f'{key}: path does not exist: {p}')
    return config


def print_config_table(config, source) -> None:
    """Print the resolved configuration as a rich table."""
    table = Table(title=f'Configuration from {source}')
    table.add_column('Key')
    table.add_column('Value', overflow='fold')
    for f in fields(config):
        table.add_row(f.name, str(getattr(config, f.name)))
    console.print(table)


def load_or_exit(config_cls, namelist_file: Path | None, cli_overrides: dict | None = None,
                 required: tuple = (), path_keys: tuple = ()) -> Any:
    """resolve_config wrapper that reports errors via rich and exits with code 1."""
    try:
        return resolve_config(config_cls, namelist_file, cli_overrides, required, path_keys)
    except NamelistError as exc:
        where = f' in {namelist_file}' if namelist_file is not None else ''
        console.print(f'[bold red]Error{where}:[/] {exc}')
        raise typer.Exit(code=1)
