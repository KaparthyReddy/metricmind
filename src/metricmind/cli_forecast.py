"""metricmind forecast ...: train, inspect and serve the forecasting model."""
from __future__ import annotations

import os
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .agents.ports import ForecastSpec
from .catalog import load_catalog
from .config import get_settings
from .errors import MetricMindError
from .forecast import ModelRegistry, build_forecaster
from .forecast.series import build_training_series
from .governance import Principal, build_guard
from .warehouse import Warehouse

console = Console()
forecast_app = typer.Typer(help="Forecasting model.", no_args_is_help=True)
DEFAULT_METRICS = ["revenue", "orders", "units", "refunds", "gross_revenue"]


def _fail(e: Exception) -> None:
    if isinstance(e, MetricMindError):
        console.print(Text(f"{e.code}: {e.message}", style="red"))
        if e.suggestions:
            console.print(Text("try: " + ", ".join(e.suggestions), style="yellow"))
    else:
        console.print(Text(f"error: {e}", style="red"))
    raise typer.Exit(1)


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x * 100:.2f}%"


@forecast_app.command("train")
def train(metric: Optional[list[str]] = typer.Option(None, "--metric", "-m", help="repeatable; default: the main additive metrics"),
          epochs: int = typer.Option(60), hidden: int = typer.Option(256), seed: int = typer.Option(0)) -> None:
    """Train a quantile model on the warehouse and register it; the last 84 days are held out."""
    from .forecast.train import train_and_register
    s = get_settings()
    try:
        cat = load_catalog(s.catalog_path)
        wh = Warehouse(s.warehouse_path)
        series = build_training_series(cat, wh, metric or DEFAULT_METRICS)
        console.print(Text(f"{len(series)} series, data through {wh.as_of()}"))
        version, meta = train_and_register(
            series, ModelRegistry(s.model_dir), epochs=epochs, hidden=hidden, seed=seed,
            progress=lambda e, tl, vl: console.print(Text(f"  epoch {e:3d}  train {tl:.4f}  validation {vl:.4f}", style="dim")))
    except Exception as e:  # noqa: BLE001
        _fail(e)
        return
    console.print(Text(f"\nmodel {version} saved and promoted (trained through {meta['trained_through']})", style="green"))
    _show_evaluation(meta)


def _show_evaluation(meta: dict) -> None:
    ev = meta.get("evaluation") or {}
    t = Table(title=f"held-out evaluation ({meta.get('holdout_days')} days the model never saw; lower error is better)")
    for c in ("metric", "windows", "model error", "seasonal naive", "moving average", "interval coverage"):
        t.add_column(c)
    rows = [*sorted((ev.get("by_metric") or {}).items()), ("ALL", ev.get("overall"))]
    for name, e in rows:
        if e:
            t.add_row(name, str(e["windows"]), _pct(e["wape_model"]), _pct(e["wape_seasonal_naive"]),
                      _pct(e["wape_moving_average"]), _pct(e["coverage"]))
    console.print(t)


@forecast_app.command("models")
def models() -> None:
    """List the trained model versions."""
    reg = ModelRegistry(get_settings().model_dir)
    cur = reg.current_version()
    if not reg.versions():
        console.print(Text("no trained models yet: run `metricmind forecast train`", style="yellow"))
        return
    for v in reg.versions():
        m = reg.meta(v)
        ov = (m.get("evaluation") or {}).get("overall") or {}
        console.print(Text(f"{'*' if v == cur else ' '} {v}  series {m.get('series')}  window {m.get('window')}  "
                           f"horizon {m.get('horizon')}  held-out error {_pct(ov.get('wape_model'))} vs "
                           f"seasonal naive {_pct(ov.get('wape_seasonal_naive'))}"))


@forecast_app.command("evaluate")
def evaluate(version: Optional[str] = typer.Argument(None, help="default: the current model")) -> None:
    """Show the held-out evaluation stored with a model."""
    reg = ModelRegistry(get_settings().model_dir)
    v = version or reg.current_version()
    if not v:
        console.print(Text("no trained models yet", style="yellow"))
        raise typer.Exit(1)
    _show_evaluation(reg.meta(v))


@forecast_app.command("promote")
def promote(version: str) -> None:
    """Make a version the one the agent uses."""
    try:
        ModelRegistry(get_settings().model_dir).promote(version)
    except MetricMindError as e:
        _fail(e)
    console.print(Text(f"{version} is now the current model", style="green"))


@forecast_app.command("run")
def run(metric: str, horizon: int = typer.Option(28, "--horizon", "-n"),
        where: Optional[list[str]] = typer.Option(None, "--where", "-w", help="dimension=value, repeatable"),
        role: str = typer.Option("analyst", "--role", "-r")) -> None:
    """Forecast one metric as a role (the history is fetched through the access policy)."""
    from .cli import _parse_where
    try:
        guard = build_guard()
        fc = build_forecaster(get_settings(), guard)
        res = fc.forecast(Principal(os.environ.get("USER", "cli"), role),
                          ForecastSpec(metric=metric, filters=_parse_where(where or [], guard.catalog), horizon_days=horizon))
    except MetricMindError as e:
        _fail(e)
        return
    console.print(Text(f"{res.metric}  method: {res.model}  history ends {res.history_end}", style="bold"))
    if res.backtest:
        console.print(Text("  held-out: " + "  ".join(f"{k} {v * 100:.2f}%" for k, v in res.backtest.items())))
    t = Table()
    for c in ("date", "forecast", "lower", "upper"):
        t.add_column(c, justify="right")
    for d, p, lo, hi in list(zip(res.dates, res.point, res.lower, res.upper))[:21]:
        t.add_row(str(d), f"{p:,.2f}", f"{lo:,.2f}", f"{hi:,.2f}")
    console.print(t)
    for n in res.notes:
        console.print(Text(f"note: {n}", style="yellow"))


@forecast_app.command("serve")
def serve(host: str = typer.Option("127.0.0.1"), port: int = typer.Option(8100)) -> None:
    """Run the model service (numbers in, quantiles out; no data access)."""
    import uvicorn
    from .forecast.service import create_app
    uvicorn.run(create_app(), host=host, port=port, log_level="info")
