"""Chronological validation and conditional spend scenarios for the MMM workbook."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler


WORKBOOK_COLUMNS = {
    "DATE": "date",
    "SALES ($)": "sales",
    "Unit Price ($)": "price",
    "Consumer Price Index (CPI)": "cpi",
    "Consumer Confidence Index(CCI)": "cci",
    "Producer Price Index (PPI)": "ppi",
    "Advertising Expenses(TV)": "tv",
    "Advertising Expenses(Newspaper ads)": "newspaper",
    "Advertising Expenses(Radio)": "radio",
    "Advertising Expenses(Internet)": "internet",
    "Advertising Expenses (SMS)": "sms",
}
CHANNELS = ("TV + Newspaper", "Radio", "Internet", "SMS")
CONTROLS = ("price", "cpi", "cci", "ppi")


def load_workbook(path):
    frame = pd.read_excel(path).rename(columns=WORKBOOK_COLUMNS)
    required = tuple(WORKBOOK_COLUMNS.values())
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing workbook columns: {', '.join(missing)}")
    frame = frame.loc[:, list(required)].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame = frame.set_index("date").sort_index()
    if frame.empty or frame.index.hasnans or not frame.index.equals(
        pd.date_range(frame.index.min(), periods=len(frame), freq="D")
    ):
        raise ValueError("Expected exactly one row per day with no gaps.")
    frame = frame.apply(pd.to_numeric, errors="raise")
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Sales, media spend and controls must be finite numbers.")
    spend = frame[["tv", "newspaper", "radio", "internet", "sms"]]
    if (spend < 0).to_numpy().any():
        raise ValueError("Media spend must be nonnegative.")
    frame["TV + Newspaper"] = spend["tv"] + spend["newspaper"]
    frame[["Radio", "Internet", "SMS"]] = spend[["radio", "internet", "sms"]]
    return frame[["sales", *CONTROLS, *CHANNELS, "tv", "newspaper"]]


@dataclass(frozen=True)
class Settings:
    alpha: float
    decay: float = 0.0
    half_saturation: float = 1.0
    hill_slope: float = 1.0


@dataclass
class FittedModel:
    settings: Settings
    ridge: Pipeline
    media_scale: np.ndarray | None = None
    use_lag: bool = False


def adstock(spend, decay):
    """Compute spend plus decayed past spend along the time axis."""
    return lfilter([1.0], [1.0, -decay], spend, axis=0)


def hill(adstocked, scale, settings):
    normalized = adstocked / (scale * settings.half_saturation)
    powered = normalized ** settings.hill_slope
    return powered / (1.0 + powered)


def controls(frame, use_lag):
    days = (frame.index - pd.Timestamp("2000-01-01")).days.to_numpy()
    annual_phase = 2 * np.pi * days / 365.25
    year_terms = [
        curve(harmonic * annual_phase)
        for harmonic in (1, 2)
        for curve in (np.sin, np.cos)
    ]
    weekly_terms = np.eye(7)[frame.index.dayofweek][:, 1:]
    design = np.column_stack([frame[list(CONTROLS)], days, weekly_terms, *year_terms])
    if use_lag:
        design = np.column_stack([design, frame["sales"].shift().to_numpy()])
    return design


def fit_model(history, settings, *, media, lag=False):
    design = controls(history, lag)
    scale = None
    if media:
        carried = adstock(history[list(CHANNELS)].to_numpy(), settings.decay)
        max_spend = carried.max(axis=0)
        scale = np.where(max_spend > 0, max_spend, 1.0)
        design = np.column_stack([design, hill(carried, scale, settings)])
    first = int(lag)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=settings.alpha))
    ridge.fit(design[first:], history["sales"].to_numpy()[first:])
    return FittedModel(settings, ridge, scale, lag)


def predict(frame, model, start, *, spend=None):
    """Predict a suffix while keeping its preceding adstock and sales history."""
    design = controls(frame, model.use_lag)[start:]
    if model.media_scale is not None:
        if spend is None:
            spend = frame[list(CHANNELS)].to_numpy()
        carried = adstock(spend, model.settings.decay)[start:]
        design = np.column_stack([design, hill(carried, model.media_scale, model.settings)])
    return model.ridge.predict(design)


def candidates(media):
    penalties = (0.1, 10.0, 100.0)
    if not media:
        return [Settings(alpha) for alpha in penalties]
    # Share a small grid across channels to limit model flexibility on one series.
    return [Settings(*values) for values in product(
        penalties, (0.0, 0.5, 0.8), (0.5, 1.0), (1.0, 2.0)
    )]


def select_settings(development, folds, *, media, lag=False):
    best_settings = None
    best_rmse = np.inf
    for settings in candidates(media):
        errors = []
        for train, validation in folds:
            model = fit_model(development.iloc[train], settings, media=media, lag=lag)
            prefix = development.iloc[:validation[-1] + 1]
            actual = development["sales"].iloc[validation]
            prediction = predict(prefix, model, validation[0])
            errors.append(root_mean_squared_error(actual, prediction))
        mean_rmse = float(np.mean(errors))
        if mean_rmse < best_rmse:
            best_settings, best_rmse = settings, mean_rmse
    return best_settings, best_rmse


def score(actual, prediction):
    return {
        "RMSE": root_mean_squared_error(actual, prediction),
        "R²": r2_score(actual, prediction),
    }


class SpendScenario:
    """Estimate conditional revenue differences for one fixed reporting period."""

    def __init__(self, frame, model, start):
        if model.media_scale is None or model.use_lag:
            raise ValueError("Use a media model without lagged outcomes for scenarios.")
        self.spend = frame[list(CHANNELS)].to_numpy()
        self.start = start
        self.period_spend = self.spend[start:].sum(axis=0)
        self.model = model
        self.baseline = predict(frame, model, start)
        # Media enter the fitted model additively. Convert each coefficient back
        # to Hill-feature units to compute exact prediction differences.
        ridge = model.ridge.named_steps["ridge"]
        scaler = model.ridge.named_steps["standardscaler"]
        self.media_coefs = ridge.coef_[-len(CHANNELS):] / scaler.scale_[-len(CHANNELS):]
        decay = model.settings.decay
        prior_carry = adstock(self.spend[:start], decay)[-1] if start else np.zeros(len(CHANNELS))
        period = adstock(self.spend[start:], decay)
        carry = decay ** np.arange(1, len(period) + 1)
        self.retained_carry = carry[:, None] * prior_carry
        self.period_carry = period
        self.baseline_hill = self._hill(period + self.retained_carry)

    def _hill(self, carried):
        return hill(carried, self.model.media_scale, self.model.settings)

    def channel_deltas(self, multipliers):
        transformed = self._hill(self.period_carry * multipliers + self.retained_carry)
        return (transformed - self.baseline_hill).sum(axis=0) * self.media_coefs

    def return_table(self):
        """Historical-period ROAS estimates and local sensitivity per extra spend unit."""
        zeros = np.zeros(len(CHANNELS))
        extra = 0.01
        revenue = -self.channel_deltas(zeros)
        marginal_delta = self.channel_deltas(np.ones(len(CHANNELS)) + extra)
        denominator = np.where(self.period_spend > 0, self.period_spend, np.nan)
        return pd.DataFrame({
            "Historical spend": self.period_spend,
            "Revenue vs zero period spend": revenue,
            "Model-implied ROAS (zero spend)": revenue / denominator,
            "Revenue per extra spend unit (+1%)": marginal_delta / (extra * denominator),
        }, index=CHANNELS)

    def optimize(self, limit=0.20):
        """Run a fixed-budget scenario within the stated channel movement limits."""
        if not 0 < limit < 1:
            raise ValueError("Channel movement limit must be between zero and one.")
        spend = self.period_spend
        active = spend > 0
        if not active.any():
            raise ValueError("Budget optimization requires positive period spend.")
        weights = spend[active] / spend.sum()
        baseline = np.ones(len(weights))
        bounds = [(1.0 - limit, 1.0 + limit)] * len(weights)
        constraint = {"type": "eq", "fun": lambda x: float(weights @ (x - baseline))}

        def expand(values):
            factors = np.ones(len(spend))
            factors[active] = values
            return factors

        def surplus(values):
            return self.channel_deltas(expand(values)).sum()

        revenue_scale = max(np.abs(self.baseline).sum(), 1.0)
        starts = [baseline]
        # Give the solver two additional feasible starting points per pair.
        for left in range(len(weights)):
            for right in range(left + 1, len(weights)):
                transfer = limit * min(weights[left], weights[right])
                for direction in (-1, 1):
                    start = baseline.copy()
                    start[left] += direction * transfer / weights[left]
                    start[right] -= direction * transfer / weights[right]
                    starts.append(start)
        best = baseline
        successes = 0
        for start in starts:
            result = minimize(
                lambda x: -surplus(x) / revenue_scale,
                start, method="SLSQP", bounds=bounds, constraints=[constraint],
                options={"ftol": 1e-12, "maxiter": 200},
            )
            if not result.success or abs(constraint["fun"](result.x)) > 1e-9:
                continue
            if np.any(np.abs(result.x - 1) > limit + 1e-9):
                continue
            successes += 1
            if surplus(result.x) > surplus(best):
                best = result.x
        status = "Feasible scenario" if successes else "Solver failed; historical allocation retained"
        factors = expand(best)
        result = pd.DataFrame({
            "Historical spend": spend,
            "Scenario spend": spend * factors,
            "Spend change (%)": 100.0 * (factors - 1),
            "Model-implied revenue change": self.channel_deltas(factors),
        }, index=CHANNELS)
        return result, status


def analyze(frame):
    """Select on an expanding development window and report a chronological backtest."""
    split = int(0.8 * len(frame))
    if split < 10:
        raise ValueError("Need at least 13 daily observations for the four-fold backtest.")
    development = frame.iloc[:split]
    folds = list(TimeSeriesSplit(n_splits=4).split(development))
    results, model_specs, predictions = {}, {}, {}
    # The daily forecast may use yesterday's actual sales. Spend scenarios must
    # be able to run across the whole period without actual in-period outcomes.
    modes = {
        "Planning · controls": (False, False),
        "Planning · MMM": (True, False),
        "One-day · controls + lag": (False, True),
        "One-day · MMM + lag": (True, True),
    }
    actual = frame["sales"].iloc[split:]
    planning_model = None
    for name, (media, lag) in modes.items():
        settings, cv_rmse = select_settings(development, folds, media=media, lag=lag)
        model = fit_model(development, settings, media=media, lag=lag)
        prediction = predict(frame, model, split)
        metrics = score(actual, prediction)
        results[name] = {"CV RMSE": cv_rmse, **metrics}
        model_specs[name] = vars(settings) | {"media": media, "uses lag": lag}
        predictions[name] = prediction
        if media and not lag:
            planning_model = model
    for label, days in (("One-day · repeat yesterday", 1), ("One-day · repeat last week", 7)):
        prediction = frame["sales"].shift(days).iloc[split:]
        results[label] = {"CV RMSE": np.nan, **score(actual, prediction)}
        predictions[label] = prediction.to_numpy()
    planning_naive = "Planning · repeat last observed week"
    prediction = np.resize(development["sales"].iloc[-7:].to_numpy(), len(actual))
    results[planning_naive] = {"CV RMSE": np.nan, **score(actual, prediction)}
    predictions[planning_naive] = prediction
    scenario = SpendScenario(frame, planning_model, split)
    optimization, solver_status = scenario.optimize()
    sensitivity = []
    dates = []
    # Use the development-selected settings for these descriptive stability checks.
    for train, validation in folds:
        model = fit_model(development.iloc[train], planning_model.settings, media=True)
        period = development.iloc[:validation[-1] + 1]
        comparison = SpendScenario(period, model, validation[0])
        sensitivity.append(
            comparison.return_table()["Revenue per extra spend unit (+1%)"].to_numpy()
        )
        dates.append(development.index[train[-1]].date())
    stability = pd.DataFrame(sensitivity, index=pd.Index(dates, name="Training end"), columns=CHANNELS)
    metrics = pd.DataFrame.from_dict(results, orient="index")
    evidence_limits = []
    if metrics.loc["Planning · MMM", "CV RMSE"] >= metrics.loc["Planning · controls", "CV RMSE"]:
        evidence_limits.append("The planning MMM did not improve on controls in forward validation.")
    if metrics.loc["Planning · MMM", "RMSE"] >= metrics.loc[planning_naive, "RMSE"]:
        evidence_limits.append("The planning MMM did not beat the fixed-origin seasonal baseline on the holdout.")
    sign_changes = (stability.min() < 0) & (stability.max() > 0)
    if sign_changes.any():
        channels = ", ".join(stability.columns[sign_changes])
        evidence_limits.append(f"Local returns changed sign across development windows for {channels}.")
    evidence_limits.append("The study has one observational series and no experiment to calibrate incrementality.")
    return {
        "metrics": metrics,
        "settings": pd.DataFrame.from_dict(model_specs, orient="index"),
        "predictions": pd.DataFrame({"Actual": actual.to_numpy(), **predictions}, index=actual.index),
        "channel_returns": scenario.return_table(),
        "marginal_stability": stability,
        "optimization": optimization,
        "solver_status": solver_status,
        "evidence_limits": evidence_limits,
        "tv_newspaper_correlation": development["tv"].corr(development["newspaper"]),
    }
