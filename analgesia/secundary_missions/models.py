"""Model layer: regressions with a random intercept per grouping factor.

Missions of the same physician are not independent, so every multivariable model
groups on physician identity.

Binary outcomes are fitted as linear probability models (`fit_mixed_linear`), which
gives risk differences and a usable variance component. The Bayesian logistic GLMM
that was used previously (`BinomialBayesMixedGLM.fit_map`) does not converge on this
data -- it drives the random-effect SDs to ~1e-60 and reports an ICC of exactly zero
-- so it has been removed. `fit_gee_logit` supplies population-averaged odds ratios
alongside, as a cross-check and for comparability with the published literature.
"""

from __future__ import annotations

from enum import Enum

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.cov_struct import Exchangeable
from statsmodels.genmod.families import Binomial
from statsmodels.genmod.generalized_estimating_equations import GEE
from sklearn.preprocessing import StandardScaler

GROUP_COLUMN = 'physician'

# Optional second grouping factor: missions of the same referring hospital share
# its handover practice.
INSTITUTION_COLUMN = 'referring_institution'

# MixedLM needs a constant group when random effects are specified as crossed
# variance components rather than a single nesting factor.
_CONSTANT_GROUP = '_all'

# Wald inference on the posterior mean / SD of the fixed effects.
CI_Z = 1.96

P_VALUE_DECIMALS = 3
SMALLEST_REPORTED_P = 0.001


class Scaling(str, Enum):
    """Whether predictors enter on their natural scale or standardized."""

    RAW = 'raw'
    NORMALIZED = 'normalized'


def _format_p(p_value: float) -> str:
    if p_value < SMALLEST_REPORTED_P:
        return f'<{SMALLEST_REPORTED_P}'

    return f'{p_value:.{P_VALUE_DECIMALS}f}'


def _as_list(group_columns: str | list[str]) -> list[str]:
    return [group_columns] if isinstance(group_columns, str) else list(group_columns)


def _variance_components(group_columns: list[str]) -> dict:
    return {f'{column}_re': f'0 + C({column})' for column in group_columns}


def _scaled(df: pd.DataFrame, predictors: list[str], scaling: Scaling) -> pd.DataFrame:
    if scaling is Scaling.RAW:
        return df

    scaled = df.copy()
    scaled[predictors] = StandardScaler().fit_transform(scaled[predictors])

    return scaled


# Tried in order; a variance component pinned at zero often stalls the default.
_OPTIMISERS = ('lbfgs', 'bfgs', 'cg')


def _fit_with_fallback(model, label: str):
    """Fit with REML, trying other optimisers before accepting non-convergence.

    A variance component at the zero boundary legitimately reports
    `converged=False`, so this warns rather than raising -- but it never returns
    silently, and `converged` is carried into the grouping summary.
    """

    result = None
    for optimiser in _OPTIMISERS:
        result = model.fit(reml=True, method=optimiser)
        if result.converged:
            return result

    print(f'  WARNING [{label}]: MixedLM did not converge under any of '
          f'{", ".join(_OPTIMISERS)}; a variance component is likely at zero. '
          f'Fixed effects are usable, the variance components are not.')

    return result


def fit_mixed_linear(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    scaling: Scaling = Scaling.RAW,
    group_columns: str | list[str] = GROUP_COLUMN,
    label: str = '',
) -> tuple[pd.DataFrame, dict]:
    """Linear regression with a random intercept per grouping factor (REML)."""

    group_columns = _as_list(group_columns)
    model_df = _scaled(df, predictors, scaling)

    if len(group_columns) == 1:
        design = sm.add_constant(model_df[predictors])
        result = _fit_with_fallback(
            sm.MixedLM(model_df[outcome], design, groups=model_df[group_columns[0]]),
            label or outcome,
        )
        variances = [float(result.cov_re.iloc[0, 0])]
    else:
        model_df = model_df.copy()
        model_df[_CONSTANT_GROUP] = 1
        formula = f'{outcome} ~ ' + ' + '.join(predictors)
        result = _fit_with_fallback(
            sm.MixedLM.from_formula(
                formula,
                groups=_CONSTANT_GROUP,
                vc_formula=_variance_components(group_columns),
                data=model_df,
            ),
            label or outcome,
        )
        variances = [float(v) for v in np.atleast_1d(result.vcomp)]

    confidence = result.conf_int()
    table = pd.DataFrame({
        'Variable': predictors,
        'Coefficient': result.params[predictors].values,
        'SE': result.bse[predictors].values,
        'CI_lower': confidence.loc[predictors, 0].values,
        'CI_upper': confidence.loc[predictors, 1].values,
        'P_value': result.pvalues[predictors].values,
    })
    table['Estimate_CI'] = table.apply(
        lambda row: f"{row['Coefficient']:.3f} ({row['CI_lower']:.3f} to {row['CI_upper']:.3f})",
        axis=1,
    )
    table['P_formatted'] = table['P_value'].apply(_format_p)

    residual_variance = float(result.scale)
    total_variance = sum(variances) + residual_variance

    grouping = {
        'fit_method': 'REML',
        'converged': bool(result.converged),
        'n_observations': len(model_df),
        'residual_variance': residual_variance,
    }
    for column, variance in zip(group_columns, variances):
        grouping[f'{column}: n_groups'] = model_df[column].nunique()
        grouping[f'{column}: random_intercept_variance'] = variance
        grouping[f'{column}: icc'] = variance / total_variance

    return table, grouping


def describe_grouping(grouping: dict, label: str) -> None:
    print(f'\n{label}')
    print('=' * 70)
    for key, value in grouping.items():
        formatted = f'{value:.4f}' if isinstance(value, float) else value
        print(f'  {key}: {formatted}')


def fit_gee_logit(
    df: pd.DataFrame,
    outcome: str,
    predictors: list[str],
    scaling: Scaling = Scaling.RAW,
    group_column: str = GROUP_COLUMN,
    label: str = '',
) -> tuple[pd.DataFrame, dict]:
    """Population-averaged odds ratios, clustered on one grouping factor.

    Companion to the linear probability model: GEE handles the binary outcome on
    its natural scale and yields the odds ratios the literature reports, at the
    cost of a marginal rather than a subject-specific interpretation.
    """

    model_df = _scaled(df, predictors, scaling)
    design = sm.add_constant(model_df[predictors])

    result = GEE(
        model_df[outcome], design, groups=model_df[group_column],
        family=Binomial(), cov_struct=Exchangeable(),
    ).fit()

    confidence = result.conf_int()
    table = pd.DataFrame({
        'Variable': predictors,
        'Coefficient': result.params[predictors].values,
        'SE': result.bse[predictors].values,
        'P_value': result.pvalues[predictors].values,
        'OR': np.exp(result.params[predictors].values),
        'CI_lower': np.exp(confidence.loc[predictors, 0].values),
        'CI_upper': np.exp(confidence.loc[predictors, 1].values),
    })
    table['Estimate_CI'] = table.apply(
        lambda row: f"{row['OR']:.2f} ({row['CI_lower']:.2f}-{row['CI_upper']:.2f})", axis=1
    )
    table['P_formatted'] = table['P_value'].apply(_format_p)

    grouping = {
        'fit_method': 'GEE (exchangeable)',
        'n_observations': len(model_df),
        f'{group_column}: n_groups': model_df[group_column].nunique(),
        f'{group_column}: within-group correlation': float(result.cov_struct.dep_params),
    }

    return table, grouping
