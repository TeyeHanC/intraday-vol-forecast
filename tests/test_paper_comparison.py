import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from plot_paper_comparison import comparison_data


def test_monthly_differences_use_fixed_comparator_and_pooled_summary():
    summary, folds = [], []
    for h in (5, 15, 30):
        for m, p, r in [('xgb','pooled_ids',.55), ('lasso','per_asset',.50), ('ridge','pooled_ids',.49)]:
            summary.append(dict(H=h,model=m,pipeline=p,r2_oos=r))
            monthly = [.6,.4,.5,.8] if m == 'xgb' else ([.5]*4 if m == 'lasso' else [.7,.3,.3,.3])
            for i,v in enumerate(monthly, 1):
                folds.append(dict(H=h,fold=f'fold{i}',model=m,pipeline=p,r2_oos=v))
    for row in comparison_data(pd.DataFrame(summary), pd.DataFrame(folds)):
        assert row['linear_model'] == 'lasso'
        np.testing.assert_allclose(row['monthly_pp'], [10,-10,0,30], atol=1e-12)
        np.testing.assert_allclose(row['aggregate_pp'], 5)
        assert not np.isclose(row['aggregate_pp'], np.mean(row['monthly_pp']))


def test_relative_mse_matches_direct_squared_error_not_rmse():
    from plot_paper_comparison import relative_mse_data
    rows = []
    for h in (5, 15, 30):
        for model, mse in [('ridge', 4.), ('lasso', 4.2), ('xgb', 3.8)]:
            rows.append(dict(H=h, model=model, pipeline='pooled_ids', n=100,
                             base_rmse=3., r2_oos=1-mse/9))
    result = relative_mse_data(pd.DataFrame(rows))
    for h in (5, 15, 30):
        np.testing.assert_allclose([result[h]['lasso'], result[h]['xgb']], [-5, 5])
