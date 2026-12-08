"""Regenerate paper comparison from archived validation tables, without fitting."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
def main():
    d = pd.read_csv(ROOT/'reports/results/tables/e1_summary.csv')
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    colors = dict(ridge='#377eb8', lasso='#d97823', xgb='#148878')
    for model, offset in zip(colors, [-.15, 0, .15]):
        s=d[(d.model==model)&(d.pipeline=='pooled_ids')].sort_values('H')
        x=np.arange(3)+offset
        axes[0].scatter(x,1-s.r2_oos,label=model,color=colors[model],s=55)
        for xx, yy in zip(x,1-s.r2_oos): axes[0].annotate(f'{yy:.4f}',(xx,yy),xytext=(0,8 if model!='lasso' else -15),textcoords='offset points',ha='center',fontsize=8)
    axes[0].set_yscale('log'); axes[0].axhline(1,color='gray',ls='--',label='historical baseline')
    axes[0].set_ylabel('Squared-error ratio (log axis; lower is better)')
    axes[0].set_title('(a) Pooled models with identifiers: SSE(model) / SSE(baseline)')
    axes[0].set_xticks(range(3),['5 min','15 min','30 min']); axes[0].legend(ncol=4,fontsize=9)
    for i,h in enumerate([5,15,30]):
        sub=d[d.H==h]; best=sub[sub.model.isin(['ridge','lasso'])].sort_values('r2_oos').iloc[-1]
        xgb=sub[(sub.model=='xgb')&(sub.pipeline=='pooled_ids')].iloc[0]
        delta=xgb.r2_oos-best.r2_oos
        axes[1].scatter(i,delta,color=colors['xgb'],s=65)
        axes[1].annotate(f'{delta:+.5f}\nvs {best.model}, {best.pipeline}',(i,delta),xytext=(0,10),textcoords='offset points',ha='center',fontsize=9)
    axes[1].axhline(0,color='gray',ls='--'); axes[1].set_ylim(-.001,.012)
    axes[1].set_xlim(-.5,2.5); axes[1].set_xticks(range(3),['5 min','15 min','30 min'])
    axes[1].set_ylabel('Difference in benchmark-relative R²')
    axes[1].set_title('(b) XGBoost with identifiers minus the best linear configuration')
    for ax in axes: ax.grid(axis='y',alpha=.2)
    dest=ROOT/'reports/overleaf/figures'; dest.mkdir(parents=True,exist_ok=True)
    fig.savefig(dest/'benchmark.pdf', metadata={'CreationDate': None, 'ModDate': None}); fig.savefig(dest/'benchmark.png',dpi=180); plt.close(fig)
    # These are explicitly archived sweep results, not current refits.
    import make_tables as mt
    mt.FIGS = dest
    mt.style()
    mt.fig_sweeps(archived=True)
    import shutil
    shutil.copy2(dest/'fig8_regularization.png', dest/'s08.png')
    shutil.copy2(dest/'fig9_xgboost_sweeps.png', dest/'s09.png')
    (dest/'fig8_regularization.png').unlink()
    (dest/'fig9_xgboost_sweeps.png').unlink()
if __name__=='__main__': main()
