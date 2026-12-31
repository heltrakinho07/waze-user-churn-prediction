"""Independent, AI-assisted Waze churn analysis using the learner's synthetic sample.

Run: python src/churn_analysis.py data/waze_dataset.csv
No individual-level rows or raw dataset are exported.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, confusion_matrix, precision_recall_curve,
    classification_report, RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay,
    brier_score_loss)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.calibration import CalibrationDisplay

SEED = 42
NUMERIC = ['driving_days','activity_days','n_days_after_onboarding','driven_km_drives',
           'duration_minutes_drives','sessions','drives','total_sessions',
           'total_navigations_fav1','total_navigations_fav2','km_per_driving_day']
LOG_COLUMNS = ['driven_km_drives','duration_minutes_drives','sessions','drives',
               'total_sessions','total_navigations_fav1','total_navigations_fav2','km_per_driving_day']

def inspect_data(raw):
    if not raw['ID'].is_unique:
        raise ValueError('Repeated user IDs must be resolved before splitting.')
    labeled = raw.dropna(subset=['label']).copy()
    if not set(labeled['label'].unique()) == {'retained','churned'}:
        raise ValueError('Expected retained and churned labels.')
    return labeled, {
        'source_rows': len(raw), 'source_columns': raw.shape[1],
        'missing_target': int(raw['label'].isna().sum()), 'duplicate_rows': int(raw.duplicated().sum()),
        'unique_user_ids': int(raw.ID.nunique()), 'labeled_rows': len(labeled),
        'class_counts': labeled.label.value_counts().to_dict(),
        'churn_rate': float(labeled.label.eq('churned').mean()),
        'zero_driving_days_positive_distance': int(((labeled.driving_days==0)&(labeled.driven_km_drives>0)).sum()),
        'missing_label_device_counts':raw.loc[raw.label.isna(),'device'].value_counts().to_dict(),
        'mean_by_label': labeled.groupby('label')[['driving_days','activity_days','driven_km_drives','duration_minutes_drives','sessions']].mean().to_dict(),
    }

def engineer(data):
    X = data.drop(columns=['label','ID']).copy()
    # Undefined ratio on zero driving days is treated as missing (training-only median).
    X['km_per_driving_day'] = X['driven_km_drives'] / X['driving_days'].replace(0,np.nan)
    for col in LOG_COLUMNS:
        if (X[col].dropna()<0).any():
            raise ValueError(f'Negative count/distance in {col}')
        X[col] = np.log1p(X[col])
    return X

def select_features(train):
    # Priority is specified a priori; correlation and VIF calculations use training only.
    correlation = train[NUMERIC].corr()
    keep=[]; removed={}
    for feature in NUMERIC:
        related=[k for k in keep if abs(correlation.loc[feature,k])>=.85]
        if related: removed[feature]=max(related,key=lambda k:abs(correlation.loc[feature,k]))
        else: keep.append(feature)
    return keep, removed, correlation

def vif_table(X, columns):
    z = X[columns].fillna(X[columns].median())
    results={}
    for col in columns:
        others = z.drop(columns=col)
        r2=LinearRegression().fit(others,z[col]).score(others,z[col])
        results[col] = float(1 / max(1-r2,1e-12))
    return results

def model_for(cols, weight):
    preprocess=ColumnTransformer([
        ('numeric',Pipeline([('impute', SimpleImputer(strategy='median')),('scale',StandardScaler())]),cols),
        ('device',OneHotEncoder(drop='first',handle_unknown='ignore'),['device'])
    ])
    return Pipeline([('preprocess',preprocess),
                     ('logistic',LogisticRegression(max_iter=2000,class_weight=weight,random_state=SEED))])

def scores(y,p,threshold):
    pred=(p>=threshold).astype(int)
    return {'threshold':float(threshold),'accuracy':float(accuracy_score(y,pred)),
        'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
        'precision':float(precision_score(y,pred,zero_division=0)),
        'recall':float(recall_score(y,pred,zero_division=0)),
        'f1':float(f1_score(y,pred,zero_division=0)),
        'roc_auc':float(roc_auc_score(y,p)),'average_precision':float(average_precision_score(y,p)),
        'brier':float(brier_score_loss(y,p)),
        'confusion_matrix':confusion_matrix(y,pred,labels=[0,1]).tolist()}

def best_f1_threshold(y,p):
    precision,recall,thresholds=precision_recall_curve(y,p)
    f=2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1],1e-12)
    k=int(np.argmax(f))
    return float(thresholds[k]),float(f[k])

def logit_bins(X,y,features):
    """Exploratory univariate binned observed logits; not a formal adjusted assumption test."""
    checks={}
    for f in features:
        bins=pd.qcut(X[f],q=10,duplicates='drop')
        vals=pd.DataFrame({'feature':X[f],'y':y,'bin':bins}).groupby('bin',observed=True).agg(n=('y','size'),events=('y','sum'),mean=('feature','mean'))
        logit=np.log((vals.events+.5)/(vals.n-vals.events+.5))
        checks[f]={'bin_count':len(vals),'linear_trend_r2':float(LinearRegression().fit(vals[['mean']],logit).score(vals[['mean']],logit)) if len(vals)>1 else None}
    return checks

def analyze(csv_path):
    raw=pd.read_csv(csv_path)
    labeled,audit=inspect_data(raw)
    X=engineer(labeled)
    y=labeled.label.eq('churned').astype(int)
    X_dev,X_test,y_dev,y_test=train_test_split(X,y,test_size=.20,random_state=SEED,stratify=y)
    X_train,X_val,y_train,y_val=train_test_split(X_dev,y_dev,test_size=.20,random_state=SEED,stratify=y_dev)
    cols,removed,corr=select_features(X_train)
    vif=vif_table(X_train,cols)
    checks=logit_bins(X_train,y_train,cols)
    candidates={}
    for name,weight in [('unweighted',None),('balanced','balanced')]:
        model=model_for(cols,weight).fit(X_train,y_train)
        val=model.predict_proba(X_val)[:,1]
        thresh,f1=best_f1_threshold(y_val,val)
        candidates[name]={'model':model,'val_default':scores(y_val,val,.5),
                          'val_tuned':scores(y_val,val,thresh),'threshold':thresh,'f1':f1}
    # Select using the validation set only. Keep holdout untouched until selection.
    winner=max(candidates,key=lambda k:candidates[k]['f1'])
    chosen=candidates[winner]
    model=chosen['model']
    prob=model.predict_proba(X_test)[:,1]
    coef_names=model.named_steps['preprocess'].get_feature_names_out()
    coefs=model.named_steps['logistic'].coef_[0]
    odds=pd.DataFrame({'feature':[str(n).split('__',1)[-1] for n in coef_names],
                       'log_odds':coefs,'odds_ratio':np.exp(coefs)}).sort_values('log_odds',key=abs,ascending=False)
    default_unweighted=candidates['unweighted']['model'].predict_proba(X_test)[:,1]
    summaries={
        'audit':audit,'splits':{'training':len(y_train),'validation':len(y_val),'test':len(y_test),
        'training_churn':int(y_train.sum()),'validation_churn':int(y_val.sum()),'test_churn':int(y_test.sum())},
        'feature_selection':{'numeric_features':cols,'dropped_for_correlation':removed,'vif':vif,
        'logit_bin_diagnostics':checks,'categorical_features':['device']},
        'validation':{k:{'default':v['val_default'],'tuned':v['val_tuned']} for k,v in candidates.items()},
        'selected_model':winner,'test':scores(y_test,prob,chosen['threshold']),
        'test_default_unweighted':scores(y_test,default_unweighted,.5),
        'majority_baseline':{'accuracy':float(1-y_test.mean()),'balanced_accuracy':.5,'churn_recall':0.0},
        'coefficients':odds.to_dict(orient='records'),
        'limitations':['Synthetic course data; no actual Waze operational validation.',
        'Monthly feature window overlaps the monthly target; this is an association/classification study, not a prospective next-month prediction.',
        'Unique user IDs are available but repeated-person/household dependence and temporal drift cannot be assessed.',
        'Threshold optimized for validation F1; actual intervention costs and value are unknown.',
        'If weighted, probabilities may be miscalibrated; calibration must be evaluated on representative data.',
        'Coefficients are descriptive adjusted associations, not causal or statistically significant claims.']
    }
    return summaries, {'y_test':y_test,'prob':prob,'corr':corr,'odds':odds,'labeled':labeled}

def plot_results(summary, artifacts, out_dir):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/name,format='svg',bbox_inches='tight');plt.close(fig)
    colors=['#305B77','#D37627']
    counts=summary['audit']['class_counts']
    fig,ax=plt.subplots(figsize=(6.5,3.5))
    bars=ax.bar(['Retained','Churned'],[counts['retained'],counts['churned']],color=colors)
    for bar in bars:ax.text(bar.get_x()+bar.get_width()/2,bar.get_height(),f'{bar.get_height():,.0f}',ha='center',va='bottom')
    ax.set_title('Labeled sample: outcome distribution');ax.set_ylabel('Users');save(fig,'class_distribution.svg')
    fig,ax=plt.subplots(figsize=(5.6,4.6))
    ConfusionMatrixDisplay(np.array(summary['test']['confusion_matrix']),display_labels=['Retained','Churned']).plot(ax=ax,cmap='Blues',colorbar=False,values_format='d')
    ax.set_title(f"Test confusion matrix (threshold {summary['test']['threshold']:.3f})");save(fig,'confusion_matrix.svg')
    fig,axs=plt.subplots(1,2,figsize=(10,4.2))
    y=artifacts['y_test'];p=artifacts['prob']
    RocCurveDisplay.from_predictions(y,p,ax=axs[0],name='Logistic regression')
    axs[0].plot([0,1],[0,1],'--',color='#999999');axs[0].set_title('ROC curve')
    PrecisionRecallDisplay.from_predictions(y,p,ax=axs[1],name='Logistic regression')
    axs[1].axhline(y.mean(),linestyle='--',color='#999999',label='Prevalence');axs[1].legend(fontsize=8);axs[1].set_title('Precision–recall curve')
    save(fig,'model_curves.svg')
    fig,ax=plt.subplots(figsize=(7,4.8))
    odds=artifacts['odds'].sort_values('log_odds')
    ax.barh(odds.feature,odds.log_odds,color=np.where(odds.log_odds>0,colors[1],colors[0]))
    ax.axvline(0,color='#888888',lw=1);ax.set_xlabel('Adjusted log-odds coefficient (standardized numeric features)');ax.set_title('Associations with churn');save(fig,'coefficients.svg')
    fig,ax=plt.subplots(figsize=(5.5,4.5))
    CalibrationDisplay.from_predictions(y,p,n_bins=8,strategy='quantile',ax=ax,name='Model')
    ax.set_title('Holdout calibration');save(fig,'calibration.svg')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv',nargs='?',default='data/waze_dataset.csv')
    parser.add_argument('--results',default='results/summary.json')
    parser.add_argument('--figures',default='visualizations')
    args=parser.parse_args()
    summary,artifacts=analyze(args.csv)
    out=Path(args.results);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    plot_results(summary,artifacts,args.figures)
    print(json.dumps({'audit':summary['audit'],'splits':summary['splits'],'selected_model':summary['selected_model'],'feature_selection':summary['feature_selection'],'test':summary['test'],'test_default_unweighted':summary['test_default_unweighted'],'baseline':summary['majority_baseline'],'coefficients':summary['coefficients']},indent=2))

if __name__=='__main__':
    main()
