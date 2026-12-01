"""UR3 CobotOps — reproducible, cycle-grouped fault monitoring research pipeline.

Dataset: UCI Machine Learning Repository 963, https://doi.org/10.24432/C5J891
Run in Google Colab using the supplied notebook, or:
  pip install ucimlrepo pandas numpy scipy scikit-learn matplotlib joblib openpyxl requests
  python UR3_Cobot_Fault_Detection.py
  python UR3_Cobot_Fault_Detection.py --input /path/to/dataset_02052023.xlsx
A demo-only synthetic smoke test may be performed separately; research outputs MUST use UCI data.
"""

# === 1. Imports and experiment configuration ===
import os
import io
import re
import json
import time
import zipfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import joblib

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, average_precision_score, roc_auc_score, confusion_matrix,
    precision_recall_curve, roc_curve, brier_score_loss
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
OUTPUT_NAME = 'UR3_Cobot_Fault_Results'
TARGETS = {'Protective_Stop': 'Robot_ProtectiveStop', 'Grip_Loss': 'grip_lost'}
COSTS = {'Protective_Stop': (8, 1), 'Grip_Loss': (5, 1)}  # (cost of FN, cost of FP), hypothetical
FIG_DPI = 210
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 12, 'figure.dpi': 110,
                     'axes.grid': True, 'grid.alpha': 0.2, 'savefig.bbox': 'tight'})


def note(msg):
    print(f'[UR3] {msg}', flush=True)


def serial_json(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'Cannot serialize {type(value)}')


def save_table(df, out, name):
    path = out / 'tables' / name
    df.to_csv(path, index=False)
    return path


def save_figure(out, name):
    path = out / 'figures' / name
    plt.savefig(path, dpi=FIG_DPI)
    plt.close()
    return path


# === 2. Load the original UCI dataset (with clear fallback) ===
def _read_local_file(path):
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(str(path))
    note(f'Reading local dataset: {path}')
    if path.suffix.lower() in ['.xlsx', '.xls']:
        return pd.read_excel(path)
    if path.suffix.lower() == '.csv':
        return pd.read_csv(path)
    if path.suffix.lower() == '.zip':
        with zipfile.ZipFile(path) as z:
            options = [n for n in z.namelist() if n.lower().endswith(('.xlsx','.csv'))]
            if not options:
                raise ValueError(f'No Excel/CSV in {path}')
            best = next((n for n in options if 'dataset_02052023' in n.lower()), options[0])
            with z.open(best) as f:
                return pd.read_excel(f) if best.lower().endswith('.xlsx') else pd.read_csv(f)
    raise ValueError('Dataset must be .xlsx, .csv, or a ZIP containing such a file')


def load_dataset(input_path=None):
    """Prefer the official UCI API; fallback to official download or local uploaded file."""
    if input_path:
        return _read_local_file(input_path), f'Local original dataset: {input_path}'
    local_options = [Path('dataset_02052023.xlsx'), Path('/content/dataset_02052023.xlsx'),
                     Path('ur3_cobotops.zip'), Path('/content/ur3_cobotops.zip')]
    try:
        from ucimlrepo import fetch_ucirepo
        data = fetch_ucirepo(id=963)
        x = data.data.features
        y = data.data.targets
        if x is None or y is None or len(x) != len(y):
            raise ValueError('API did not return matching features and target rows')
        frame = pd.concat([x.reset_index(drop=True), y.reset_index(drop=True)], axis=1)
        frame = frame.loc[:, ~frame.columns.duplicated()]
        note(f'Downloaded {len(frame):,} original observations using UCI API')
        return frame, 'UCI Machine Learning Repository, id=963, via ucimlrepo'
    except Exception as exc:
        note(f'UCI API download unavailable ({type(exc).__name__}: {str(exc)[:120]}). Trying official ZIP.')
    try:
        import requests
        urls = ['https://archive.ics.uci.edu/static/public/963/ur3+cobotops.zip',
                'https://archive.ics.uci.edu/static/public/963/ur3%2Bcobotops.zip']
        for url in urls:
            resp = requests.get(url, timeout=35)
            if resp.ok and resp.content[:2] == b'PK':
                with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
                    names = [n for n in z.namelist() if n.lower().endswith('.xlsx')]
                    if not names:
                        continue
                    fname = next((n for n in names if 'dataset_02052023' in n), names[0])
                    with z.open(fname) as f:
                        df = pd.read_excel(f)
                    note(f'Downloaded {len(df):,} rows from UCI archive')
                    return df, f'UCI direct archive: {url}'
    except Exception as exc:
        note(f'Direct download unavailable ({type(exc).__name__}: {str(exc)[:120]}).')
    for p in local_options:
        if p.exists():
            return _read_local_file(p), f'Local UCI file: {p}'
    raise RuntimeError('Unable to access UCI dataset 963. Visit https://archive.ics.uci.edu/dataset/963/ur3+cobotops, '
                       'download dataset_02052023.xlsx, upload to Colab, and rerun, or pass input_path.')


# === 3. Schema audit, cleaning and leakage-safe predictors ===
def _canonical(s):
    return re.sub('[^a-z0-9]', '', str(s).strip().lower())


def parse_flag(s):
    def to_binary(x):
        if pd.isna(x):
            return np.nan
        v = str(x).strip().lower()
        if v in ('1','1.0','true','yes','y','fault','failure'):
            return 1.0
        if v in ('0','0.0','false','no','n','healthy','normal'):
            return 0.0
        return np.nan
    return s.map(to_binary)


def audit_and_prepare(frame, out, source):
    frame = frame.copy().reset_index(drop=True)
    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.columns.duplicated().any():
        raise ValueError('Duplicated column names found in input data')
    lookup = {_canonical(c): c for c in frame.columns}
    required = ['Robot_ProtectiveStop', 'grip_lost', 'cycle']
    missing = [x for x in required if _canonical(x) not in lookup]
    if missing:
        raise ValueError(f'Missing essential UCI columns: {missing}; received: {frame.columns.tolist()}')
    actual_targets = {k:lookup[_canonical(v)] for k,v in TARGETS.items()}
    cyc = lookup['cycle']
    # Use exactly 19 sensor measurements. Exclude cycle, labels, timestamps and derived fault flags.
    current_cols = [lookup[f'currentj{i}'] for i in range(6)]
    temp_cols = [lookup['temperaturet0'] if 'temperaturet0' in lookup else lookup['temperaturej0']]
    temp_cols += [lookup[f'temperaturej{i}'] for i in range(1, 6)]
    speed_cols = [lookup[f'speedj{i}'] for i in range(6)]
    tool_col = lookup['toolcurrent']
    sensor_cols = current_cols + temp_cols + speed_cols + [tool_col]
    if len(set(sensor_cols)) != 19:
        raise ValueError('Expected 19 unique numeric sensor features')
    original_size = len(frame)
    ycols = []
    for task, col in actual_targets.items():
        name = 'y_'+task
        frame[name] = parse_flag(frame[col])
        ycols.append(name)
    bad_labels = frame[ycols].isna().any(axis=1)
    dropped = int(bad_labels.sum())
    # Never impute fault labels: omit only rows whose actual event status is unknown.
    frame = frame.loc[~bad_labels].copy()
    frame['_rowid'] = frame.index
    for col in sensor_cols:
        frame[col] = pd.to_numeric(frame[col], errors='coerce')
    frame['_group'] = frame[cyc].where(frame[cyc].notna(), '').astype(str).str.strip()
    frame = frame[frame['_group'].notna() & frame['_group'].ne('')].copy()
    group_n = frame['_group'].nunique()
    for task in TARGETS:
        if frame['y_'+task].nunique() != 2:
            raise ValueError(f'Fault label {task} has only one class, cannot train a detector')
    frame['y_any_fault'] = frame[ycols].max(axis=1).astype(int)
    note(f'Valid records: {len(frame):,}; unique operation-cycle groups: {group_n}; unknown-label rows omitted: {dropped}')
    note('Excluded from model inputs: both event flags, operation cycle ID and record order')
    group_map = {'Joint currents':current_cols,'Joint temperatures':temp_cols,
                 'Joint speeds':speed_cols,'Gripper current':[tool_col]}
    overview = [{'Item':'Original rows', 'Value': original_size},
                {'Item':'Valid labeled rows', 'Value':len(frame)},
                {'Item':'Dropped missing target rows','Value':dropped},
                {'Item':'Unique operation cycles','Value':group_n},
                {'Item':'Model sensor features','Value':len(sensor_cols)},
                {'Item':'Missing sensor cells','Value':int(frame[sensor_cols].isna().sum().sum())},
                {'Item':'Duplicate raw feature-and-target rows','Value':int(frame[sensor_cols+ycols].duplicated().sum())},
                {'Item':'Protective-stop positives','Value':int(frame[ycols[0]].sum())},
                {'Item':'Grip-loss positives','Value':int(frame[ycols[1]].sum())},
                {'Item':'Any-fault positives','Value':int(frame['y_any_fault'].sum())}]
    save_table(pd.DataFrame(overview),out,'Table_1_Dataset_Audit.csv')
    feat_table = pd.DataFrame({'feature':sensor_cols, 'sensor_group':[g for g,cl in group_map.items() for _ in cl],
                               'missing_n':[int(frame[c].isna().sum()) for c in sensor_cols],
                               'observed_min':[frame[c].min() for c in sensor_cols],
                               'observed_max':[frame[c].max() for c in sensor_cols]})
    save_table(feat_table,out,'Table_2_Feature_Summary.csv')
    with open(out/'DATASET_SOURCE.txt','w',encoding='utf-8') as f:
        f.write(f'Original source: {source}\nUCI DOI: https://doi.org/10.24432/C5J891\n'
                'Licensed CC BY 4.0. Source authors: Tyrovolas, Aliev, Antonelli, and Stylios (2024).\n'
                'Note: protective stops and grip losses are recorded labels, not future failure forecasts.\n'
                'Do not interpret retrospective detection as independent safety certification.\n')
    return frame, sensor_cols, group_map


def draw_class_distribution(frame, out):
    cats = ['Protective stop','Grip loss','Any fault']
    counts = [frame['y_Protective_Stop'].sum(), frame['y_Grip_Loss'].sum(), frame['y_any_fault'].sum()]
    fig,ax=plt.subplots(figsize=(7.0,4.2))
    ax.bar(cats, counts)
    for i,c in enumerate(counts):
        ax.text(i,c+max(counts)*.015, str(int(c)),ha='center',fontsize=9)
    ax.set_title('Recorded operational event counts')
    ax.set_ylabel('Records with event label = 1')
    ax.set_ylim(0,max(counts)*1.15)
    save_figure(out,'Figure_1_Fault_Label_Distribution.png')


# === 4. Cycle-grouped training / validation / test allocation ===
def group_aware_split(frame):
    """Split by cycle; choose a deterministic seed based only on class coverage, not predictions."""
    grp = frame['_group'].to_numpy()
    y = frame[['y_Protective_Stop','y_Grip_Loss']].to_numpy().astype(int)
    # Groups are blocked from appearing in more than one partition.
    feasible = []
    for seed in range(SEED, SEED+100):
        outer = GroupShuffleSplit(n_splits=1,test_size=.20,random_state=seed)
        trval, te = next(outer.split(frame,frame['y_any_fault'],grp))
        inner = GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed+1000)
        a,b = next(inner.split(frame.iloc[trval],groups=grp[trval]))
        tr,va=trval[a],trval[b]
        counts = np.array([[[int(y[split,j].sum()),int(len(split)-y[split,j].sum())] for j in range(2)]
                            for split in [tr,va,te]])
        if (counts[:,:,0] < np.array([12,3,3])[:,None]).any():
            continue
        if (counts[:,:,1] < np.array([12,3,3])[:,None]).any():
            continue
        ratios = np.array([len(tr),len(va),len(te)])/len(frame)
        rates = np.array([[y[split,j].mean() for j in range(2)] for split in [tr,va,te]])
        target_rate=y.mean(axis=0)
        score=float(np.abs(ratios-np.array([.6,.2,.2])).sum()+
                    (np.abs(rates-target_rate)/np.maximum(target_rate,.01)).mean()*.15)
        feasible.append((score,seed,tr,va,te))
        if len(feasible)>=20:
            break
    if not feasible:
        raise RuntimeError('Unable to form 3 group-disjoint partitions with both fault classes represented. '
                           'Inspect the cycle distribution and consider an explicitly reported alternate grouped evaluation.')
    score,seed,tr,va,te=min(feasible,key=lambda x:x[0])
    assert not (set(grp[tr])&set(grp[va]) or set(grp[tr])&set(grp[te]) or set(grp[va])&set(grp[te]))
    note(f'Group-disjoint split: train={len(tr)}, validation={len(va)}, test={len(te)}; seed={seed}')
    note('Split seed selected only to preserve group separation and fault-class coverage.')
    return {'train':tr,'validation':va,'test':te},seed


def report_splits(frame, split, out):
    rows=[]
    for name,idx in split.items():
        for task in TARGETS:
            y=frame.iloc[idx]['y_'+task]
            rows.append({'partition':name,'task':task,'records':len(idx),
                         'unique_cycles':frame.iloc[idx]['_group'].nunique(),
                         'positives':int(y.sum()),'negatives':int((1-y).sum()),
                         'positive_prevalence':float(y.mean())})
    save_table(pd.DataFrame(rows),out,'Table_3_Grouped_Split_Summary.csv')
    assigned=[]
    for name,idx in split.items():
        for i in idx:
            row=frame.iloc[i]
            assigned.append({'original_row_index':int(row['_rowid']),'cycle_id':str(row['_group']),
                             'partition':name,'protective_stop':int(row['y_Protective_Stop']),
                             'grip_loss':int(row['y_Grip_Loss'])})
    save_table(pd.DataFrame(assigned),out,'Record_Group_Assignments.csv')


# === 5. Classification pipelines and evaluation helpers ===
def algorithms(seed=SEED):
    imp=SimpleImputer(strategy='median')
    return {
        'Prior-only baseline': Pipeline([('imputer',clone(imp)),('classifier',DummyClassifier(strategy='prior'))]),
        'Logistic regression': Pipeline([('imputer',clone(imp)),('scale',StandardScaler()),
                                         ('classifier',LogisticRegression(max_iter=1000,class_weight='balanced',random_state=seed))]),
        'Random forest': Pipeline([('imputer',clone(imp)),('classifier',RandomForestClassifier(
            n_estimators=160,min_samples_leaf=2,class_weight='balanced_subsample',n_jobs=-1,random_state=seed))]),
        'Extra trees': Pipeline([('imputer',clone(imp)),('classifier',ExtraTreesClassifier(
            n_estimators=180,min_samples_leaf=2,class_weight='balanced',n_jobs=-1,random_state=seed))]),
        'Histogram gradient boosting': Pipeline([('imputer',clone(imp)),('classifier',HistGradientBoostingClassifier(
            max_iter=110,max_leaf_nodes=15,learning_rate=.08,l2_regularization=1.0,class_weight='balanced',random_state=seed))])
    }


def prob_positive(model,x):
    probabilities=model.predict_proba(x)
    cls=list(model.classes_)
    return probabilities[:,cls.index(1)] if 1 in cls else np.zeros(len(x),dtype=float)


def metric_pack(y,p,threshold=.5):
    y=np.asarray(y,dtype=int)
    p=np.asarray(p,float)
    guess=(p>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,guess,labels=[0,1]).ravel()
    return {'accuracy':accuracy_score(y,guess),
            'balanced_accuracy':balanced_accuracy_score(y,guess),
            'precision':precision_score(y,guess,zero_division=0),
            'recall':recall_score(y,guess,zero_division=0),
            'f1':f1_score(y,guess,zero_division=0),
            'roc_auc':roc_auc_score(y,p) if len(np.unique(y))>1 else np.nan,
            'pr_auc_average_precision':average_precision_score(y,p) if y.sum()>0 else np.nan,
            'brier_score':brier_score_loss(y,p),
            'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp),
            'positive_predictions':int(guess.sum())}


def train_and_score(frame,split,features,out):
    all_model_rows=[]
    fitted={}
    selected={}
    y_saved={}
    for task in TARGETS:
        note(f'Training and validating models for {task}...')
        y=frame['y_'+task].to_numpy().astype(int)
        train,val,test=[split[s] for s in ('train','validation','test')]
        fitted[task]={}
        valid_scores={}
        for name,est in algorithms().items():
            estimator=clone(est)
            t0=time.perf_counter()
            estimator.fit(frame.iloc[train][features],y[train])
            elapsed=time.perf_counter()-t0
            fitted[task][name]=estimator
            for part,ix in [('validation',val),('test',test)]:
                start=time.perf_counter()
                p=prob_positive(estimator,frame.iloc[ix][features])
                infer_ms=1000*(time.perf_counter()-start)/len(ix)
                metrics=metric_pack(y[ix],p)
                all_model_rows.append({'task':task,'model':name,'partition':part,
                                       'training_seconds':elapsed,'inference_ms_per_row':infer_ms,**metrics})
                if part=='validation':
                    valid_scores[name]=metrics['pr_auc_average_precision']
        # Selection is based exclusively on validation PR-AUC.
        chosen=max(valid_scores,key=lambda k:valid_scores[k])
        selected[task]={'name':chosen,'model':fitted[task][chosen],
                        'validation_pr_auc':valid_scores[chosen]}
        note(f'Validation-selected {task}: {chosen} (validation AP={valid_scores[chosen]:.4f})')
        y_saved[task]=y
    comparisons=pd.DataFrame(all_model_rows)
    save_table(comparisons,out,'Table_4_All_Models_Validation_Test.csv')
    select_table = pd.DataFrame([{'task':k,'selected_model':v['name'],
                                  'selection_basis':'Validation PR-AUC',
                                  'validation_average_precision':v['validation_pr_auc']} for k,v in selected.items()])
    save_table(select_table,out,'Table_5_Model_Selection.csv')
    for task, chosen in selected.items():
        joblib.dump({'pipeline':chosen['model'],'features':features,'task':task},
                    out/'models'/f'Best_Model_{task}.joblib')
    return comparisons,selected,y_saved


def draw_model_comparison(comparisons,out):
    test=comparisons[comparisons.partition=='test']
    names=[x for x in test.model.unique() if x!='Prior-only baseline']
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),sharey=True)
    for ax,(task,sub) in zip(axes,test.groupby('task',sort=False)):
        sub=sub.set_index('model').loc[names]
        ax.barh(np.arange(len(names))-.18,sub['f1'].values,height=.35,label='F1')
        ax.barh(np.arange(len(names))+.18,sub['pr_auc_average_precision'].values,height=.35,label='PR-AUC')
        ax.set_yticks(range(len(names)),names)
        ax.set_xlim(0,1.05);ax.set_title(task.replace('_',' '))
        ax.set_xlabel('Independent test score')
        ax.invert_yaxis()
    axes[1].legend(loc='lower right')
    fig.tight_layout()
    save_figure(out,'Figure_2_Model_Comparison.png')


# === 6. ROC, PR curves, confusion matrices and held-out predictions ===
def draw_diagnostics(frame,split,features,selected,out):
    te=split['test']
    figure,axs=plt.subplots(2,2,figsize=(11,9.0))
    rows=[]
    pred_frame=frame.iloc[te][['_rowid','_group']].reset_index(drop=True).rename(
        columns={'_rowid':'original_row_index','_group':'operation_cycle'})
    for ti,(task,result) in enumerate(selected.items()):
        y=frame.iloc[te]['y_'+task].to_numpy().astype(int)
        p=prob_positive(result['model'],frame.iloc[te][features])
        pred_frame[f'actual_{task}']=y
        pred_frame[f'score_{task}']=p
        pred_frame[f'prediction_0p5_{task}']=(p>=0.5).astype(int)
        fpr,tpr,_=roc_curve(y,p)
        prec,rec,_=precision_recall_curve(y,p)
        axs[ti,0].plot(fpr,tpr,label=f'AUC={roc_auc_score(y,p):.3f}')
        axs[ti,0].plot([0,1],[0,1],'--',alpha=.35)
        axs[ti,0].set(title=f'{task}: ROC',xlabel='False-positive rate',ylabel='True-positive rate')
        axs[ti,0].legend()
        axs[ti,1].plot(rec,prec,label=f'AP={average_precision_score(y,p):.3f}')
        axs[ti,1].hlines(y.mean(),0,1,linestyles='dashed',colors='grey',label=f'Prevalence={y.mean():.3f}')
        axs[ti,1].set(title=f'{task}: precision–recall',xlabel='Recall',ylabel='Precision',ylim=(0,1.03),xlim=(0,1))
        axs[ti,1].legend()
        cm=confusion_matrix(y,(p>=.5).astype(int),labels=[0,1])
        rows.append({'task':task,'threshold':.5,'TN':int(cm[0,0]),'FP':int(cm[0,1]),
                     'FN':int(cm[1,0]),'TP':int(cm[1,1])})
        f,ax=plt.subplots(figsize=(4.6,4.2))
        ax.imshow(cm,cmap='Blues')
        for (r,c),val in np.ndenumerate(cm):
            ax.text(c,r,str(val),ha='center',va='center',fontsize=14)
        ax.set_xticks([0,1],['Normal','Fault']);ax.set_yticks([0,1],['Normal','Fault'])
        ax.set(xlabel='Predicted',ylabel='Recorded',title=f'{task} — independent test')
        save_figure(out,f'Figure_{3+ti}_Confusion_{task}.png')
    figure.tight_layout()
    save_figure(out,'Figure_5_ROC_and_PR_Curves.png')
    save_table(pd.DataFrame(rows),out,'Table_6_Test_Confusion_Matrices.csv')
    return pred_frame


# === 7. Validation-selected risk-weighted advisory warning thresholds ===
def threshold_search(frame,split,features,selected,out,pred_frame):
    rows=[];comparisons=[];thresholds={}
    te=split['test'];va=split['validation']
    for task,result in selected.items():
        fn_cost,fp_cost=COSTS[task]
        yv=frame.iloc[va]['y_'+task].to_numpy(int)
        pv=prob_positive(result['model'],frame.iloc[va][features])
        yt=frame.iloc[te]['y_'+task].to_numpy(int)
        pt=prob_positive(result['model'],frame.iloc[te][features])
        for t in np.round(np.linspace(.05,.95,19),2):
            m=metric_pack(yv,pv,t)
            rows.append({'task':task,'threshold':float(t),'hypothetical_fn_cost':fn_cost,
                         'hypothetical_fp_cost':fp_cost,
                         'validation_total_penalty':fn_cost*m['FN']+fp_cost*m['FP'],**m})
        part=[x for x in rows if x['task']==task]
        picked=min(part,key=lambda x:(x['validation_total_penalty'],-x['recall'],x['threshold']))
        t=float(picked['threshold']);thresholds[task]=t
        for threshold,label in [(0.5,'Default 0.50'),(t,'Validation-selected')]:
            mt=metric_pack(yt,pt,threshold)
            comparisons.append({'task':task,'rule':label,'threshold':threshold,
                                'hypothetical_fn_cost':fn_cost,'hypothetical_fp_cost':fp_cost,
                                'test_total_penalty':mt['FN']*fn_cost+mt['FP']*fp_cost,**mt})
        pred_frame[f'warning_{task}']=(pt>=t).astype(int)
        note(f'{task}: threshold selected from validation={t:.2f}; assumed cost FN:FP={fn_cost}:{fp_cost}')
    grid=pd.DataFrame(rows);comp=pd.DataFrame(comparisons)
    save_table(grid,out,'Table_7_Validation_Threshold_Search.csv')
    save_table(comp,out,'Table_8_Test_Warning_Comparison.csv')
    f,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,(task,sub) in zip(axes,grid.groupby('task',sort=False)):
        ax.plot(sub.threshold,sub.validation_total_penalty,marker='o',markersize=3)
        ax.axvline(thresholds[task],color='black',linestyle='--',label=f'Selected={thresholds[task]:.2f}')
        ax.set(title=task.replace('_',' '),xlabel='Warning score threshold',ylabel='Validation assumed penalty')
        ax.legend()
    f.tight_layout()
    save_figure(out,'Figure_6_Validation_Alert_Penalty.png')
    return thresholds,pred_frame


# === 8. Permutation-based feature importance on validation partition ===
def feature_importance(frame,split,features,selected,out,quick=False):
    records=[]
    val=split['validation']
    for task,result in selected.items():
        note(f'Computing validation permutation importance for {task}')
        r=permutation_importance(result['model'],frame.iloc[val][features],
                                 frame.iloc[val]['y_'+task].astype(int),
                                 scoring='average_precision',n_repeats=2 if quick else 4,
                                 random_state=SEED,n_jobs=1)
        table=pd.DataFrame({'feature':features,'mean_AP_decrease':r.importances_mean,
                            'std_AP_decrease':r.importances_std})
        table=table.sort_values('mean_AP_decrease',ascending=False)
        table.insert(0,'task',task)
        records.append(table)
        show=table.head(12).iloc[::-1]
        fig,ax=plt.subplots(figsize=(8,4.9))
        ax.barh(show.feature,show.mean_AP_decrease,xerr=show.std_AP_decrease)
        ax.set(xlabel='Decrease in validation average precision after feature shuffling',
               title=f'{task.replace("_"," ")}: permutation importance')
        save_figure(out,f'Figure_{7 if task=="Protective_Stop" else 8}_Importance_{task}.png')
    save_table(pd.concat(records,ignore_index=True),out,'Table_9_Feature_Importance.csv')


# === 9. Sensor-group ablation, selected without looking at the test set ===
def run_ablation(frame,split,features,group_map,selected,out):
    rows=[]
    tr,va,te=[split[s] for s in ('train','validation','test')]
    groups={'All 19 sensors':features,
            'Currents only':group_map['Joint currents'],
            'Temperatures only':group_map['Joint temperatures'],
            'Speeds only':group_map['Joint speeds'],
            'Currents + speeds':group_map['Joint currents']+group_map['Joint speeds'],
            'Currents + speeds + gripper':group_map['Joint currents']+group_map['Joint speeds']+group_map['Gripper current']}
    test_rows=[]
    for task,result in selected.items():
        y=frame['y_'+task].to_numpy().astype(int)
        candidates=[]
        for gname,cols in groups.items():
            mod=clone(result['model']).fit(frame.iloc[tr][cols],y[tr])
            p=prob_positive(mod,frame.iloc[va][cols]);m=metric_pack(y[va],p)
            rows.append({'task':task,'sensor_subset':gname,'n_sensor_features':len(cols),
                         'validation_pr_auc':m['pr_auc_average_precision'],'validation_f1':m['f1']})
            candidates.append((m['pr_auc_average_precision'],gname,cols,mod))
        # Report all-sensor model and validation-selected sensor-reduction result only.
        reduced=[x for x in candidates if x[1]!='All 19 sensors']
        best=max(reduced,key=lambda x:x[0])
        for tag,item in [('All 19 sensors',next(x for x in candidates if x[1]=='All 19 sensors')),
                         ('Best reduced subset by validation AP',best)]:
            _,name,cols,model=item
            m=metric_pack(y[te],prob_positive(model,frame.iloc[te][cols]))
            test_rows.append({'task':task,'evaluation':tag,'subset_name':name,
                              'n_sensor_features':len(cols),**m})
    ab=pd.DataFrame(rows);reduced_test=pd.DataFrame(test_rows)
    save_table(ab,out,'Table_10_Validation_Sensor_Ablation.csv')
    save_table(reduced_test,out,'Table_11_Selected_Sensor_Ablation_Test.csv')
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True)
    for ax,(task,sub) in zip(axes,ab.groupby('task',sort=False)):
        ax.barh(sub.sensor_subset,sub.validation_pr_auc)
        ax.invert_yaxis();ax.set_xlim(0,1.02)
        ax.set(xlabel='Validation average precision',title=task.replace('_',' '))
    fig.tight_layout()
    save_figure(out,'Figure_9_Sensor_Ablation.png')


# === 10. Perturbation robustness: synthetic noise and missing sensor packets ===
def run_robustness(frame,split,features,selected,thresholds,out,quick=False):
    tr,te=split['train'],split['test']
    x_clean=frame.iloc[te][features].copy()
    std=frame.iloc[tr][features].std().fillna(0).to_numpy()
    base=x_clean.to_numpy(dtype=float)
    rng=np.random.default_rng(SEED+500)
    iterations=2 if quick else 5
    rows=[]
    for task,entry in selected.items():
        target=frame.iloc[te]['y_'+task].to_numpy(int)
        for level in (0,.02,.05,.10):
            for rep in range(iterations):
                dirty=base.copy()
                if level:
                    dirty+=rng.normal(0,level*std,size=dirty.shape)
                testx=pd.DataFrame(dirty,columns=features,index=x_clean.index)
                p=prob_positive(entry['model'],testx)
                m=metric_pack(target,p,thresholds[task])
                rows.append({'task':task,'disturbance':'Gaussian noise','intensity':level,
                             'repeat':rep,'f1':m['f1'],'recall':m['recall'],
                             'false_alarms':m['FP'],'missed_faults':m['FN']})
        for frac in (.05,.15):
            for rep in range(iterations):
                dirty=base.copy()
                dirty[rng.random(dirty.shape)<frac]=np.nan
                testx=pd.DataFrame(dirty,columns=features,index=x_clean.index)
                p=prob_positive(entry['model'],testx)
                m=metric_pack(target,p,thresholds[task])
                rows.append({'task':task,'disturbance':'Missing features','intensity':frac,
                             'repeat':rep,'f1':m['f1'],'recall':m['recall'],
                             'false_alarms':m['FP'],'missed_faults':m['FN']})
    df=pd.DataFrame(rows)
    agg=df.groupby(['task','disturbance','intensity'],as_index=False).agg(
        f1_mean=('f1','mean'),f1_std=('f1','std'),recall_mean=('recall','mean'),
        FP_mean=('false_alarms','mean'),FN_mean=('missed_faults','mean'))
    save_table(df,out,'Robustness_Replicate_Level.csv')
    save_table(agg,out,'Table_12_Robustness_Summary.csv')
    fig,axes=plt.subplots(1,2,figsize=(10,4.3))
    for ax,(task,sub) in zip(axes,agg.groupby('task',sort=False)):
        for name,ss in sub.groupby('disturbance'):
            ax.plot(ss.intensity*100,ss.f1_mean,marker='o',label=name)
        ax.set(title=task.replace('_',' '),xlabel='Applied perturbation magnitude (%)',
               ylabel='F1 (selected warning threshold)',ylim=(0,1.03))
        ax.legend()
    fig.tight_layout()
    save_figure(out,'Figure_10_Sensor_Robustness.png')


# === 11. Group-bootstrap confidence intervals (uncertainty in cycle-level generalisation) ===
def bootstrap_group_ci(frame,split,features,selected,out,quick=False):
    te=split['test']
    groups=frame.iloc[te]['_group'].to_numpy()
    group_keys=np.unique(groups)
    idx_by_group={g:np.flatnonzero(groups==g) for g in group_keys}
    rng=np.random.default_rng(SEED+2026)
    boot_n=100 if quick else 400
    rows=[]
    for task,obj in selected.items():
        y=frame.iloc[te]['y_'+task].to_numpy(int)
        p=prob_positive(obj['model'],frame.iloc[te][features])
        for rep in range(boot_n):
            sampled=rng.choice(group_keys,size=len(group_keys),replace=True)
            idx=np.concatenate([idx_by_group[g] for g in sampled])
            if y[idx].sum()==0 or y[idx].sum()==len(idx):
                continue
            m=metric_pack(y[idx],p[idx],.5)
            rows.append({'task':task,'resample':rep,'f1':m['f1'],
                         'recall':m['recall'],'precision':m['precision'],
                         'pr_auc_average_precision':m['pr_auc_average_precision']})
    df=pd.DataFrame(rows)
    if df.empty:
        note('Bootstrap skipped (insufficient label variation among held-out cycle groups)')
        return
    save_table(df,out,'Group_Bootstrap_Replicates.csv')
    summary=[]
    for task,sub in df.groupby('task'):
        for metric in ('f1','recall','precision','pr_auc_average_precision'):
            summary.append({'task':task,'metric':metric,'group_bootstrap_replicates':len(sub),
                            'CI_2p5':sub[metric].quantile(.025),'CI_97p5':sub[metric].quantile(.975)})
    save_table(pd.DataFrame(summary),out,'Table_13_Group_Bootstrap_CI.csv')


# === 12. Experimental architecture figure, interpretation notes, and final export ===
def architecture_figure(out):
    import textwrap
    from matplotlib.patches import FancyBboxPatch
    blocks=[('UR3 sensor data','joint currents / temperatures / speeds / gripper'),
            ('Preprocessing','cycle-grouped split / training-only imputation'),
            ('Two classifiers','protective stop / grip loss'),
            ('Advisory warning','validation-selected score thresholds'),
            ('Operator review','independent certified safety interlocks')]
    f,ax=plt.subplots(figsize=(14.8,3.0))
    ax.set(xlim=(0,15),ylim=(0,2.4));ax.axis('off')
    centers=np.linspace(1.43,13.57,5)
    for i,(name,info) in enumerate(blocks):
        cx=centers[i]
        box=FancyBboxPatch((cx-1.35,.57),2.70,1.33,boxstyle='round,pad=0.05',
                           linewidth=1.1,edgecolor='black',facecolor='#f8f8f8')
        ax.add_patch(box)
        ax.text(cx,1.48,'\n'.join(textwrap.wrap(name,24)),
                ha='center',va='center',fontsize=9.5,fontweight='bold')
        ax.text(cx,1.05,'\n'.join(textwrap.wrap(info,26)),
                ha='center',va='center',fontsize=8.2)
        if i<4:
            ax.annotate('',xy=(centers[i+1]-1.43,1.25),xytext=(cx+1.42,1.25),
                        arrowprops={'arrowstyle':'->','lw':1.3,'color':'black'})
    ax.set_title('Offline robot fault-monitoring architecture (advisory only)',pad=10)
    save_figure(out,'Figure_11_Proposed_Architecture.png')


def package_results(out):
    zip_path=out.parent/(out.name+'.zip')
    with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file():
                z.write(p,arcname=str(p.relative_to(out.parent)))
    note(f'All experiment outputs exported to {zip_path}')
    return zip_path


def run_experiment(input_path=None,output_dir=OUTPUT_NAME,quick=False):
    out=Path(output_dir).expanduser().resolve()
    for d in (out,out/'tables',out/'figures',out/'models'):
        d.mkdir(parents=True,exist_ok=True)
    note('Starting UR3 industrial collaborative-robot operational fault monitoring study')
    frame,source=load_dataset(input_path)
    frame,features,gmap=audit_and_prepare(frame,out,source)
    draw_class_distribution(frame,out)
    split,splitseed=group_aware_split(frame)
    report_splits(frame,split,out)
    comparison,selected,y_saved=train_and_score(frame,split,features,out)
    draw_model_comparison(comparison,out)
    pred=draw_diagnostics(frame,split,features,selected,out)
    thresholds,pred=threshold_search(frame,split,features,selected,out,pred)
    save_table(pred,out,'Independent_Test_Predictions_And_Warnings.csv')
    feature_importance(frame,split,features,selected,out,quick=quick)
    run_ablation(frame,split,features,gmap,selected,out)
    run_robustness(frame,split,features,selected,thresholds,out,quick=quick)
    bootstrap_group_ci(frame,split,features,selected,out,quick=quick)
    architecture_figure(out)
    summary={'dataset_id':963,'source':source,'dataset_records_after_label_filter':len(frame),
             'number_of_operating_cycle_groups':frame['_group'].nunique(),
             'sensor_features':features,'group_split_seed':splitseed,
             'split_record_counts':{k:len(v) for k,v in split.items()},
             'model_selection':'Validation average precision (PR-AUC)',
             'fault_labels':TARGETS,
             'selected_models':{k:v['name'] for k,v in selected.items()},
             'selected_warning_thresholds':thresholds,
             'hypothetical_costs_FN_FP':COSTS,
             'false_positive_interpretation':'Advisory flag only; model does not override certified safety interlocks',
             'generalisation':'Grouped by operation cycle; time information not reliably supplied in API',
             'experimental_scope':'Contemporaneous event detection, not advance failure prediction or deployed closed-loop control',
             'test_result_selection':'Validation only; test held out until final scoring',
             'robustness_test':'Post-hoc simulated Gaussian perturbations and random feature dropout on test only'}
    with open(out/'experiment_summary.json','w',encoding='utf-8') as f:
        json.dump(summary,f,indent=2,default=serial_json)
    with open(out/'READ_ME_RESULTS.txt','w',encoding='utf-8') as f:
        f.write('UR3 CobotOps operational fault detection results\n'
                'Original dataset: https://archive.ics.uci.edu/dataset/963/ur3+cobotops\n'
                'Read experiment_summary.json, tables, figures and saved models.\n'
                'NOTE: Protective stop is a recorded robot safety event. An ML warning is ONLY advisory; '
                'it may never bypass a certified protective-stop function.\n'
                'NOTE: Event status at the same observation time is detected, not forecast before occurrence.\n'
                'The operating-cycle identifier is ONLY used to group splits, not as a predictor.\n'
                'Threshold costs (8:1 and 5:1) are hypothetical design assumptions, not monetary savings.\n'
                'Original dataset attribution: Tyrovolas et al., UCI (2024), DOI:10.24432/C5J891 (CC BY 4.0).\n')
    return package_results(out)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description='Run UR3 CobotOps project using original UCI measurements')
    p.add_argument('--input',default=None,help='optional path to official UCI Excel or zip dataset')
    p.add_argument('--output',default=OUTPUT_NAME)
    p.add_argument('--quick',action='store_true',help='reduce repeats only for checking execution')
    args=p.parse_args()
    run_experiment(input_path=args.input,output_dir=args.output,quick=args.quick)
