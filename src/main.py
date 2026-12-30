"""군집과 트리 모델 설명을 고객 페르소나로 연결한다."""
import argparse
import json
import joblib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import f1_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main():
    """5-1 데이터로 군집, PCA, SHAP 결과를 저장한다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, help='5-1의 finance_data.csv')
    parser.add_argument('model', type=Path, help='직접 생성한 5-1 credit_forest.joblib')
    args = parser.parse_args()
    data = pd.read_csv(args.csv)
    x, y = data.drop(columns=['credit_score', 'is_overdue']), data.is_overdue
    z = StandardScaler().fit_transform(x)
    candidates = range(2, 9)
    clusters = [KMeans(k, random_state=42, n_init=10).fit(z) for k in candidates]
    silhouette = [silhouette_score(z, c.labels_, sample_size=min(len(z), 2000), random_state=42)
                  for c in clusters]
    best = clusters[np.argmax(silhouette)]
    out = Path('outputs')
    out.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2)
    axes[0].plot(list(candidates), [c.inertia_ for c in clusters], 'o-')
    axes[1].plot(list(candidates), silhouette, 'o-')
    axes[0].set(title='Elbow', xlabel='K')
    axes[1].set(title='Silhouette', xlabel='K')
    fig.tight_layout()
    fig.savefig(out/'cluster_selection.png')
    plt.close(fig)
    pca = PCA(2).fit(z)
    projection = pca.transform(z)
    fig, ax = plt.subplots()
    for k in range(best.n_clusters):
        ax.scatter(*projection[best.labels_ == k].T, s=4, alpha=.4, label=k)
    ax.set(xlabel=f'PC1 ({pca.explained_variance_ratio_[0]:.1%})',
           ylabel=f'PC2 ({pca.explained_variance_ratio_[1]:.1%})')
    ax.legend()
    fig.savefig(out/'pca.png')
    plt.close(fig)
    personas = x.assign(cluster=best.labels_).groupby('cluster').mean()
    personas['size'] = np.bincount(best.labels_)
    train, test = train_test_split(data.index, test_size=.2, stratify=y, random_state=42)
    pipeline = joblib.load(args.model)
    if list(pipeline.feature_names_in_) != list(x.columns):
        parser.error('원본 CSV 열 이름과 5-1 모델 입력이 일치해야 합니다.')
    xt = x.loc[test]
    names = tuple(pipeline[0].get_feature_names_out())
    if names != tuple(f'num__{column}' for column in xt.columns):
        parser.error('과제 원본의 수치형 변수만 지원합니다.')
    features = pipeline[0].transform(xt)
    values = shap.TreeExplainer(pipeline[-1])(features)[:, :, 1]
    values.data = xt.to_numpy()
    values.feature_names = list(xt.columns)
    shap.summary_plot(values.values, xt, show=False)
    plt.savefig(out/'summary.png', bbox_inches='tight')
    plt.close()
    importance = pd.Series(np.mean(np.abs(values.values), axis=0), index=x.columns).sort_values(ascending=False)
    for name in dict.fromkeys([*importance.index[:2], 'debt_ratio']):
        shap.dependence_plot(name, values.values, xt, show=False)
        plt.savefig(out/f'dependence_{name}.png', bbox_inches='tight')
        plt.close()
    probability = pipeline.predict_proba(xt)[:, 1]
    representatives = {}
    if probability.min() < .35:
        representatives['approve'] = int(probability.argmin())
    if probability.max() >= .65:
        representatives['reject'] = int(probability.argmax())
    for k in range(best.n_clusters):
        positions = np.flatnonzero(best.labels_[test] == k)
        if len(positions):
            distance = np.linalg.norm(z[test[positions]]-best.cluster_centers_[k], axis=1)
            representatives[f'cluster_{k}'] = int(positions[np.argmin(distance)])
    cases = {}
    for name, i in representatives.items():
        shap.plots.waterfall(values[i], show=False)
        plt.savefig(out/f'local_{name}.png', bbox_inches='tight')
        plt.close()
        cases[name] = dict(index=int(test[i]), overdue_probability=float(probability[i]),
                           positive_class_contributions=dict(zip(x.columns, map(float, values.values[i]))))
    results = dict(k=best.n_clusters, silhouette=silhouette, pca_variance=pca.explained_variance_ratio_.tolist(),
                   model_f1=f1_score(y.loc[test], pipeline.predict(xt)),
                   cluster_means=personas.to_dict(orient='index'), importance=importance.to_dict(), cases=cases)
    (out/'results.json').write_text(json.dumps(results, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
