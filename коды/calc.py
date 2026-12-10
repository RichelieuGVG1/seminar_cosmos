# -*- coding: utf-8 -*-
"""
Расчёты к работе «Онтология освоения космоса как источник образа будущего».

Скрипт воспроизводит все численные результаты работы:
  1) загрузку частот словосочетаний из Google Books Ngram (функция fetch_ngram);
  2) агрегирование маркеров по онтологиям и расчёт долей (формулы 1–3);
  3) индекс смыслового сопряжения методом главных компонент (формулы 4–8);
  4) коэффициент альфа Кронбаха (формула 9);
  5) поиск структурных сдвигов и выбор их числа по BIC (формулы 10–11);
  6) коэффициент рефлексивности и его тренд (формулы 12–13);
  7) корреляцию первых разностей, тесты Дики – Фуллера и Грейнджера (формулы 14–16);
  8) рисунки 3.1–3.3 и таблицы приложения Б.

Зависимости: Python 3.10+, numpy, pandas, scipy, statsmodels, ruptures, matplotlib.
Запуск:  python calc.py --data data --out out
"""

import argparse
import json
import os
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import ruptures as rpt
import statsmodels.api as sm
from scipy import stats
from statsmodels.tsa.stattools import adfuller, grangercausalitytests

# ---------------------------------------------------------------------------
# 0. Словарь маркеров (раздел 2.1, таблица 2.1)
# ---------------------------------------------------------------------------
MARKERS_RU = {
    "pokor": ["покорение космоса", "покорения космоса"],
    "zavoev": ["завоевание космоса", "завоевания космоса"],
    "osvoen": ["освоение космоса", "освоения космоса"],
    "issled": ["исследование космоса", "исследования космоса"],
    "kolkosm": ["колонизация космоса", "колонизации космоса"],
    "kolmars": ["колонизация Марса", "колонизации Марса"],
    "turizm": ["космический туризм", "космического туризма"],
    "biznes": ["космический бизнес", "космического бизнеса"],
    "obraz_bud": ["образ будущего", "образа будущего"],
    "bud_chel": ["будущее человечества", "будущего человечества"],
    "kosmonavtika": ["космонавтика", "космонавтики"],
}
MARKERS_EN = {
    "conquest": ["conquest of space"],
    "exploration": ["space exploration"],
    "colonization": ["space colonization"],
    "tourism": ["space tourism"],
    "imagefuture": ["image of the future"],
}
ONTOLOGIES = {  # онтология -> столбцы-маркеры
    "heroic": ["pokor", "zavoev"],  # героико-экспансионистская
    "project": ["osvoen"],  # проектная
    "cognitive": ["issled"],  # познавательная
    "colonial": ["kolkosm", "kolmars"],  # колонизационная
    "commercial": ["turizm", "biznes"],  # коммерческая
}
PERIODS = {
    "1957–1969": (1957, 1969),
    "1970–1988": (1970, 1988),
    "1989–1999": (1989, 1999),
    "2000–2011": (2000, 2011),
    "2012–2019": (2012, 2019),
}


def fetch_ngram(phrases, corpus="ru-2019", y0=1950, y1=2019):
    """Скачивает годовые относительные частоты суммы словоформ (сглаживание выключено).
    Требует доступа к books.google.com. Возвращает pd.Series, индекс – год."""
    content = "(" + " + ".join(phrases) + ")"
    url = "https://books.google.com/ngrams/json?" + urllib.parse.urlencode(
        {
            "content": content,
            "year_start": y0,
            "year_end": y1,
            "corpus": corpus,
            "smoothing": 0,
        }
    )
    with urllib.request.urlopen(url, timeout=60) as r:
        data = json.load(r)
    values = data[0]["timeseries"] if data else [0.0] * (y1 - y0 + 1)
    return pd.Series(values, index=range(y0, y1 + 1))


def download_all(data_dir):
    """Полная повторная выгрузка исходных рядов (приложение А)."""
    ru = pd.DataFrame({k: fetch_ngram(v, "ru-2019") for k, v in MARKERS_RU.items()})
    en = pd.DataFrame({k: fetch_ngram(v, "en-2019") for k, v in MARKERS_EN.items()})
    ru.index.name = en.index.name = "year"
    ru.to_csv(os.path.join(data_dir, "ngram_ru.csv"))
    en.to_csv(os.path.join(data_dir, "ngram_en.csv"))


# ---------------------------------------------------------------------------
# 1. Онтологии и доли (формулы 2–3)
# ---------------------------------------------------------------------------
def ontology_frame(ru):
    g = pd.DataFrame({k: ru[cols].sum(axis=1) for k, cols in ONTOLOGIES.items()})
    g["total"] = g.sum(axis=1)
    return g


def shares(frame, cols):
    return frame[cols].div(frame[cols].sum(axis=1), axis=0) * 100


# ---------------------------------------------------------------------------
# 2. Индекс смыслового сопряжения (формулы 4–8) и альфа Кронбаха (формула 9)
# ---------------------------------------------------------------------------
def build_index(ru, g, y0=1960, y1=2019):
    X = pd.DataFrame(
        {
            "heroic": g.heroic,
            "project": g.project,
            "cognitive": g.cognitive,
            "kosmonavtika": ru.kosmonavtika,
        }
    ).loc[y0:y1]
    L = np.log(X)  # (4) логарифм
    Z = (L - L.mean()) / L.std(ddof=1)  # (4) стандартизация
    R = np.corrcoef(Z.T.values)  # (5) корреляционная матрица
    lam, vec = np.linalg.eigh(R)  # (5) собственные числа и векторы
    order = lam.argsort()[::-1]
    lam, vec = lam[order], vec[:, order]
    v1 = vec[:, 0] * np.sign(vec[:, 0].sum())  # знак: положительные нагрузки
    share1 = lam[0] / lam.sum()  # (6) доля объяснённой дисперсии
    raw = pd.Series(Z.values @ v1 / np.sqrt(lam[0]), index=Z.index)  # (7)
    iss = 100 * (raw - raw.min()) / (raw.max() - raw.min())  # (8)
    p = Z.shape[1]
    item_var = Z.var(ddof=1)
    total_var = Z.sum(axis=1).var(ddof=1)
    alpha = p / (p - 1) * (1 - item_var.sum() / total_var)  # (9)
    return dict(
        X=X,
        Z=Z,
        R=R,
        lam=lam,
        v1=v1,
        share1=share1,
        raw=raw,
        iss=iss,
        alpha=alpha,
        item_var=item_var,
        total_var=total_var,
    )


# ---------------------------------------------------------------------------
# 3. Структурные сдвиги (формулы 10–11)
# ---------------------------------------------------------------------------
def segment(y, m, min_size=5):
    """Оптимальное разбиение ряда y на m+1 сегмент (динамическое программирование, L2)."""
    if m == 0:
        return [len(y)]
    return (
        rpt.Dynp(model="l2", min_size=min_size)
        .fit(y.reshape(-1, 1))
        .predict(n_bkps=m)
    )


def rss(y, bkps):
    segs = np.split(y, bkps[:-1])
    return float(sum(((s - s.mean()) ** 2).sum() for s in segs))


def bic_table(series, max_m=5):
    y, T = series.values, len(series)
    rows = []
    for m in range(max_m + 1):
        b = segment(y, m)
        r = rss(y, b)
        rows.append(
            dict(
                m=m,
                rss=r,
                bic=T * np.log(r / T) + (2 * m + 1) * np.log(T),
                breaks=[int(series.index[i - 1]) for i in b[:-1]],
            )
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Связь индекса и горизонта будущего (формулы 12–16)
# ---------------------------------------------------------------------------
def reflexivity(ru, y0=1960, y1=2019):
    r = (ru.obraz_bud / ru.bud_chel).loc[y0:y1]  # (12)
    t = np.arange(len(r))
    m = sm.OLS(np.log(r.values), sm.add_constant(t)).fit()  # (13)
    return r, m


def _gc(df, lag):
    """Совместимость версий statsmodels (аргумент verbose удалён в новых версиях)."""
    try:
        return grangercausalitytests(df, maxlag=lag, verbose=False)
    except TypeError:
        return grangercausalitytests(df, maxlag=lag)


def granger(D, lags=(1, 2, 3)):
    out = []
    for lag in lags:
        a = _gc(D[["fut", "space"]], lag)[lag][0]["ssr_ftest"]
        b = _gc(D[["space", "fut"]], lag)[lag][0]["ssr_ftest"]
        out.append(
            dict(
                lag=lag,
                space_to_fut_F=a[0],
                space_to_fut_p=a[1],
                fut_to_space_F=b[0],
                fut_to_space_p=b[1],
            )
        )
    return pd.DataFrame(out)


def main(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    ru = pd.read_csv(os.path.join(data_dir, "ngram_ru.csv"), index_col="year")
    en = pd.read_csv(os.path.join(data_dir, "ngram_en.csv"), index_col="year")

    g = ontology_frame(ru)
    sh5 = shares(g, list(ONTOLOGIES))
    four = ["heroic", "cognitive", "colonial", "commercial"]
    sh4_ru = shares(g, four)
    eg = pd.DataFrame(
        {
            "heroic": en.conquest,
            "cognitive": en.exploration,
            "colonial": en.colonization,
            "commercial": en.tourism,
        }
    )
    sh4_en = shares(eg, four)

    ix = build_index(ru, g)
    iss, raw = ix["iss"], ix["raw"]
    bic = bic_table(iss)
    best_m = int(bic.loc[bic.bic.idxmin(), "m"])
    bk = segment(iss.values, best_m)
    seg_means = [float(s.mean()) for s in np.split(iss.values, bk[:-1])]
    bic_short = bic_table(iss.loc[:2011], 3)

    refl, trend = reflexivity(ru)
    fut = np.log(ru.bud_chel.loc[1960:2019])
    D = pd.DataFrame({"space": raw, "fut": fut}).diff().dropna()
    r, p = stats.pearsonr(D.space, D.fut)
    n = len(D)
    t_r = r * np.sqrt(n - 2) / np.sqrt(1 - r**2)  # (14)
    adf = {c: adfuller(D[c], autolag="AIC")[:2] for c in ["space", "fut"]}  # (16)
    gr_full = granger(D)  # (15)
    gr_short = granger(D.loc[:2011])
    r_lvl, p_lvl = stats.pearsonr(raw, fut)

    per = []
    for k, (a, b) in PERIODS.items():
        per.append(
            dict(
                period=k,
                iss=float(iss.loc[max(a, 1960) : b].mean()),
                total_ppm=float(g.total.loc[a:b].mean() * 1e6),
                kosm_ppm=float(ru.kosmonavtika.loc[a:b].mean() * 1e6),
                budchel_ppm=float(ru.bud_chel.loc[a:b].mean() * 1e6),
                obraz_ppm=float(ru.obraz_bud.loc[a:b].mean() * 1e6),
                refl=float((ru.obraz_bud / ru.bud_chel).loc[a:b].mean()),
                **{"sh5_" + c: float(sh5[c].loc[a:b].mean()) for c in ONTOLOGIES},
                **{"ru4_" + c: float(sh4_ru[c].loc[a:b].mean()) for c in four},
                **{"en4_" + c: float(sh4_en[c].loc[a:b].mean()) for c in four},
            )
        )

    res = dict(
        corr=ix["R"].round(4).tolist(),
        corr_cols=list(ix["X"].columns),
        eigen=ix["lam"].round(4).tolist(),
        loadings=ix["v1"].round(4).tolist(),
        share1=ix["share1"],
        alpha=ix["alpha"],
        item_var=ix["item_var"].round(4).tolist(),
        total_var=ix["total_var"],
        raw_min=float(raw.min()),
        raw_max=float(raw.max()),
        raw_min_year=int(raw.idxmin()),
        raw_max_year=int(raw.idxmax()),
        bic=bic.to_dict("records"),
        best_m=best_m,
        seg_means=seg_means,
        bic_short=bic_short.to_dict("records"),
        refl_b=float(trend.params[1]),
        refl_a=float(trend.params[0]),
        refl_se=float(trend.bse[1]),
        refl_p=float(trend.pvalues[1]),
        refl_r2=float(trend.rsquared),
        refl_growth=float((np.exp(trend.params[1]) - 1) * 100),
        pearson_r=r,
        pearson_p=p,
        pearson_n=n,
        pearson_t=t_r,
        level_r=r_lvl,
        level_p=p_lvl,
        adf={k: [float(v[0]), float(v[1])] for k, v in adf.items()},
        granger_full=gr_full.to_dict("records"),
        granger_short=gr_short.to_dict("records"),
        share_breaks={
            c: [
                int(sh5.loc[1960:2019].index[i - 1])
                for i in segment(shares(g, four)[c].loc[1960:2019].values, 2)[:-1]
            ]
            for c in ["heroic", "commercial"]
        },
        periods=per,
        decline_total=float(
            g.total.loc[2010:2019].mean() / g.total.loc[1961:1970].mean()
        ),
        budchel_ratio=float(
            ru.bud_chel.loc[1981:1987].mean() / ru.bud_chel.loc[2012:2019].mean()
        ),
        example_2019={c: float(g.loc[2019, c]) for c in list(ONTOLOGIES) + ["total"]},
    )
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=float)

    tab = pd.DataFrame({"ISS": iss.round(1), "refl": refl.round(3)})
    for c in ONTOLOGIES:
        tab["sh_" + c] = sh5[c].loc[1960:2019].round(1)
    tab.to_csv(os.path.join(out_dir, "appendix_B.csv"))
    make_figures(iss, bk, seg_means, sh4_ru, sh4_en, refl, trend, out_dir)
    return res


def make_figures(iss, bk, seg_means, sh_ru, sh_en, refl, trend, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter

    plt.rcParams.update(
        {
            "font.family": "Liberation Serif",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    comma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    # Рисунок 3.1
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=300)
    ax.axvspan(2011.5, 2019.5, color="#eeeeee", zorder=0)
    ax.plot(
        iss.index,
        iss.values,
        color="#1f4e79",
        lw=1.6,
        marker="o",
        ms=2.5,
        label="ИСС",
    )
    edges = [iss.index[0]] + [iss.index[i] for i in bk[:-1]] + [iss.index[-1] + 1]
    for (a, b), m in zip(zip(edges[:-1], edges[1:]), seg_means):
        ax.hlines(m, a, b - 1, colors="#333333", linestyles="--", lw=1.1)
    for i in bk[:-1]:
        ax.axvline(iss.index[i] - 0.5, color="#b03a2e", lw=1, ls=":")
    ax.set_xlabel("Год")
    ax.set_ylabel("ИСС, баллы")
    ax.set_ylim(-5, 108)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_1.png"))
    plt.close(fig)
    # Рисунок 3.2
    cats = ["heroic", "cognitive", "colonial", "commercial"]
    lab = [
        "героико-экспансионистская",
        "познавательная",
        "колонизационная",
        "коммерческая",
    ]
    cols = ["#1f4e79", "#8fb0d0", "#d08c3a", "#b03a2e"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=300)
    y, ticks, names = 0, [], []
    for k, (a, b) in PERIODS.items():
        for nm, S in [("рус.", sh_ru), ("англ.", sh_en)]:
            v, left = S.loc[a:b].mean(), 0
            for c, col in zip(cats, cols):
                ax.barh(
                    y,
                    v[c],
                    left=left,
                    color=col,
                    height=0.8,
                    edgecolor="white",
                    lw=0.5,
                )
                if v[c] >= 6:
                    ax.text(
                        left + v[c] / 2,
                        y,
                        f"{v[c]:.0f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white",
                    )
                left += v[c]
            ticks.append(y)
            names.append(f"{k}, {nm}")
            y += 1
        y += 0.6
    ax.set_yticks(ticks)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Доля в сумме маркеров, %")
    ax.legend(
        [Patch(color=c) for c in cols],
        lab,
        loc="upper center",
        bbox_to_anchor=(0.45, -0.13),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_2.png"))
    plt.close(fig)
    # Рисунок 3.3
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=300)
    x = np.arange(len(refl))
    ax.plot(
        refl.index,
        refl.values,
        color="#9a9a9a",
        lw=0.8,
        marker="o",
        ms=2,
        label="годовое значение",
    )
    ax.plot(
        refl.index,
        refl.rolling(5, center=True).mean(),
        color="#1f4e79",
        lw=1.8,
        label="скользящее среднее (5 лет)",
    )
    ax.plot(
        refl.index,
        np.exp(trend.predict(sm.add_constant(x))),
        color="#b03a2e",
        lw=1,
        ls="--",
        label="экспоненциальный тренд",
    )
    ax.yaxis.set_major_formatter(comma)
    ax.set_xlabel("Год")
    ax.set_ylabel("Коэффициент рефлексивности")
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_3.png"))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="out")
    ap.add_argument(
        "--download",
        action="store_true",
        help="заново выгрузить ряды из Google Books Ngram",
    )
    a = ap.parse_args()
    if a.download:
        download_all(a.data)
    res = main(a.data, a.out)
    print(
        json.dumps(
            {
                k: res[k]
                for k in [
                    "share1",
                    "alpha",
                    "best_m",
                    "seg_means",
                    "pearson_r",
                    "pearson_p",
                    "refl_growth",
                    "refl_r2",
                ]
            },
            ensure_ascii=False,
            indent=1,
        )
    )
