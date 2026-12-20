"""Análisis reproducible de E1, E4 y cinco particiones."""
from pathlib import Path
import numpy as np
import pandas as pd
import avance7_datos as A
from avance7_stats import boot_ic, tost, wilcoxon_r
from avance7_transferencia import boot_caidas
from informe_bayes_rope import probabilidades

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/informe_final'
REPORTS = ROOT / 'results/reports/openbmi'
MODELOS = ('eegnet', 'conformer', 'labram', 'eegmamba')


def intra(path, model, seeds=(2026,)):
    d = pd.read_csv(path)
    d = d[d.seed.isin(seeds)]
    assert len(d) == 1080 * len(seeds) and d['sub'].nunique() == 54
    assert set(d.seed) == set(seeds)
    assert set(d.model) == {model} and set(d.scenario) == {'within'}
    assert set(d.channels) == {'completo'} and set(d.norm) == {'global'}
    assert not d.duplicated(['seed', 'sub', 'session', 'fold']).any()
    assert d.groupby(['seed', 'sub']).size().eq(20).all()
    assert set(d.session) == {0, 1} and set(d.fold) == set(range(20))
    assert d.groupby(['seed', 'sub', 'session']).size().eq(10).all()
    return d.groupby('sub').acc.mean().sort_index()


def cfg_hash(path):
    hashes = pd.read_csv(path, usecols=['cfg_hash'])['cfg_hash'].dropna().unique()
    assert len(hashes) == 1, f'{path}: se esperaba un cfg_hash único y llegó {hashes}'
    return hashes[0]


def contraste(a, b, modelo, condicion, referencia, archivo_a, archivo_b):
    assert a.index.equals(b.index)
    d = a - b
    lo, hi = boot_ic(d)
    pa, pe, pb = probabilidades(a.to_numpy(), b.to_numpy(), .03)
    stats = dict(modelo=modelo, condicion=condicion, referencia=referencia, n=len(d),
                 media_condicion=a.mean(), media_referencia=b.mean(), diferencia_media=d.mean(),
                 ic95_inf=lo, ic95_sup=hi, p_wilcoxon=wilcoxon_r(d)['p'],
                 p_tost=tost(d), p_condicion_mejor=pa, p_rope=pe, p_referencia_mejor=pb,
                 cfg_hash_condicion=cfg_hash(archivo_a), cfg_hash_referencia=cfg_hash(archivo_b),
                 fuente_condicion=str(archivo_a.relative_to(ROOT)), fuente_referencia=str(archivo_b.relative_to(ROOT)))
    return [dict(stats, sujeto=s, acc_condicion=a[s], acc_referencia=b[s], diferencia=d[s]) for s in a.index]


def bandas():
    fir, mb = [], []
    for banda in ('mu', 'beta', 'mubeta'):
        f = REPORTS / f'baseline_eegnet_within_completo_global_porsesion_epochs_cache_ica_{banda}_fir.csv'
        i = ROOT / A.ruta_within('eegnet', banda)
        fir.extend(contraste(intra(f, 'eegnet'), intra(i, 'eegnet'), 'eegnet', banda+'_fir', banda+'_iir', f, i))
    for m in ('eegnet', 'labram', 'eegmamba'):
        f = ROOT / A.ruta_within(m, 'mubeta') if m == 'eegnet' else REPORTS / Path(A.ruta_within(m, 'mubeta')).name
        base = ROOT / A.PREVIO_WITHIN[m]
        if m == 'labram':
            misma_cfg = ROOT / 'results/avance_7/reports/openbmi/baseline_labram_within_completo_global_porsesion_full_uv1_lr0.0001_epochs_cache_ica.csv'
            mb.extend(contraste(intra(f, m), intra(misma_cfg, m, (2027, 2028)), m,
                                'mubeta_iir', 'banda_ancha_mismo_cfg_s2027_2028', f, misma_cfg))
            mb.extend(contraste(intra(f, m), intra(base, m), m,
                                'mubeta_iir', 'banda_ancha_s2026_sin_recorte', f, base))
        else:
            referencia = 'banda_ancha_s2026_sin_recorte' if m == 'eegnet' else 'banda_ancha'
            mb.extend(contraste(intra(f, m), intra(base, m), m, 'mubeta_iir', referencia, f, base))
        if m == 'eegnet':
            f = REPORTS / 'baseline_eegnet_within_completo_global_porsesion_epochs_cache_ica_mubeta_fir.csv'
            mb.extend(contraste(intra(f, m), intra(base, m), m, 'mubeta_fir',
                                'banda_ancha_s2026_sin_recorte', f, base))
    pd.DataFrame(fir).to_csv(OUT / 'fir_iir_eegnet.csv', index=False, encoding='utf-8')
    pd.DataFrame(mb).to_csv(OUT / 'mubeta_intra.csv', index=False, encoding='utf-8')


def particiones():
    rows = []
    for m in MODELOS:
        carpetas = sorted((OUT/'apartado5/completo'/m).glob('p*_s*'))
        assert len(carpetas) == 15
        data = {}
        for c in carpetas:
            p, s = c.name.split('_'); s = int(s[1:])
            assert (p, s) not in data and s in (2026, 2027, 2028)
            op, wb = (pd.read_csv(c / f'{dest}.csv') for dest in ('openbmi', 'wbcic'))
            assert set(op.model) == set(wb.model) == {m}
            assert set(op.seed) == set(wb.seed) == {s}
            data[p, s] = (op, wb)
        assert set(p for p, s in data) == {f'p{i}' for i in range(1, 6)}
        for norm in ('source', 'per_trial', 'per_subject'):
            for dest, idx in (('openbmi', 0), ('wbcic', 1)):
                vals = {}
                for key, pair in data.items():
                    d = pair[idx].query('norm_destino == @norm').sort_values('sub')
                    assert len(d) == (51 if dest == 'wbcic' else (10 if key[0] == 'p5' else 11))
                    assert d['sub'].is_unique
                    vals[key] = d.acc.mean()
                means = pd.Series(vals).groupby(level=0).mean()
                for p in sorted(means.index):
                    lo = hi = idp = np.nan
                    if norm == 'source':
                        op = [data[p, s][0].loc[lambda x: x.norm_destino == norm].sort_values('sub') for s in (2026, 2027, 2028)]
                        wb = [data[p, s][1].loc[lambda x: x.norm_destino == norm].sort_values('sub') for s in (2026, 2027, 2028)]
                        assert all(x['sub'].tolist() == op[0]['sub'].tolist() for x in op)
                        assert all(x['sub'].tolist() == wb[0]['sub'].tolist() for x in wb)
                        P = np.stack([x.acc.to_numpy() for x in op]); W = np.stack([x.acc.to_numpy() for x in wb])
                        idp = (P.mean() - W.mean()) / P.mean()
                        lo, hi = boot_caidas(P, W, np.zeros(3), True)['idp']
                    rows.append(dict(modelo=m, destino=dest, normalizacion=norm, particion=p,
                                     media_15=np.mean(list(vals.values())), de_15=np.std(list(vals.values()), ddof=1),
                                     de_particiones=means.std(), minimo_particion=means.min(), maximo_particion=means.max(),
                                     media_particion=means[p], idp=idp, idp_ic95_inf=lo, idp_ic95_sup=hi))
    pd.DataFrame(rows).to_csv(OUT/'apartado5/resumen_5particiones.csv', index=False, encoding='utf-8')


if __name__ == '__main__':
    bandas()
    particiones()
