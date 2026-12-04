"""
entrenar_modelos.py: entrena y guarda los dos modelos de la etapa 2. Se corre una vez, antes de la app.

    python entrenar_modelos.py

1. Renuncias (clasificador) → modelos/modelo_renuncia.pkl y modelos/probabilidades_renuncia.csv
   - Compara dos clasificadores: LightGBM y una regresión logística (categóricas en one-hot y numéricas
     estandarizadas). Se queda con el de mayor AUC en validación cruzada de 5 partes.
   - Validación del elegido: AUC en un 20% de test (partición estratificada) y AUC con validación cruzada.
   - Probabilidades fuera de muestra: cada empleado recibe la probabilidad del modelo de la partición
     que NO lo vio al entrenar. Se guardan los 5 modelos de las particiones, no solo la probabilidad:
     así la simulación calcula el "antes" y el "después" con el mismo modelo que no vio a ese empleado,
     y el "antes" de la simulación coincide con el conteo de "en riesgo" (ver tools.py).
   - Interpretación (se calcula acá, una vez): importancia por permutación en el test (cuánto baja el AUC
     al mezclar cada variable) y el sentido (subir cada variable 1 desvío estándar en todos los empleados
     y ver si la probabilidad media sube o baja).
   - Modelo final con todos los datos: queda guardado para predecir empleados nuevos.

2. Ventas (regresor) → modelos/modelo_ventas.pkl
   - Validación temporal: entrena con las semanas hasta 2025-10 y testea con las últimas 52.
   - Compara cuatro modelos contra la misma partición: la línea de base (promedio histórico de cada
     categoría y región), LightGBM, una regresión lineal con un nivel por categoría y región e
     interacciones categoría × clima y categoría × cobre, y la misma lineal sobre el logaritmo de las
     ventas. Se queda con el de menor MAE en el test y lo reentrena con todas las semanas.
   - La lineal en log hace que cada efecto sea un porcentaje (cada °C suma un X% a las ventas de esa
     categoría) en vez de una cantidad fija de unidades, y así es como se comportan los datos.
   - Los árboles no extrapolan: más allá del cobre más alto que vieron (11.160 USD) la predicción queda
     plana. Las lineales sí extrapolan. Por eso se comparan.
"""

from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

CARPETA = Path(__file__).parent
DATOS = CARPETA / "datos" / "etapa2"
MODELOS = CARPETA / "modelos"
SEMILLA = 42

# --------------------------------------------------------------------------
# Renuncias
# --------------------------------------------------------------------------

CATEGORICAS_RENUNCIA = ["area", "centro", "nivel", "modalidad"]
NUMERICAS_RENUNCIA = ["antiguedad_anios", "sueldo_bruto", "sueldo_vs_mercado_pct", "meses_sin_aumento",
                      "horas_extra_mes", "distancia_km", "ultima_evaluacion", "capacitaciones_ultimo_anio",
                      "satisfaccion_clima"]
COLUMNAS_RENUNCIA = CATEGORICAS_RENUNCIA + NUMERICAS_RENUNCIA


def clasificador_lgbm():
    # LightGBM con 200 árboles y los demás parámetros por defecto. verbose=-1 solo apaga los mensajes.
    return lgb.LGBMClassifier(n_estimators=200, random_state=SEMILLA, verbose=-1)


def clasificador_logistica():
    # Regresión logística: las categóricas en one-hot y las numéricas estandarizadas (media 0, desvío 1),
    # para que ninguna pese más solo por estar en otra escala (el sueldo en pesos contra la satisfacción de 1 a 5).
    return Pipeline([
        ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS_RENUNCIA),
                                    ("num", StandardScaler(), NUMERICAS_RENUNCIA)])),
        ("logistica", LogisticRegression(max_iter=2000)),
    ])


CLASIFICADORES = {"lightgbm": clasificador_lgbm, "logistica": clasificador_logistica}


def preparar_empleados(df: pd.DataFrame, categorias: dict) -> pd.DataFrame:
    """Columnas del modelo, con las categóricas como 'category' de pandas y siempre las mismas categorías
    (si no, LightGBM codifica distinto una fila sola que la tabla entera)."""
    X = df[COLUMNAS_RENUNCIA].copy()
    for c in CATEGORICAS_RENUNCIA:
        X[c] = pd.Categorical(X[c], categories=categorias[c])
    return X


def entrenar_renuncias() -> dict:
    df = pd.read_csv(DATOS / "empleados.csv")
    categorias = {c: sorted(df[c].unique()) for c in CATEGORICAS_RENUNCIA}
    X, y = preparar_empleados(df, categorias), (df["renuncio"] == "Si").astype(int)

    # Comparación: AUC con validación cruzada de 5 partes para cada clasificador; se elige el mayor
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    aucs_cv = {n: cross_val_score(f(), X, y, cv=kf, scoring="roc_auc") for n, f in CLASIFICADORES.items()}
    elegido = max(aucs_cv, key=lambda n: aucs_cv[n].mean())
    clasificador, auc_cv = CLASIFICADORES[elegido], aucs_cv[elegido]

    # Validación del elegido en un 80% train / 20% test; stratify mantiene la misma proporción de renuncias
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEMILLA)
    m_test = clasificador().fit(X_tr, y_tr)
    auc_test = roc_auc_score(y_te, m_test.predict_proba(X_te)[:, 1])

    # Probabilidades fuera de muestra: un modelo por partición; cada empleado, el modelo que no lo vio
    particion = np.zeros(len(df), dtype=int)
    modelos_particion, proba = [], np.zeros(len(df))
    for k, (tr, te) in enumerate(kf.split(X, y)):
        m = clasificador().fit(X.iloc[tr], y.iloc[tr])
        modelos_particion.append(m)
        particion[te] = k
        proba[te] = m.predict_proba(X.iloc[te])[:, 1]

    # Importancia por permutación en el test: cuánto baja el AUC al mezclar cada variable
    perm = permutation_importance(m_test, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=SEMILLA)
    importancia = dict(zip(COLUMNAS_RENUNCIA, perm.importances_mean))

    # Sentido: +1 desvío estándar en todos los empleados (con su modelo fuera de muestra).
    # Para las categóricas no hay "subir"; se informa la tasa de renuncia real por categoría.
    def proba_oos(Xm):
        p = np.zeros(len(Xm))
        for k, m in enumerate(modelos_particion):
            fil = particion == k
            p[fil] = m.predict_proba(Xm[fil])[:, 1]
        return p

    sentido = {}
    for c in NUMERICAS_RENUNCIA:
        X2 = X.copy()
        X2[c] = X2[c] + df[c].std()
        sentido[c] = {"desvio": float(df[c].std()), "efecto_prob": float(proba_oos(X2).mean() - proba.mean())}
    tasas_categoricas = {c: df.groupby(c)["renuncio"].apply(lambda s: (s == "Si").mean()).round(3).to_dict()
                         for c in CATEGORICAS_RENUNCIA}

    final = clasificador().fit(X, y)

    MODELOS.mkdir(exist_ok=True)
    pd.DataFrame({"id_empleado": df["id_empleado"], "particion": particion, "probabilidad": proba.round(4)}) \
        .to_csv(MODELOS / "probabilidades_renuncia.csv", index=False)
    paquete = {"final": final, "tipo": elegido, "particiones": modelos_particion, "columnas": COLUMNAS_RENUNCIA,
               "categoricas": CATEGORICAS_RENUNCIA, "categorias": categorias,
               "auc_test": float(auc_test), "auc_cv": float(auc_cv.mean()), "auc_cv_desvio": float(auc_cv.std()),
               "auc_cv_candidatos": {n: float(a.mean()) for n, a in aucs_cv.items()},
               "importancia": importancia, "sentido": sentido, "tasas_categoricas": tasas_categoricas,
               "umbral_riesgo": 0.5}
    joblib.dump(paquete, MODELOS / "modelo_renuncia.pkl")

    en_riesgo = (proba >= 0.5).sum()
    print("Renuncias: AUC con validación cruzada de 5 partes")
    for n, a in aucs_cv.items():
        print(f"  {n:10s} {a.mean():.3f} ± {a.std():.3f}")
    print(f"  Elegido: {elegido} (mayor AUC en validación cruzada) · AUC test {auc_test:.3f}")
    print(f"  En riesgo (prob. fuera de muestra ≥ 50%): {en_riesgo} de {len(df)} ({en_riesgo / len(df):.1%}); "
          f"renuncias reales: {y.mean():.1%}")
    print("  Importancia (baja de AUC) y sentido (+1 desvío):")
    for c, v in sorted(importancia.items(), key=lambda t: -t[1]):
        s = f"{sentido[c]['efecto_prob']:+.3f}" if c in sentido else "categórica"
        print(f"    {c:28s} {v:.4f}  {s}")
    return paquete


# --------------------------------------------------------------------------
# Ventas
# --------------------------------------------------------------------------

CATEGORICAS_VENTAS = ["categoria", "region"]
NUMERICAS_VENTAS = ["temperatura_media_c", "lluvia_mm", "precio_cobre_usd_ton"]
COLUMNAS_VENTAS = CATEGORICAS_VENTAS + NUMERICAS_VENTAS
CORTE_TEST = "2025-11-01"       # test = las últimas 52 semanas (2025-11-03 a 2026-10-26)
# Fijas y no sacadas de cada tabla: la lineal tiene que armar siempre las mismas columnas, también cuando
# predice una sola categoría o región (entrenar_ventas verifica que coincidan con los datos)
CATEGORIAS = ["Aires acondicionados", "Calefacción", "Cocina", "Electro", "Jardín", "Muebles"]
REGIONES = ["AMBA", "Centro", "Cuyo", "Litoral", "NOA", "Patagonia"]


def preparar_ventas(df: pd.DataFrame, categorias: dict) -> pd.DataFrame:
    X = df[COLUMNAS_VENTAS].copy()
    for c in CATEGORICAS_VENTAS:
        X[c] = pd.Categorical(X[c], categories=categorias[c])
    return X


def regresor_lgbm():
    # Misma configuración que el clasificador de renuncias, en su versión de regresión
    return lgb.LGBMRegressor(n_estimators=200, random_state=SEMILLA, verbose=-1)


def interacciones_categoria(X: pd.DataFrame) -> pd.DataFrame:
    """Un nivel para cada categoría y región (como la línea de base) y cada categoría multiplicada por
    temperatura, lluvia y cobre: cada categoría tiene su propia pendiente para el clima y para el cobre."""
    cat = pd.get_dummies(X["categoria"].astype(pd.CategoricalDtype(CATEGORIAS)), prefix="cat", dtype=float)
    reg = pd.get_dummies(X["region"].astype(pd.CategoricalDtype(REGIONES)), prefix="reg", dtype=float)
    num = X[NUMERICAS_VENTAS].astype(float)
    niveles = {f"{c}×{r}": cat[c] * reg[r] for c in cat.columns for r in reg.columns}
    pendientes = {f"{c}×{n}": cat[c] * num[n] for c in cat.columns for n in NUMERICAS_VENTAS}
    return pd.DataFrame({**niveles, **pendientes}, index=X.index)


def regresor_lineal():
    """Lineal con interacciones categoría × región (nivel) y categoría × temperatura, lluvia y cobre
    (pendientes); ver interacciones_categoria. Sin término independiente: lo dan los niveles."""
    return Pipeline([
        ("inter", FunctionTransformer(interacciones_categoria)),
        ("lin", LinearRegression(fit_intercept=False)),
    ])


def regresor_lineal_log():
    """La misma lineal, pero sobre log(1 + unidades): cada efecto es un porcentaje de las ventas de la categoría
    y no una cantidad fija de unidades. log1p y no log porque hay semanas con 0 ventas.
    TransformedTargetRegressor deshace el logaritmo al predecir, así que se usa igual que los otros."""
    return TransformedTargetRegressor(regressor=regresor_lineal(), func=np.log1p, inverse_func=np.expm1)


REGRESORES_LINEALES = {"lineal": regresor_lineal, "lineal_log": regresor_lineal_log}


def entrenar_ventas() -> dict:
    df = pd.read_csv(DATOS / "ventas.csv")
    categorias = {c: sorted(df[c].unique()) for c in CATEGORICAS_VENTAS}
    assert categorias == {"categoria": CATEGORIAS, "region": REGIONES}, "cambiaron las categorías o regiones"
    entrena, test = df[df["semana"] < CORTE_TEST], df[df["semana"] >= CORTE_TEST]
    y_tr, y_te = entrena["unidades_vendidas"], test["unidades_vendidas"]

    # Línea de base: promedio histórico de cada categoría y región (calculado con el período de entrenamiento)
    base = entrena.groupby(["categoria", "region"])["unidades_vendidas"].mean()
    pred_base = test.set_index(["categoria", "region"]).index.map(base)

    m_lgbm = regresor_lgbm().fit(preparar_ventas(entrena, categorias), y_tr)
    pred_lgbm = m_lgbm.predict(preparar_ventas(test, categorias))

    predicciones = {"linea_de_base": pred_base, "lightgbm": pred_lgbm}
    for nombre, regresor in REGRESORES_LINEALES.items():
        predicciones[nombre] = regresor().fit(entrena[COLUMNAS_VENTAS], y_tr).predict(test[COLUMNAS_VENTAS])

    metricas = {nombre: {"mae": float(mean_absolute_error(y_te, p)), "r2": float(r2_score(y_te, p))}
                for nombre, p in predicciones.items()}
    elegido = min(["lightgbm", *REGRESORES_LINEALES], key=lambda n: metricas[n]["mae"])

    # Reentrenar el elegido con todas las semanas
    if elegido == "lightgbm":
        final = regresor_lgbm().fit(preparar_ventas(df, categorias), df["unidades_vendidas"])
    else:
        final = REGRESORES_LINEALES[elegido]().fit(df[COLUMNAS_VENTAS], df["unidades_vendidas"])

    ultima = df["semana"].max()
    paquete = {"modelo": final, "tipo": elegido, "columnas": COLUMNAS_VENTAS, "categoricas": CATEGORICAS_VENTAS,
               "categorias": categorias, "metricas": metricas, "corte_test": CORTE_TEST,
               "cobre_max_visto": float(df["precio_cobre_usd_ton"].max()),
               "cobre_ultimo": float(df.loc[df["semana"] == ultima, "precio_cobre_usd_ton"].iloc[0]),
               "semana_cobre_ultimo": ultima}
    MODELOS.mkdir(exist_ok=True)
    joblib.dump(paquete, MODELOS / "modelo_ventas.pkl")

    print(f"Ventas: test = {test['semana'].min()} a {test['semana'].max()} ({test['semana'].nunique()} semanas)")
    for n, m in metricas.items():
        print(f"  {n:14s} MAE {m['mae']:6.2f} unidades/semana · R² {m['r2']:.3f}")
    print(f"  Elegido: {elegido} (menor MAE en el test), reentrenado con todas las semanas")
    return paquete


if __name__ == "__main__":
    # Se llama a las funciones a través del módulo importado y no directo: las lineales guardan una referencia a
    # interacciones_categoria, y así el .pkl la busca en entrenar_modelos (que la app puede importar) y no en
    # __main__ (que en la app es main.py y no la tiene).
    import entrenar_modelos
    entrenar_modelos.entrenar_renuncias()
    print()
    entrenar_modelos.entrenar_ventas()
