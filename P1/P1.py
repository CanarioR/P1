# app.py
import streamlit as st
import pandas as pd
import numpy as np
try:
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except Exception:
    plt = None
    _HAS_MPL = False
from sklearn.preprocessing import StandardScaler
import json
from io import BytesIO

st.set_page_config(page_title="Regresión Lineal (Gradiente Descendiente)", layout="wide")

st.title("Regresión Lineal (Simple y Múltiple) — Gradiente Descendiente")
st.write("Sube el CSV `Student Marks Dataset` (100 registros). Debe tener 3 columnas: número de cursos, tiempo de estudio y calificaciones (Y).")

# ----------------------------
# Upload / load dataset
# ----------------------------
uploaded = st.file_uploader("Sube el archivo CSV (o deja vacío para dataset sintético de ejemplo)", type=["csv"])
if uploaded is not None:
    df = pd.read_csv(uploaded)
    st.success("CSV cargado")
else:
    st.info("No se encontro un CSV — se usará un dataset sintético de ejemplo similar (100 filas).")
    np.random.seed(42)
    n = 100
    courses = np.random.randint(1, 8, size=n)
    study_time = np.clip(np.random.normal(5 + 0.8*courses, 2.0, size=n), 0.1, None)
    marks = 50 + 4.0*courses + 6.5*study_time + np.random.normal(0, 6.0, size=n)
    marks = np.clip(marks, 0, 100)
    df = pd.DataFrame({"courses": courses, "study_time": study_time, "marks": marks})

st.subheader("Preview del dataset")
st.dataframe(df.head(10))

# Ask user which column is target Y (helpful in case the CSV has different names)
st.subheader("Selecciona columnas")
cols = df.columns.tolist()
y_col = st.selectbox("Selecciona la columna objetivo (Y)", cols, index=len(cols)-1)
feature_cols = [c for c in cols if c != y_col]

if len(feature_cols) < 1:
    st.error("El dataset debe tener al menos una columna predictora además de Y.")
    st.stop()

st.write("Variables predictoras detectadas:", feature_cols)

# ----------------------------
# Correlation analysis
# ----------------------------
st.subheader("Análisis de correlación")
corrs = df.corr()[y_col].drop(y_col).abs().sort_values(ascending=False)
corr_df = corrs.reset_index().rename(columns={"index":"feature", y_col:"abs_corr_with_Y"})
st.table(corr_df)

best_predictor = corrs.index[0]
st.markdown(f"**Predictor con mayor correlación con Y:** `{best_predictor}` (|corr| = {corrs.iloc[0]:.4f})")

# ----------------------------
# Utility: MSE and gradient descent
# ----------------------------
def compute_mse(y_true, y_pred):
    m = len(y_true)
    return (1.0 / (2*m)) * np.sum((y_pred - y_true)**2)

def gradient_descent_simple(x, y, alpha, iters, theta0_init=0.0, theta1_init=0.0, record_costs=True):
    """
    x, y: 1D numpy arrays
    returns: theta0, theta1, costs_list
    """
    m = len(y)
    theta0 = float(theta0_init)
    theta1 = float(theta1_init)
    costs = []
    for i in range(iters):
        y_pred = theta0 + theta1 * x
        error = y_pred - y
        d0 = (1/m) * np.sum(error)            # derivative wrt theta0
        d1 = (1/m) * np.sum(error * x)        # derivative wrt theta1
        theta0 = theta0 - alpha * d0
        theta1 = theta1 - alpha * d1
        if record_costs:
            costs.append(compute_mse(y, theta0 + theta1 * x))
    return theta0, theta1, costs

def gradient_descent_multiple(X, y, alpha, iters, theta_init=None, record_costs=True):
    """
    X: m x n numpy array (predictors, NOT including bias column)
    y: m x 1 numpy array
    theta_init: list or None (length n+1)
    returns: theta (n+1,), costs list
    """
    m, n = X.shape
    X_b = np.hstack([np.ones((m,1)), X])  # add bias column
    if theta_init is None:
        theta = np.zeros((n+1,1))
    else:
        theta = np.array(theta_init, dtype=float).reshape(-1,1)
    costs = []
    for i in range(iters):
        y_pred = X_b.dot(theta)
        error = y_pred - y.reshape(-1,1)
        grad = (1/m) * (X_b.T.dot(error))  # (n+1)x1
        theta = theta - alpha * grad
        if record_costs:
            costs.append((1.0/(2*m)) * np.sum((X_b.dot(theta) - y.reshape(-1,1))**2))
    return theta.flatten(), costs


# ---Primera Parte: Regresión Lineal Simple-----

st.markdown("---")
st.header("Parte 1 — Regresión Lineal Simple")

# Prepare X and y (simple)
x_simple = df[best_predictor].values.astype(float)
y_vals = df[y_col].values.astype(float)

st.write(f"Usando `{best_predictor}` como predictor (mayor correlación).")

# iniciar θ0, θ1 en 0 para uno de los casos.
st.subheader("Configuraciones (3 casos) — Simple")
st.write("Puedes editar α, iteraciones y valores iniciales. El primer caso se inicializa en θ0=0, θ1=0.")

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**Caso A (baseline)**")
    alpha_a = st.number_input("α (A)", value=0.01, format="%.6f", key="alpha_a")
    iters_a = st.number_input("Iteraciones (A)", value=2000, step=100, key="iters_a")
    theta0_a = st.number_input("θ0 inicial (A)", value=0.0, key="theta0_a")
    theta1_a = st.number_input("θ1 inicial (A)", value=0.0, key="theta1_a")
    st.write("θ0 inicial y θ1 inicial editables (por defecto 0)")

with col2:
    st.markdown("**Caso B (variación 1)**")
    alpha_b = st.number_input("α (B)", value=0.001, format="%.6f", key="alpha_b")
    iters_b = st.number_input("Iteraciones (B)", value=5000, step=100, key="iters_b")
    theta0_b = st.number_input("θ0 inicial (B)", value=5.0, key="theta0_b")
    theta1_b = st.number_input("θ1 inicial (B)", value=1.0, key="theta1_b")

with col3:
    st.markdown("**Caso C (variación 2)**")
    alpha_c = st.number_input("α (C)", value=0.05, format="%.6f", key="alpha_c")
    iters_c = st.number_input("Iteraciones (C)", value=1000, step=100, key="iters_c")
    theta0_c = st.number_input("θ0 inicial (C)", value=-10.0, key="theta0_c")
    theta1_c = st.number_input("θ1 inicial (C)", value=10.0, key="theta1_c")

run_simple = st.button("Ejecutar regresión simple (3 casos)")
cases_to_run_simple = st.multiselect("Selecciona casos a ejecutar (simple)", options=["Caso A", "Caso B", "Caso C"], default=["Caso A", "Caso B", "Caso C"]) 

if run_simple:
    st.subheader("Resultados — Regresión Simple")
    experiments_simple = [
        {"name":"Caso A", "alpha":alpha_a, "iters":int(iters_a), "theta0_init":theta0_a, "theta1_init":theta1_a},
        {"name":"Caso B", "alpha":alpha_b, "iters":int(iters_b), "theta0_init":theta0_b, "theta1_init":theta1_b},
        {"name":"Caso C", "alpha":alpha_c, "iters":int(iters_c), "theta0_init":theta0_c, "theta1_init":theta1_c},
    ]

    results_simple = []
    x_range = np.linspace(np.min(x_simple), np.max(x_simple), 100)
    if _HAS_MPL:
        plt.figure(figsize=(6,4))
        plt.scatter(x_simple, y_vals, label="Datos")

    for exp in experiments_simple:
        if exp["name"] not in cases_to_run_simple:
            continue
        t0, t1, costs = gradient_descent_simple(x_simple, y_vals, exp["alpha"], exp["iters"],
                                               theta0_init=exp["theta0_init"], theta1_init=exp["theta1_init"])
        results_simple.append({
            "config": exp["name"],
            "alpha": exp["alpha"],
            "iters": exp["iters"],
            "theta0": t0,
            "theta1": t1,
            "final_cost": costs[-1] if len(costs)>0 else None,
            "costs": costs
        })

        if _HAS_MPL:
            plt.plot(x_range, t0 + t1 * x_range, label=f"{exp['name']}: y={t0:.2f}+{t1:.2f}x")

    if _HAS_MPL:
        plt.xlabel(best_predictor)
        plt.ylabel(y_col)
        plt.title("Rectas de regresión (3 configuraciones)")
        plt.legend()
        st.pyplot(plt)
    else:
        # Fallback: render dataset as dataframe and show predicted lines as separate series via st.line_chart
        st.warning("matplotlib no está disponible — mostrando fallback de resultados como tabla y gráficos simples de Streamlit.")
        # Build a small DataFrame with x_range and each prediction line
        df_lines = pd.DataFrame({best_predictor: x_range})
        for r in results_simple:
            df_lines[r['config']] = r['theta0'] + r['theta1'] * x_range
        st.line_chart(df_lines.set_index(best_predictor))


    st.subheader("Minimización del error (MSE) — Simple")
    if _HAS_MPL:
        plt.figure(figsize=(8,4))
        for r in results_simple:
            plt.plot(r["costs"], label=f"{r['config']} (α={r['alpha']})")
        plt.xlabel("Iteración")
        plt.ylabel("Costo (MSE = 1/(2m) Σ e²)")
        plt.title("Costo vs Iteraciones — Regresión Simple")
        plt.legend()
        st.pyplot(plt)
    else:
        # Fallback: show cost histories as dataframe
        costs_df = pd.DataFrame({r['config']: pd.Series(r['costs']) for r in results_simple})
        st.line_chart(costs_df)

    res_df_simple = pd.DataFrame([{
        "config": r["config"],
        "alpha": r["alpha"],
        "iters": r["iters"],
        "theta0": r["theta0"],
        "theta1": r["theta1"],
        "final_cost": r["final_cost"]
    } for r in results_simple])
    st.table(res_df_simple)


    st.session_state['results_simple'] = results_simple

    st.subheader("Probar predicción (Simple)")
    x_input = st.number_input(f"Valor de {best_predictor} para prueba", value=float(np.mean(x_simple)), key="x_input_simple")
    chosen_case_s = st.selectbox("Usar parámetros de qué caso? (simple)", options=[r["config"] for r in results_simple], key="choose_simple_case")
    picked_s = next(r for r in results_simple if r["config"]==chosen_case_s)
    y_pred_s = picked_s["theta0"] + picked_s["theta1"] * x_input
    st.write(f"Predicción y = θ0 + θ1·x  →  **{y_pred_s:.4f}** (usando {chosen_case_s})")


    preds_all = []
    for r in results_simple:
        preds_all.append({"config": r["config"], "y_pred": r["theta0"] + r["theta1"] * x_input})
    st.table(pd.DataFrame(preds_all))



#--- Segunda Parte: Regresión Lineal Múltiple (dos predictoras)----

st.markdown("---")
st.header("Parte 2 — Regresión Lineal Múltiple")


if len(feature_cols) >= 2:
    default_multi = feature_cols[:2]
else:
    default_multi = feature_cols

multi_predictors = st.multiselect("Selecciona 2 predictoras para la regresión múltiple", feature_cols, default=default_multi)
if len(multi_predictors) < 2:
    st.warning("Selecciona al menos 2 predictoras para la parte múltiple.")

st.subheader("Configuraciones (3 casos) — Múltiple")
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**Caso A (baseline)**")
    alpha_ma = st.number_input("α (MA)", value=0.05, format="%.6f", key="alpha_ma")
    iters_ma = st.number_input("Iteraciones (MA)", value=2000, step=100, key="iters_ma")
    theta_init_ma0 = st.number_input("θ0 inicial (MA)", value=0.0, key="theta_init_ma0")
    theta_init_ma1 = st.number_input("θ1 inicial (MA)", value=0.0, key="theta_init_ma1")
    theta_init_ma2 = st.number_input("θ2 inicial (MA)", value=0.0, key="theta_init_ma2")
    st.write("θ0,θ1,θ2 iniciales editables (por defecto 0)")

with col2:
    st.markdown("**Caso B (variación 1)**")
    alpha_mb = st.number_input("α (MB)", value=0.01, format="%.6f", key="alpha_mb")
    iters_mb = st.number_input("Iteraciones (MB)", value=8000, step=100, key="iters_mb")
    theta_init_mb0 = st.number_input("θ0 inicial (MB)", value=1.0, key="theta_init_mb0")
    theta_init_mb1 = st.number_input("θ1 inicial (MB)", value=1.0, key="theta_init_mb1")
    theta_init_mb2 = st.number_input("θ2 inicial (MB)", value=1.0, key="theta_init_mb2")

with col3:
    st.markdown("**Caso C (variación 2)**")
    alpha_mc = st.number_input("α (MC)", value=0.2, format="%.6f", key="alpha_mc")
    iters_mc = st.number_input("Iteraciones (MC)", value=1500, step=100, key="iters_mc")
    theta_init_mc0 = st.number_input("θ0 inicial (MC)", value=-5.0, key="theta_init_mc0")
    theta_init_mc1 = st.number_input("θ1 inicial (MC)", value=2.0, key="theta_init_mc1")
    theta_init_mc2 = st.number_input("θ2 inicial (MC)", value=2.0, key="theta_init_mc2")

run_multi = st.button("Ejecutar regresión múltiple (3 casos)")

cases_to_run_multi = st.multiselect("Selecciona casos a ejecutar (múltiple)", options=["Caso A", "Caso B", "Caso C"], default=["Caso A", "Caso B", "Caso C"], key="cases_to_run_multi")

if run_multi:
    if len(multi_predictors) < 2:
        st.error("Selecciona 2 predictoras para ejecutar la regresión múltiple.")
    else:
        X_multi = df[multi_predictors].values.astype(float)
        y_multi = df[y_col].values.astype(float)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_multi)

        experiments_multi = [
            {"name":"Caso A", "alpha":alpha_ma, "iters":int(iters_ma), "theta_init":[theta_init_ma0, theta_init_ma1, theta_init_ma2]},
            {"name":"Caso B", "alpha":alpha_mb, "iters":int(iters_mb), "theta_init":[theta_init_mb0, theta_init_mb1, theta_init_mb2]},
            {"name":"Caso C", "alpha":alpha_mc, "iters":int(iters_mc), "theta_init":[theta_init_mc0, theta_init_mc1, theta_init_mc2]},
        ]

        results_multi = []
        for exp in experiments_multi:
            if exp["name"] not in cases_to_run_multi:
                continue
            theta, costs = gradient_descent_multiple(X_scaled, y_multi, exp["alpha"], exp["iters"], theta_init=exp["theta_init"])
            results_multi.append({
                "config": exp["name"],
                "alpha": exp["alpha"],
                "iters": exp["iters"],
                "theta": theta, 
                "final_cost": costs[-1] if len(costs)>0 else None,
                "costs": costs
            })

        res_m_df = pd.DataFrame([{
            "config": r["config"],
            "alpha": r["alpha"],
            "iters": r["iters"],
            "theta0": r["theta"][0],
            "theta1": r["theta"][1],
            "theta2": r["theta"][2],
            "final_cost": r["final_cost"]
        } for r in results_multi])
        st.table(res_m_df)

        if _HAS_MPL:
            plt.figure(figsize=(8,4))
            for r in results_multi:
                plt.plot(r["costs"], label=f"{r['config']} (α={r['alpha']})")
            plt.xlabel("Iteración")
            plt.ylabel("Costo (MSE)")
            plt.title("Costo vs Iteraciones — Regresión Múltiple")
            plt.legend()
            st.pyplot(plt)
        else:
            costs_df_m = pd.DataFrame({r['config']: pd.Series(r['costs']) for r in results_multi})
            st.line_chart(costs_df_m)



