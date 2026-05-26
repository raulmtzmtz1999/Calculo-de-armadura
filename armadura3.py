import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- Configuración de la interfaz ---
st.set_page_config(layout="wide", page_title="Análisis de Armaduras")

st.title("🏗️ Análisis de Armaduras - Método de Rigideces")
st.markdown("Cálculo paso a paso mostrando todas las matrices involucradas en el método: $[A]$, $[k]$, $[K]$, $\{F\}$, $\{d\}$ y $\{P\}$.")

# --- Datos por Defecto (Corregidos con base en tu ejercicio) ---
df_nodos_def = pd.DataFrame({
    "Nodo": [1, 2, 3, 4],
    "X (mm)": [0.0, 0.0, 4000.0, 4000.0],
    "Y (mm)": [0.0, 3000.0, 3000.0, 0.0]
})

df_elem_def = pd.DataFrame({
    "Elemento": [1, 2, 3, 4, 5],
    "Nodo i": [1, 2, 1, 1, 2],
    "Nodo j": [4, 3, 2, 3, 4],
    "A (mm2)": [500.0, 500.0, 500.0, 500.0, 500.0],
    "E (MPa)": [200000.0, 200000.0, 200000.0, 200000.0, 200000.0]
})

df_apoyos_def = pd.DataFrame({
    "Nodo": [3, 4],
    "Fijo en X": [True, True],
    "Fijo en Y": [True, True]
})

# --- CORRECCIÓN APLICADA AQUÍ ---
df_cargas_def = pd.DataFrame({
    "Nodo": [1, 2],
    "Fx (N)": [50000.0, 50000.0],
    "Fy (N)": [0.0, -80000.0]  # Nodo 1 = 0.0, Nodo 2 = -80000.0
})

# --- Interfaz de Entrada de Datos ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Coordenadas de Nodos")
    df_nodos = st.data_editor(df_nodos_def, num_rows="dynamic", key="nodos")
    
    st.subheader("3. Apoyos (Restricciones)")
    df_apoyos = st.data_editor(df_apoyos_def, num_rows="dynamic", key="apoyos")

with col2:
    st.subheader("2. Propiedades de Elementos (Conectividad)")
    df_elem = st.data_editor(df_elem_def, num_rows="dynamic", key="elem")
    
    st.subheader("4. Cargas Nodales")
    df_cargas = st.data_editor(df_cargas_def, num_rows="dynamic", key="cargas")

# --- Motor de Cálculo ---
if st.button("🚀 Calcular Armadura", type="primary"):
    try:
        st.divider()
        st.header("Resultados y Procedimiento Paso a Paso")
        
        # 1. Procesar Geometría y Grados de Libertad (GDL)
        nodos_dict = df_nodos.set_index("Nodo").to_dict("index")
        
        gdl_map = {}
        gdl_libres = 0
        nombres_gdl = []
        
        apoyos_dict = df_apoyos.set_index("Nodo").to_dict("index")
        
        for nodo in df_nodos["Nodo"]:
            gdl_map[nodo] = {'x': -1, 'y': -1}
            es_apoyo_x = apoyos_dict.get(nodo, {}).get("Fijo en X", False)
            es_apoyo_y = apoyos_dict.get(nodo, {}).get("Fijo en Y", False)
            
            if not es_apoyo_x:
                gdl_map[nodo]['x'] = gdl_libres
                nombres_gdl.append(f"dx_{nodo}")
                gdl_libres += 1
            if not es_apoyo_y:
                gdl_map[nodo]['y'] = gdl_libres
                nombres_gdl.append(f"dy_{nodo}")
                gdl_libres += 1

        num_elem = len(df_elem)
        
        # 2. Ensamblar Matriz Cinemática [A] y Matriz Constitutiva [k] local
        A = np.zeros((num_elem, gdl_libres))
        k_local = np.zeros((num_elem, num_elem))
        nombres_elem = []

        for idx, row in df_elem.iterrows():
            elem_id = int(row["Elemento"])
            ni = int(row["Nodo i"])
            nj = int(row["Nodo j"])
            Area = row["A (mm2)"]
            E = row["E (MPa)"]
            nombres_elem.append(f"e_{elem_id}")
            
            xi, yi = nodos_dict[ni]["X (mm)"], nodos_dict[ni]["Y (mm)"]
            xj, yj = nodos_dict[nj]["X (mm)"], nodos_dict[nj]["Y (mm)"]
            
            dx = xj - xi
            dy = yj - yi
            L = np.hypot(dx, dy)
            c = dx / L
            s = dy / L
            
            # Rigidez axial de la barra (EA/L)
            k_local[idx, idx] = (E * Area) / L
            
            # Llenar matriz [A]
            idx_ni_x, idx_ni_y = gdl_map[ni]['x'], gdl_map[ni]['y']
            idx_nj_x, idx_nj_y = gdl_map[nj]['x'], gdl_map[nj]['y']
            
            if idx_ni_x != -1: A[idx, idx_ni_x] = -c
            if idx_ni_y != -1: A[idx, idx_ni_y] = -s
            if idx_nj_x != -1: A[idx, idx_nj_x] = c
            if idx_nj_y != -1: A[idx, idx_nj_y] = s

        # 3. Ensamblar Matriz de Rigidez Global [K]
        K = A.T @ k_local @ A
        
        # 4. Vector de Fuerzas [F]
        F = np.zeros((gdl_libres, 1))
        cargas_dict = df_cargas.set_index("Nodo").to_dict("index")
        for nodo, cargas in cargas_dict.items():
            if gdl_map[nodo]['x'] != -1: F[gdl_map[nodo]['x'], 0] = cargas.get("Fx (N)", 0)
            if gdl_map[nodo]['y'] != -1: F[gdl_map[nodo]['y'], 0] = cargas.get("Fy (N)", 0)

        # 5. Resolver Sistema
        d = np.linalg.solve(K, F)
        e = A @ d
        P = k_local @ e

        # --- Visualización de Procedimiento ---
        st.subheader("Paso 1: Matrices Iniciales")
        c1, c2 = st.columns(2)
        with c1:
            st.write("**Matriz Cinemática $[A]$:**")
            st.dataframe(pd.DataFrame(A, index=nombres_elem, columns=nombres_gdl).style.format("{:.3f}"))
        with c2:
            st.write("**Matriz Constitutiva $[k]$ (N/mm):**")
            st.caption("Matriz diagonal con las rigideces $EA/L$ de cada barra")
            st.dataframe(pd.DataFrame(k_local, index=nombres_elem, columns=nombres_elem).style.format("{:.1f}"))

        st.subheader("Paso 2: Ensamblaje Global y Fuerzas")
        c3, c4 = st.columns(2)
        with c3:
            st.write("**Matriz de Rigidez Global $[K] = [A]^T [k] [A]$:**")
            st.dataframe(pd.DataFrame(K, index=nombres_gdl, columns=nombres_gdl).style.format("{:.1f}"))
        with c4:
            st.write("**Vector de Fuerzas Externas $\{F\}$ (N):**")
            st.dataframe(pd.DataFrame(F, index=nombres_gdl, columns=["Fuerza"]).style.format("{:.1f}"))

        st.subheader("Paso 3: Solución")
        c5, c6 = st.columns(2)
        with c5:
            st.write("**Desplazamientos Nodales $\{d\} = [K]^{-1} \{F\}$ (mm):**")
            df_d = pd.DataFrame(d, index=nombres_gdl, columns=["Desplazamiento"])
            st.dataframe(df_d.style.format("{:.4f}"))
            
        with c6:
            st.write("**Fuerzas Axiales $\{P\} = [k] [A] \{d\}$ (N):**")
            st.caption("*(+) Tensión, (-) Compresión*")
            df_P = pd.DataFrame(P, index=nombres_elem, columns=["Fuerza Axial"])
            st.dataframe(df_P.style.format("{:.2f}"))

        # --- Gráfica de la Armadura ---
        st.divider()
        st.subheader("Gráfica de Deformación y Esfuerzos")
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Encontrar desplazamientos para graficar
        nodos_def = {}
        factor_escala = 20 # Escala para hacer visible la deformación
        
        for nodo in df_nodos["Nodo"]:
            x, y = nodos_dict[nodo]["X (mm)"], nodos_dict[nodo]["Y (mm)"]
            dx = d[gdl_map[nodo]['x'], 0] if gdl_map[nodo]['x'] != -1 else 0
            dy = d[gdl_map[nodo]['y'], 0] if gdl_map[nodo]['y'] != -1 else 0
            nodos_def[nodo] = (x + dx * factor_escala, y + dy * factor_escala)

        # Dibujar barras
        for idx, row in df_elem.iterrows():
            ni, nj = int(row["Nodo i"]), int(row["Nodo j"])
            x_orig = [nodos_dict[ni]["X (mm)"], nodos_dict[nj]["X (mm)"]]
            y_orig = [nodos_dict[ni]["Y (mm)"], nodos_dict[nj]["Y (mm)"]]
            
            x_def = [nodos_def[ni][0], nodos_def[nj][0]]
            y_def = [nodos_def[ni][1], nodos_def[nj][1]]
            
            fuerza = P[idx, 0]
            color = 'red' if fuerza > 0.01 else 'blue' if fuerza < -0.01 else 'gray'
            
            # Original
            ax.plot(x_orig, y_orig, 'k--', alpha=0.3)
            # Deformado
            ax.plot(x_def, y_def, color=color, linewidth=2.5, marker='o')
            
            # Etiqueta de fuerza
            mid_x, mid_y = np.mean(x_def), np.mean(y_def)
            ax.text(mid_x, mid_y, f"{fuerza/1000:.1f} kN", color=color, 
                    fontsize=9, ha='center', va='bottom')

        ax.set_aspect('equal', adjustable='box')
        ax.set_title("Estructura Original (Gris) vs Deformada (Rojo=Tensión, Azul=Compresión)")
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.grid(True, linestyle=':', alpha=0.6)
        
        st.pyplot(fig)

    except Exception as e:
        st.error(f"Error en el cálculo. Verifica que la estructura sea estable y los datos correctos. Detalle: {e}")