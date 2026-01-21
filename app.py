import streamlit as st
import joblib
import pickle
import re
import numpy as np
import requests
import tempfile
import os

# 🔑 PEGA TUS ENLACES AQUÍ (reemplaza los de ejemplo)
URL_MODELO = "https://drive.google.com/uc?export=download&id=TU_ID_MODELO"
URL_VECTORIZADOR = "https://drive.google.com/uc?export=download&id=TU_ID_VECTORIZADOR"

@st.cache_resource
def cargar_modelo():
    try:
        # Descargar modelo
        response = requests.get(URL_MODELO)
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(response.content)
            modelo = joblib.load(tmp.name)
        os.unlink(tmp.name)

        # Descargar vectorizador
        response = requests.get(URL_VECTORIZADOR)
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(response.content)
            vectorizador = pickle.load(tmp)
        os.unlink(tmp.name)

        return modelo, vectorizador
    except Exception as e:
        st.error(f"❌ Error al cargar modelos: {str(e)}")
        st.stop()

def limpiar_texto_avanzado(texto):
    texto = texto.lower()
    texto = re.sub(r'[^a-z0-9\sáéíóúñ]', ' ', texto)
    texto = re.sub(r'\b\d{1,2}\b', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    
    stopwords_legales = {
        'artículo', 'ley', 'decreto', 'número', 'inciso', 'literal',
        'apartado', 'párrafo', 'capítulo', 'título', 'de', 'la', 'el',
        'en', 'y', 'a', 'que', 'por', 'con', 'para', 'del', 'los'
    }
    
    palabras = texto.split()
    palabras_filtradas = [
        p for p in palabras 
        if p not in stopwords_legales and len(p) > 2
    ]
    
    return ' '.join(palabras_filtradas).strip()

# APP
st.title("⚖️ Clasificador Legal AI")
texto = st.text_area("Pega aquí tu documento legal:")

if st.button("🔍 Clasificar"):
    if not texto.strip():
        st.warning("⚠️ Por favor, ingresa un texto.")
    else:
        try:
            modelo, vectorizador = cargar_modelo()
            texto_limpio = limpiar_texto_avanzado(texto)
            
            if len(texto_limpio.split()) < 3:
                st.error("❌ Texto demasiado corto")
            else:
                X = vectorizador.transform([texto_limpio])
                pred = modelo.predict(X)[0]
                
                clases = {
                    0: "Caso Legal",
                    1: "Estatuto Legal",
                    2: "Documento Laboral",
                    3: "Documento Mercantil"
                }
                resultado = clases.get(pred, "Desconocido")
                st.success(f"✅ **Resultado:** {resultado}")
                
        except Exception as e:
            st.error(f"⚠️ Error: {str(e)}")