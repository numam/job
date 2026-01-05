import streamlit as st
import torch
import json
import numpy as np
from transformers import BertTokenizer, BertForSequenceClassification
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
import pickle
from tensorflow import keras
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# Konfigurasi halaman
st.set_page_config(
    page_title="Klasifikasi Lowongan Pekerjaan",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Custom
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem 0;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .stTextArea textarea {
        border: 2px solid #667eea;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# Load model dan konfigurasi
@st.cache_resource
def load_models():
    models = {}
    
    try:
        # Load BERT
        with open('src/bert/config.json', 'r') as f:
            bert_config = json.load(f)
        bert_tokenizer = BertTokenizer.from_pretrained('src/bert')
        bert_model = BertForSequenceClassification.from_pretrained('src/bert')
        models['bert'] = {
            'model': bert_model,
            'tokenizer': bert_tokenizer,
            'config': bert_config
        }
    except Exception as e:
        st.warning(f"BERT model tidak dapat dimuat: {e}")
    
    try:
        # Load DistilBERT
        with open('src/distilbert/config.json', 'r') as f:
            distilbert_config = json.load(f)
        distilbert_tokenizer = DistilBertTokenizer.from_pretrained('src/distilbert')
        distilbert_model = DistilBertForSequenceClassification.from_pretrained('src/distilbert')
        models['distilbert'] = {
            'model': distilbert_model,
            'tokenizer': distilbert_tokenizer,
            'config': distilbert_config
        }
    except Exception as e:
        st.warning(f"DistilBERT model tidak dapat dimuat: {e}")
    
    try:
        # Load LSTM
        with open('src/lstm/tokenizer.pkl', 'rb') as f:
            lstm_tokenizer = pickle.load(f)
        lstm_model = keras.models.load_model('src/lstm/lstm.h5')
        models['lstm'] = {
            'model': lstm_model,
            'tokenizer': lstm_tokenizer
        }
    except Exception as e:
        st.warning(f"LSTM model tidak dapat dimuat: {e}")
    
    return models

# Load label mapping (sesuaikan dengan dataset Anda)
def get_label_mapping():
    # Contoh label - sesuaikan dengan kategori pekerjaan Anda
    return {
        0: "IT & Software",
        1: "Healthcare",
        2: "Finance",
        3: "Education",
        4: "Marketing",
        5: "Engineering",
        6: "Sales",
        7: "Customer Service"
    }

# Fungsi prediksi BERT
def predict_bert(text, models):
    model_data = models['bert']
    tokenizer = model_data['tokenizer']
    model = model_data['model']
    
    model.eval()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()
    
    return predicted_class, confidence, probabilities[0].numpy()

# Fungsi prediksi DistilBERT
def predict_distilbert(text, models):
    model_data = models['distilbert']
    tokenizer = model_data['tokenizer']
    model = model_data['model']
    
    model.eval()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][predicted_class].item()
    
    return predicted_class, confidence, probabilities[0].numpy()

# Fungsi prediksi LSTM
def predict_lstm(text, models):
    model_data = models['lstm']
    tokenizer = model_data['tokenizer']
    model = model_data['model']
    
    # Tokenize dan pad
    sequence = tokenizer.texts_to_sequences([text])
    padded = keras.preprocessing.sequence.pad_sequences(sequence, maxlen=200)
    
    # Prediksi
    prediction = model.predict(padded, verbose=0)
    predicted_class = np.argmax(prediction, axis=1)[0]
    confidence = prediction[0][predicted_class]
    
    return predicted_class, confidence, prediction[0]

# Main App
def main():
    st.markdown('<h1 class="main-header">💼 Klasifikasi Lowongan Pekerjaan</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Sistem Klasifikasi Otomatis Menggunakan Deep Learning</p>', unsafe_allow_html=True)
    
    # Load models
    with st.spinner('Loading models...'):
        models = load_models()
    
    if not models:
        st.error("Tidak ada model yang berhasil dimuat. Pastikan file model tersedia.")
        return
    
    label_mapping = get_label_mapping()
    
    # Sidebar
    st.sidebar.title("⚙️ Pengaturan")
    menu = st.sidebar.radio(
        "Pilih Menu:",
        ["🔍 Klasifikasi", "📊 Perbandingan Model", "ℹ️ Informasi"]
    )
    
    if menu == "🔍 Klasifikasi":
        st.header("🔍 Klasifikasi Lowongan Pekerjaan")
        
        # Tentukan model terbaik (contoh: BERT)
        best_model = st.sidebar.selectbox(
            "Pilih Model untuk Klasifikasi:",
            list(models.keys()),
            index=0
        )
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Input Deskripsi Pekerjaan")
            job_description = st.text_area(
                "Masukkan deskripsi lowongan pekerjaan:",
                height=250,
                placeholder="Contoh: We are looking for a software engineer with experience in Python, Machine Learning, and web development..."
            )
            
            classify_btn = st.button("🚀 Klasifikasi", type="primary", use_container_width=True)
        
        with col2:
            st.subheader("Contoh Input")
            example = st.selectbox(
                "Pilih contoh:",
                [
                    "Pilih contoh...",
                    "Software Engineer",
                    "Nurse",
                    "Financial Analyst"
                ]
            )
            
            examples = {
                "Software Engineer": "We are seeking a talented Software Engineer to join our team. Requirements include 3+ years of experience in Python, JavaScript, and React. Experience with cloud platforms (AWS, Azure) is a plus.",
                "Nurse": "Hospital seeking experienced Registered Nurse for ICU department. Must have valid nursing license, BLS certification, and at least 2 years of critical care experience.",
                "Financial Analyst": "Looking for Financial Analyst to perform financial planning, analysis, and reporting. Strong skills in Excel, financial modeling, and data analysis required. CFA certification preferred."
            }
            
            if example != "Pilih contoh...":
                if st.button("Gunakan Contoh"):
                    st.session_state.example_text = examples[example]
        
        if 'example_text' in st.session_state:
            job_description = st.session_state.example_text
            del st.session_state.example_text
            st.rerun()
        
        if classify_btn and job_description:
            with st.spinner(f'Mengklasifikasi dengan model {best_model.upper()}...'):
                try:
                    if best_model == 'bert':
                        pred_class, confidence, probs = predict_bert(job_description, models)
                    elif best_model == 'distilbert':
                        pred_class, confidence, probs = predict_distilbert(job_description, models)
                    else:
                        pred_class, confidence, probs = predict_lstm(job_description, models)
                    
                    predicted_label = label_mapping.get(pred_class, "Unknown")
                    
                    st.success("✅ Klasifikasi Selesai!")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3>Kategori</h3>
                            <h2>{predicted_label}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col2:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3>Confidence</h3>
                            <h2>{confidence*100:.2f}%</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    with col3:
                        st.markdown(f"""
                        <div class="metric-card">
                            <h3>Model</h3>
                            <h2>{best_model.upper()}</h2>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    st.subheader("📊 Distribusi Probabilitas")
                    
                    # Buat dataframe untuk probabilitas
                    prob_df = pd.DataFrame({
                        'Kategori': [label_mapping.get(i, f"Class {i}") for i in range(len(probs))],
                        'Probabilitas': probs * 100
                    })
                    prob_df = prob_df.sort_values('Probabilitas', ascending=True)
                    
                    # Plot horizontal bar chart
                    fig = px.bar(prob_df, x='Probabilitas', y='Kategori', orientation='h',
                                color='Probabilitas', color_continuous_scale='Viridis',
                                labels={'Probabilitas': 'Probabilitas (%)'},
                                title='Probabilitas per Kategori')
                    fig.update_layout(showlegend=False, height=400)
                    st.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error saat klasifikasi: {e}")
    
    elif menu == "📊 Perbandingan Model":
        st.header("📊 Perbandingan Performa Model")
        
        job_description = st.text_area(
            "Masukkan deskripsi lowongan pekerjaan untuk perbandingan:",
            height=200,
            placeholder="Masukkan deskripsi pekerjaan di sini..."
        )
        
        compare_btn = st.button("🔄 Bandingkan Model", type="primary", use_container_width=True)
        
        if compare_btn and job_description:
            st.subheader("Hasil Perbandingan")
            
            results = []
            
            for model_name in models.keys():
                with st.spinner(f'Testing {model_name.upper()}...'):
                    try:
                        if model_name == 'bert':
                            pred_class, confidence, _ = predict_bert(job_description, models)
                        elif model_name == 'distilbert':
                            pred_class, confidence, _ = predict_distilbert(job_description, models)
                        else:
                            pred_class, confidence, _ = predict_lstm(job_description, models)
                        
                        results.append({
                            'Model': model_name.upper(),
                            'Prediksi': label_mapping.get(pred_class, "Unknown"),
                            'Confidence': f"{confidence*100:.2f}%",
                            'Confidence_Value': confidence
                        })
                    except Exception as e:
                        st.warning(f"Error pada {model_name}: {e}")
            
            if results:
                # Tampilkan tabel
                df_results = pd.DataFrame(results)
                st.dataframe(df_results[['Model', 'Prediksi', 'Confidence']], use_container_width=True)
                
                # Plot perbandingan confidence
                fig = px.bar(df_results, x='Model', y='Confidence_Value', 
                            color='Model', text='Confidence',
                            labels={'Confidence_Value': 'Confidence Score'},
                            title='Perbandingan Confidence Score antar Model')
                fig.update_traces(textposition='outside')
                fig.update_layout(showlegend=False, yaxis_range=[0, 1])
                st.plotly_chart(fig, use_container_width=True)
                
                # Rekomendasi model terbaik
                best = max(results, key=lambda x: x['Confidence_Value'])
                st.success(f"🏆 Model terbaik untuk input ini: **{best['Model']}** dengan confidence **{best['Confidence']}**")
    
    else:  # Informasi
        st.header("ℹ️ Informasi Aplikasi")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("📖 Tentang Aplikasi")
            st.write("""
            Aplikasi ini menggunakan tiga model Deep Learning untuk mengklasifikasikan 
            lowongan pekerjaan ke dalam berbagai kategori:
            
            1. **BERT** - Bidirectional Encoder Representations from Transformers
            2. **DistilBERT** - Versi ringan dari BERT
            3. **LSTM** - Long Short-Term Memory Network
            
            Aplikasi ini dapat membantu dalam:
            - Otomasi kategorisasi lowongan pekerjaan
            - Analisis tren pasar kerja
            - Rekomendasi pekerjaan
            """)
        
        with col2:
            st.subheader("🎯 Kategori Pekerjaan")
            categories = list(label_mapping.values())
            for i, cat in enumerate(categories, 1):
                st.write(f"{i}. {cat}")
        
        st.subheader("🔧 Model yang Digunakan")
        
        tab1, tab2, tab3 = st.tabs(["BERT", "DistilBERT", "LSTM"])
        
        with tab1:
            st.write("""
            **BERT (Bidirectional Encoder Representations from Transformers)**
            - Arsitektur: Transformer-based
            - Kelebihan: Pemahaman konteks yang sangat baik
            - Parameter: ~110M
            - Cocok untuk: Teks panjang dan kompleks
            """)
        
        with tab2:
            st.write("""
            **DistilBERT**
            - Arsitektur: Distilled version of BERT
            - Kelebihan: Lebih cepat, memori lebih efisien
            - Parameter: ~66M (40% lebih kecil dari BERT)
            - Performa: 97% dari BERT dengan 60% kecepatan lebih tinggi
            """)
        
        with tab3:
            st.write("""
            **LSTM (Long Short-Term Memory)**
            - Arsitektur: Recurrent Neural Network
            - Kelebihan: Efisien untuk sequential data
            - Parameter: Dapat disesuaikan
            - Cocok untuk: Dataset lebih kecil
            """)
        
        st.subheader("👨‍💻 Cara Penggunaan")
        st.write("""
        1. Pilih menu **Klasifikasi** untuk mengklasifikasi satu lowongan
        2. Masukkan deskripsi pekerjaan pada text area
        3. Klik tombol **Klasifikasi**
        4. Lihat hasil prediksi dan confidence score
        5. Gunakan menu **Perbandingan Model** untuk membandingkan ketiga model
        """)

if __name__ == "__main__":
    main()