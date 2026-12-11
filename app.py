
import streamlit as st
import numpy as np
import librosa
import joblib

# بارگذاری مدل
model = joblib.load("voice_model.pkl")

st.title("تشخیص جنسیت از صدا 🎙️")

# آپلود فایل صوتی
audio_file = st.file_uploader("فایل صوتی را آپلود کنید", type=["wav", "mp3"])

if audio_file:

    st.audio(audio_file)

    if st.button("پیش‌بینی"):

        with st.spinner("در حال تحلیل فایل صوتی..."):

            file , sr = librosa.load(audio_file)

            mfcc = librosa.feature.mfcc(y=file,sr=sr,n_mfcc=20)
            rms = librosa.feature.rms(y=file)
            zcr = librosa.feature.zero_crossing_rate(y=file)
           
            mean_mfcc = np.mean(mfcc,axis=1)
            mean_rms = np.mean(rms)
            mean_zcr = np.mean(zcr)
           
            std_mfcc = np.std(mfcc,axis=1)
            std_rms = np.std(rms)
            std_zcr = np.std(zcr)    
           
            table = np.hstack([mean_mfcc, mean_rms, mean_zcr, std_mfcc, std_rms, std_zcr])
            features = table.reshape(1, -1)

            # پیش‌بینی مدل
            prediction = model.predict(features)

            result = np.ravel(prediction)[0]

        st.success(f"نتیجه پیش‌بینی: {result}")
