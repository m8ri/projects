
import cv2
import streamlit as st 
from PIL import Image
import numpy as np 
from detector import analyze_frame

st.set_page_config(page_title="Emotion Detector", page_icon="🎭",layout='wide')

st.title("🎭 Real-time Emotion Detector")
st.caption("Detects facial emotions live from your webcam using DeepFace + OpenCV")

col1,col2=st.columns([3,1])

with col1:
    run = st.toggle("start webcam",value=False)
    frame_box = st.empty()     #placeholder for video frames
    
with col2:
    st.subheader("Last detected")
    emotion_box = st.empty()
    confidence_box = st.empty() 
    st.divider()
    st.caption("Emotions tracked")
    history_box = st.empty()
    
emotion_history = {}

if run:
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    
    if not cap.isOpened():
        st.error("Could not open webcam.Check permissions.")
    else:
        while run:
            ret,frame=cap.read()
            if not ret:
                break
            
            annotated,detections= analyze_frame(frame)
            
            #convert BGR -> RGB for streamlit
            rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
            frame_box.image(rgb,channels="RGB",use_column_width=True)
            
            if detections:
                top = detections[0]
                emotion_box.metric("Emotion", top["emotion"].capitalize())
                confidence_box.metric("Confidence",f"{top['confidence']}%")
                
                # Update running history count
                e = top['emotion']
                emotion_history[e] = emotion_history.get(e,0) + 1
                history_box.bar_chart(emotion_history,height=100)
                
        cap.release()
else:
    frame_box.info("Toggle 'Start webcam' above to begin.")                