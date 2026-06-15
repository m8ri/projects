

import cv2
from deepface import DeepFace

EMOJI_MAP ={
    'happy': '😄',
    'sad': "😢",
    'angry': "😠",
    'surprise':"😲",
    "fear":     "😨",
    "disgust":  "🤢",
    "neutral":  "😐",
}

def analyze_frame(frame):
    """
    Takes a BGR frame from OpenCV
    Returns the frame with bounding boxes + labels drawn,
    and a list of detected emotion dicts.
    """
    results=[]
    try:
        analyses=DeepFace.analyze(
            frame,
            actions=['emotion'],
            enforce_detection=False,    #don't crash if no face found
            detector_backend='opencv',   #fast & reliable
        )
        # DeepFace returns a list(one dict per face)
        if isinstance(analyses,dict):
            analyses = [analyses]
            
        for face in analyses:
            emotion = face['dominant_emotion']
            region =face['region']         # x,y,w,h
            confidence = face['emotion'][emotion]
            
            x,y,w,h=region['x'],region['y'],region['w'],region['h']
            emoji=EMOJI_MAP.get(emotion,'')
            label=f'{emoji} {emotion.capitalize()} ({confidence:.0f}%)'
            
            #Draw rectangle around face
            cv2.rectangle(frame,(x,y),(x+w,y+h),(99,225,175),2)
            
            #background bar for text
            cv2.rectangle(frame,(x,y-30),(x+w,y),(99,225,175),-1)
            
            #Put text on the bar
            cv2.putText(
                frame,label,
                (x+4,y-8),
                cv2.FONT_HERSHEY_SIMPLEX,0.55,
                (20,20,20), 1, cv2.LINE_AA,
            )
            results.append({"emotion":emotion,"confidence":round(confidence,1)})
            
    except Exception:
        pass        # no face detected or model error -just skip the frame
    return frame,results