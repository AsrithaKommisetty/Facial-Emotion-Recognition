import cv2
from deepface import DeepFace
import time
import collections # Import collections for deque

# --- CONFIGURATION FOR CACHE ---
# Use a deque to store the last N predictions with a timestamp.
# This prevents analysis from flipping between 'happy' and 'neutral' instantly.
# Max duration for the cache in seconds
CACHE_DURATION_SECONDS = 5
emotion_cache = collections.deque()

# --- HELPER FUNCTION: ANALYZE CACHE ---
def analyze_emotion_cache(cache):
    """Analyzes the cache to find the most dominant emotion over the last N seconds."""
    
    # 1. Clean up old entries (older than CACHE_DURATION_SECONDS)
    current_time = time.time()
    while emotion_cache and (current_time - emotion_cache[0]['timestamp']) > CACHE_DURATION_SECONDS:
        emotion_cache.popleft() # Remove the oldest entry
        
    if not cache:
        return "Analyzing..." # No data in cache yet

    # 2. Count the frequency of each emotion in the current cache
    emotion_counts = {}
    for entry in cache:
        emotion = entry['emotion']
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1

    # 3. Find the most frequent emotion (the dominant emotion over the time window)
    dominant_emotion = max(emotion_counts, key=emotion_counts.get)
    
    # Calculate confidence percentage for presentation
    total_samples = len(cache)
    confidence = (emotion_counts[dominant_emotion] / total_samples) * 100
    
    return f"{dominant_emotion} ({confidence:.1f}%)"


# --- MAIN VIDEO LOOP ---
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 1. Perform DeepFace Analysis (Can be resource-intensive)
    try:
        # NOTE: DeepFace.analyze is resource heavy. 
        # For better performance, you might analyze only every N frames.
        
        analysis_result = DeepFace.analyze(
            frame, 
            actions=['emotion'], 
            enforce_detection=False,
            # Suppress console output for cleaner real-time display
            silent=True
        )
        
        # Extract instantaneous emotion and current time
        instantaneous_emotion = analysis_result[0]['dominant_emotion']
        
        # Add the new observation to the cache
        new_entry = {
            'emotion': instantaneous_emotion,
            'timestamp': time.time()
        }
        emotion_cache.append(new_entry)

    except Exception as e:
        # Use the cache analysis to maintain display even if face detection momentarily fails
        pass 
        
    # 2. Analyze the Cache for Stable Emotion
    stable_emotion_display = analyze_emotion_cache(emotion_cache)

    # 3. Display Results on the Frame
    cv2.putText(frame,
                f'INSTANT: {instantaneous_emotion if "instantaneous_emotion" in locals() else "..."}',
                (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0), # Cyan for instant
                2)
                
    cv2.putText(frame,
                f'STABLE (Last {CACHE_DURATION_SECONDS}s): {stable_emotion_display}',
                (50, 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0), # Green for stable
                2)

    cv2.imshow('Facial Emotion Recognition with Cache', frame)

    # Quit mechanism
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# --- CLEANUP ---
cap.release()
cv2.destroyAllWindows()