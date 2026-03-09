import mediapipe as mp
try:
    print(mp.solutions.pose)
    print("Mediapipe works!")
except AttributeError as e:
    print(f"Error persists: {e}")