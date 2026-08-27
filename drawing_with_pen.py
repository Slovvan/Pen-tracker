import cv2
import numpy as np
import time

# --- Fonction de rappel vide nécessaire pour les trackbars ---
def nothing(x):
    pass
# ------------------------------------------------------------

load_from_disk = True
if load_from_disk:
    # Assurez-vous que 'penval.npy' contient les valeurs HSV pour la détection de l'objet/pinceau
    penval = np.load('penval.npy')

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

kernel = np.ones((5, 5), np.uint8)

# Background subtractor to ignore static background (e.g., windows)
# Initialized once lazily inside the loop to avoid changing global import behavior
bg_sub = None
border_margin = 30
min_area = 800

# Initializing the canvas on which we will draw upon
canvas = None

# Initilize x1,y1 points
x1, y1 = 0, 0

# EMA smoothing for stable trajectory
alpha = 0.25  # 0..1, lower = more smoothing (try 0.15-0.4)
sm_x, sm_y = None, None  # smoothed position

# Threshold for noise
noiseth = 800

# --- Configuration de la fenêtre et des Trackbars ---
window_name = 'Tableau Blanc Virtuel - Appuyez sur C pour effacer'
cv2.namedWindow(window_name)

# Trackbars pour la couleur (BGR)
cv2.createTrackbar('Blue', window_name, 255, 255, nothing)
cv2.createTrackbar('Green', window_name, 0, 255, nothing)
cv2.createTrackbar('Red', window_name, 0, 255, nothing)

# NOUVEAU Trackbar pour l'épaisseur du trait (taille du pinceau)
# Valeur par défaut : 4. Plage : 1 (minimum) à 20 (maximum)
cv2.createTrackbar('Epaisseur', window_name, 4, 20, nothing) 
# ---------------------------------------------------

while(1):
    _, frame = cap.read()
    frame = cv2.flip(frame, 1)
    
    # Initialize the canvas as a black image of the same size as the frame.
    if canvas is None:
        canvas = np.zeros_like(frame)

    # --- Lecture des valeurs des Trackbars ---
    # 1. Couleur (BGR)
    b = cv2.getTrackbarPos('Blue', window_name)
    g = cv2.getTrackbarPos('Green', window_name)
    r = cv2.getTrackbarPos('Red', window_name)
    draw_color = [b, g, r] 
    
    # 2. Epaisseur (doit être au moins 1)
    # On assure que l'épaisseur est d'au moins 1 pour ne pas avoir une ligne invisible.
    thickness = max(1, cv2.getTrackbarPos('Epaisseur', window_name)) 
    # ------------------------------------------

    # Convert BGR to HSV for object detection
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Load HSV range for object detection from disk
    if load_from_disk:
        lower_range = penval[0]
        upper_range = penval[1]
    else:            
        # Valeurs par défaut si non chargées
        lower_range = np.array([26, 80, 147])
        upper_range = np.array([81, 255, 255])
        
    mask = cv2.inRange(hsv, lower_range, upper_range)

    # Morphological clean up on color mask
    mask = cv2.medianBlur(mask, 5)
    mask = cv2.erode(mask, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=2)

    # Initialize background subtractor lazily
    if bg_sub is None:
        bg_sub = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=25, detectShadows=False)

    # Motion mask from background subtraction (helps ignore static windows)
    fg = bg_sub.apply(frame)
    _, fg_thresh = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)
    fg_thresh = cv2.medianBlur(fg_thresh, 5)
    fg_thresh = cv2.morphologyEx(fg_thresh, cv2.MORPH_OPEN, kernel, iterations=1)

    # Combine color mask with motion mask -> only moving colored objects remain
    combined = cv2.bitwise_and(mask, fg_thresh)

    # Ignore a small border area to avoid window/frame edges
    h, w = combined.shape
    combined[:border_margin, :] = 0
    combined[h-border_margin:, :] = 0
    combined[:, :border_margin] = 0
    combined[:, w-border_margin:] = 0

    # Final cleanup
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel, iterations=1)
    combined = cv2.dilate(combined, kernel, iterations=1)

    # Find Contours on combined mask
    contours, hierarchy = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Check for a large enough contour
    if contours and cv2.contourArea(max(contours, key=cv2.contourArea)) > min_area:
        c = max(contours, key = cv2.contourArea)
        x2, y2, w, h = cv2.boundingRect(c)

        # Calculate center point
        center_x, center_y = x2 + w//2, y2 + h//2

        # Apply EMA smoothing to stabilize trajectory
        if sm_x is None:
            sm_x, sm_y = center_x, center_y
        else:
            sm_x = alpha * center_x + (1 - alpha) * sm_x
            sm_y = alpha * center_y + (1 - alpha) * sm_y

        sm_x_int, sm_y_int = int(sm_x), int(sm_y)

        if x1 == 0 and y1 == 0:
            x1, y1 = sm_x_int, sm_y_int
        else:
            # Draw the line with selected thickness and color (using smoothed position)
            canvas = cv2.line(canvas, (x1, y1), (sm_x_int, sm_y_int), draw_color, thickness)

        # Update previous points with smoothed values
        x1, y1 = sm_x_int, sm_y_int
        # Visualize the pen on the frame
        cv2.circle(frame, (x1, y1), max(4, thickness), draw_color, -1)
    else:
        # If no object is detected, lift the virtual pen
        x1, y1 = 0, 0
        sm_x, sm_y = None, None  # Reset smoothing state when pen is lifted
        
    # Debug: show masks (color mask and combined color+motion mask)
    try:
        mask_3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        combined_3 = cv2.cvtColor(combined, cv2.COLOR_GRAY2BGR)
        debug_view = np.hstack((mask_3, combined_3))
        cv2.imshow('Masks', cv2.resize(debug_view, None, fx=0.5, fy=0.5))
    except Exception:
        # If masks are not available for some reason, ignore
        pass

    # Merge the canvas and the frame.
    final_display = cv2.add(frame, canvas)
    
    # --- Affichage de l'aperçu de la couleur et des informations ---
    h_frame, w_frame, _ = frame.shape
    rect_size = 50
    p1 = (w_frame - rect_size - 10, 10) # Coin supérieur gauche
    p2 = (w_frame - 10, 10 + rect_size) # Coin inférieur droit
    
    # Dessiner le rectangle d'aperçu de la couleur
    cv2.rectangle(final_display, p1, p2, draw_color, -1)
    cv2.rectangle(final_display, p1, p2, [0, 0, 0], 2)
    
    # Afficher les informations (Couleur et Épaisseur)
    cv2.putText(final_display, 
                f"BGR: {b}, {g}, {r}", 
                (w_frame - 300, 30), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, 
                draw_color, 
                2, 
                cv2.LINE_AA)
    
    cv2.putText(final_display, 
                f"Epaisseur: {thickness}", 
                (w_frame - 300, 60), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, 
                [255, 255, 255], # Blanc pour la lisibilité
                2, 
                cv2.LINE_AA)
    # -------------------------------------------------------------
    
    # Afficher le résultat final
    cv2.imshow(window_name, final_display)

    k = cv2.waitKey(1) & 0xFF
    if k == 27: # Touche ESC pour quitter
        break
        
    # When c is pressed clear the canvas
    if k == ord('c'):
        canvas = None
        
cv2.destroyAllWindows()
cap.release()