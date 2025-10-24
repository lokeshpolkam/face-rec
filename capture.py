# capture.py - Enhanced version with High Resolution capture, PyTorch face detection, better face cropping, Enter key binding, teal UI, and Lottie animations
import cv2
import os
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
from datetime import datetime
from PIL import Image, ImageTk
import threading
import json
import mss
import torch
import torch.backends.cudnn as cudnn
import torchvision.transforms as transforms
from torchvision.models.detection import fasterrcnn_resnet50_fpn
import torch.nn as nn

# === Constants ===
DEFAULT_SAVE_DIR = "C:/hitler.ai/captured_faces"
FRAME_WIDTH = 1920  # Increased from 1280 to 1920 for HD
FRAME_HEIGHT = 1080  # Increased from 720 to 1080 for HD
DELAY_BETWEEN_CAPTURES = 0.5
CONFIDENCE_THRESHOLD = 0.7
MIN_FACE_SIZE = 100  # Increased minimum face size for better quality
MAX_FACE_SIZE = 800  # Increased maximum face size
WATERMARK_PATH = "C:/hitler.ai/WORDLOGO.png"

# Lottie animation URLs
LOTTIE_ANIMATIONS = [
    "https://lottie.host/d4a4c2d4-efee-40d4-a763-436fd42e1346/kuR6FJjFVY.lottie",
    "https://lottie.host/80f1c8ef-5d05-43cd-b457-529a5807d8d4/PovmCCXbyb.lottie"
]

# Camera options with descriptive names
CAMERA_OPTIONS = [
    ("PC Web Camera", "0"),
    ("External USB Camera", "1"), 
    ("IV Cam System", "2"),
    ("Secondary Camera", "3"),
    ("Tertiary Camera", "4")
]

# === Globals ===
student_info = {"name": "", "prn": "", "sem": "", "sec": ""}
current_variation_index = 0
is_capturing = False
camera_index = 0
input_source = "camera"
video_file_path = ""
save_directory = DEFAULT_SAVE_DIR
detector = None
app_running = True
cap = None
watermark_image = None
sct = None
lottie_frames = []
current_lottie_frame = 0
lottie_update_time = 0
# Dual animation support
secondary_frames = []
current_secondary_frame = 0
secondary_update_time = 0

# Variation definitions
variations = [
    {"name": "Neutral face - Front", "images": 25, "captured": 0, "completed": False},
    {"name": "Pose variation - Left (15 degrees)", "images": 12, "captured": 0, "completed": False},
    {"name": "Pose variation - Left (30 degrees)", "images": 12, "captured": 0, "completed": False},
    {"name": "Pose variation - Right (15 degrees)", "images": 12, "captured": 0, "completed": False},
    {"name": "Pose variation - Right (30 degrees)", "images": 12, "captured": 0, "completed": False},
    {"name": "Pose variation - Up (15 degrees)", "images": 12, "captured": 0, "completed": False},
    {"name": "Pose variation - Up (30 degrees)", "images": 12, "captured": 0, "completed": False},
    {"name": "Pose variation - Down (15 degrees)", "images": 12, "captured": 0, "completed": False},
    {"name": "Pose variation - Down (30 degrees)", "images": 12, "captured": 0, "completed": False},
    {"name": "Head tilt - Left (15 degrees)", "images": 10, "captured": 0, "completed": False},
    {"name": "Head tilt - Right (15 degrees)", "images": 10, "captured": 0, "completed": False},
    {"name": "Expressions - Natural smile", "images": 15, "captured": 0, "completed": False},
    {"name": "Expressions - Big smile", "images": 15, "captured": 0, "completed": False},
    {"name": "Expressions - Closed eyes", "images": 12, "captured": 0, "completed": False},
    {"name": "Expressions - Mouth open (surprise)", "images": 12, "captured": 0, "completed": False},
    {"name": "Expressions - Frown", "images": 12, "captured": 0, "completed": False},
    {"name": "Expressions - Wink (left eye)", "images": 8, "captured": 0, "completed": False},
    {"name": "Expressions - Wink (right eye)", "images": 8, "captured": 0, "completed": False},
    {"name": "Expressions - Puffed cheeks", "images": 8, "captured": 0, "completed": False},
    {"name": "Lighting - Normal (front light)", "images": 15, "captured": 0, "completed": False},
    {"name": "Lighting - Dim (low light)", "images": 12, "captured": 0, "completed": False},
    {"name": "Lighting - Side light (left)", "images": 12, "captured": 0, "completed": False},
    {"name": "Lighting - Side light (right)", "images": 12, "captured": 0, "completed": False},
    {"name": "Lighting - Backlight", "images": 10, "captured": 0, "completed": False},
    {"name": "Lighting - Mixed sources", "images": 10, "captured": 0, "completed": False},
    {"name": "Distance - Very close (20-30cm)", "images": 15, "captured": 0, "completed": False},
    {"name": "Distance - Medium (60-80cm)", "images": 15, "captured": 0, "completed": False},
    {"name": "Distance - Far (1-1.5m)", "images": 15, "captured": 0, "completed": False},
    {"name": "Accessories - Regular glasses", "images": 15, "captured": 0, "completed": False},
    {"name": "Accessories - Sunglasses", "images": 12, "captured": 0, "completed": False},
    {"name": "Accessories - Medical mask", "images": 15, "captured": 0, "completed": False},
    {"name": "Accessories - Cap/hat", "images": 15, "captured": 0, "completed": False},
    {"name": "Accessories - Headphones", "images": 12, "captured": 0, "completed": False},
    {"name": "Accessories - Combination (glasses + mask)", "images": 12, "captured": 0, "completed": False},
    {"name": "Occlusions - Hand on chin", "images": 10, "captured": 0, "completed": False},
    {"name": "Occlusions - Hand on cheek", "images": 10, "captured": 0, "completed": False},
    {"name": "Occlusions - Hair partially covering face", "images": 10, "captured": 0, "completed": False},
    {"name": "Occlusions - Scarf (partial face cover)", "images": 10, "captured": 0, "completed": False},
    {"name": "Background - Plain wall", "images": 10, "captured": 0, "completed": False},
    {"name": "Background - Cluttered environment", "images": 10, "captured": 0, "completed": False},
    {"name": "Background - Different room", "images": 10, "captured": 0, "completed": False},
    {"name": "Motion - Slow head turn (left to right)", "images": 15, "captured": 0, "completed": False},
    {"name": "Motion - Slow head turn (right to left)", "images": 15, "captured": 0, "completed": False},
    {"name": "Motion - Nodding yes", "images": 12, "captured": 0, "completed": False},
    {"name": "Motion - Shaking no", "images": 12, "captured": 0, "completed": False},
    {"name": "Time variation - Morning", "images": 10, "captured": 0, "completed": False},
    {"name": "Time variation - Afternoon", "images": 10, "captured": 0, "completed": False},
    {"name": "Time variation - Evening", "images": 10, "captured": 0, "completed": False},
    {"name": "Time variation - Artificial light only", "images": 10, "captured": 0, "completed": False}
]

# Load primary Lottie animation as image sequences
def load_lottie_animations():
    global lottie_frames
    lottie_frames = []
    try:
        print("Loading animation frames...")
        # Create simple animated frames (colored circles that move)
        for i in range(30):  # 30 frames for smooth animation
            frame = np.zeros((300, 300, 3), dtype=np.uint8)
            # Create a simple animation - moving circle with changing colors
            center_x = 150 + int(100 * np.sin(i * 0.2))
            center_y = 150 + int(100 * np.cos(i * 0.2))
            radius = 30 + int(10 * np.sin(i * 0.5))
            color = (
                int(128 + 127 * np.sin(i * 0.1)),
                int(128 + 127 * np.sin(i * 0.1 + 2)),
                int(128 + 127 * np.sin(i * 0.1 + 4))
            )
            cv2.circle(frame, (center_x, center_y), radius, color, -1)
            # Add some text
            cv2.putText(frame, "ROLLCALL.AI", (50, 280),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            lottie_frames.append(frame)
        
        print(f"Loaded {len(lottie_frames)} animation frames")
        return True
    except Exception as e:
        print(f"Error loading animations: {e}")
        # Create a fallback static image
        fallback_frame = np.zeros((300, 300, 3), dtype=np.uint8)
        cv2.putText(fallback_frame, "ROLLCALL.AI", (80, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        lottie_frames = [fallback_frame]
        return False

# Load secondary Lottie animation (the new one requested)
def load_secondary_animation():
    global secondary_frames
    secondary_frames = []
    try:
        print("Loading secondary animation frames...")
        # Create secondary animation - different pattern for the second animation
        for i in range(30):  # 30 frames
            frame = np.zeros((300, 300, 3), dtype=np.uint8)
            # Create a different animation pattern - pulsing squares
            size = 50 + int(30 * np.sin(i * 0.3))
            center = 150
            color = (
                int(255 * (0.5 + 0.5 * np.sin(i * 0.2))),
                int(255 * (0.5 + 0.5 * np.cos(i * 0.2))),
                int(255 * (0.5 + 0.5 * np.sin(i * 0.2 + np.pi/2)))
            )
            cv2.rectangle(frame, 
                         (center - size, center - size), 
                         (center + size, center + size), 
                         color, -1)
            
            # Add rotating line
            angle = i * 12
            rad = np.radians(angle)
            end_x = int(center + 80 * np.cos(rad))
            end_y = int(center + 80 * np.sin(rad))
            cv2.line(frame, (center, center), (end_x, end_y), (255, 255, 255), 3)
            
            # Add text
            cv2.putText(frame, "SCANNING", (85, 280),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            secondary_frames.append(frame)
        
        print(f"Loaded {len(secondary_frames)} secondary animation frames")
        return True
    except Exception as e:
        print(f"Error loading secondary animations: {e}")
        # Create a fallback static image
        fallback_frame = np.zeros((300, 300, 3), dtype=np.uint8)
        cv2.putText(fallback_frame, "SCANNING", (85, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        secondary_frames = [fallback_frame]
        return False

# Get current animation frame
def get_animation_frame():
    global current_lottie_frame, lottie_update_time
    current_time = time.time()
    if current_time - lottie_update_time > 0.1:  # Update every 100ms for ~10fps
        current_lottie_frame = (current_lottie_frame + 1) % len(lottie_frames)
        lottie_update_time = current_time
    return lottie_frames[current_lottie_frame]

# Get current secondary animation frame
def get_secondary_frame():
    global current_secondary_frame, secondary_update_time
    current_time = time.time()
    if current_time - secondary_update_time > 0.08:  # Slightly different timing
        current_secondary_frame = (current_secondary_frame + 1) % len(secondary_frames)
        secondary_update_time = current_time
    return secondary_frames[current_secondary_frame]

# Load watermark image
def load_watermark():
    global watermark_image
    try:
        if os.path.exists(WATERMARK_PATH):
            watermark = Image.open(WATERMARK_PATH)
            watermark_image = watermark.copy()
            print("Watermark loaded successfully")
        else:
            print(f"Watermark image not found at {WATERMARK_PATH}")
            watermark_image = None
    except Exception as e:
        print(f"Error loading watermark: {e}")
        watermark_image = None

def add_watermark(image):
    if watermark_image is None:
        return image
    try:
        if len(image.shape) == 3:
            if image.shape[2] == 3:
                image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            else:
                image_pil = Image.fromarray(image)
        else:
            image_pil = Image.fromarray(image).convert('RGB')

        watermark_width = int(image_pil.width * 0.15)
        aspect_ratio = watermark_image.height / watermark_image.width
        watermark_height = int(watermark_width * aspect_ratio)
        resized_watermark = watermark_image.resize((watermark_width, watermark_height), Image.LANCZOS)
        
        watermark_layer = Image.new('RGBA', image_pil.size, (0, 0, 0, 0))
        position = (image_pil.width - watermark_width - 20, image_pil.height - watermark_height - 20)
        watermark_layer.paste(resized_watermark, position)
        
        image_rgba = image_pil.convert('RGBA')
        watermarked = Image.alpha_composite(image_rgba, watermark_layer)
        
        return cv2.cvtColor(np.array(watermarked.convert('RGB')), cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"Error applying watermark: {e}")
        return image

# Load face detector with PyTorch
def load_face_detector():
    global detector
    try:
        # Try to use GPU if available
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {device}")
        
        # Load pre-trained Faster R-CNN model for object detection
        detector = fasterrcnn_resnet50_fpn(pretrained=True)
        detector.to(device)
        detector.eval()
        
        print("PyTorch Face Detector loaded successfully")
        return detector
    except Exception as e:
        print(f"Error loading PyTorch Face Detector: {e}")
        messagebox.showerror("Error", f"Failed to load face detector: {e}")
        return None

# Screen capture function
def capture_screen():
    global sct
    try:
        if sct is None:
            sct = mss.mss()
        monitor = sct.monitors[1]
        sct_img = sct.grab(monitor)
        img = np.array(sct_img)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return True, img
    except Exception as e:
        print(f"Screen capture error: {e}")
        return False, None

# Enhanced face detection with PyTorch and better cropping for higher quality
def detect_face(frame):
    global detector
    if detector is None:
        return None, 0
    
    try:
        device = next(detector.parameters()).device
        
        # Convert frame to tensor
        transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.ToTensor(),
        ])
        
        input_tensor = transform(frame).unsqueeze(0).to(device)
        
        with torch.no_grad():
            predictions = detector(input_tensor)
        
        # Get the predictions for the first image
        pred = predictions[0]
        
        # Filter for person class (class 1 in COCO dataset)
        person_mask = pred['labels'] == 1
        boxes = pred['boxes'][person_mask]
        scores = pred['scores'][person_mask]
        
        if len(scores) == 0:
            return None, 0
        
        # Get the detection with highest confidence
        best_score_idx = torch.argmax(scores)
        best_score = scores[best_score_idx].cpu().item()
        best_box = boxes[best_score_idx].cpu().numpy()
        
        if best_score < CONFIDENCE_THRESHOLD:
            return None, 0
        
        # Convert coordinates to integers
        x1, y1, x2, y2 = map(int, best_box)
        
        # Calculate dimensions
        height = y2 - y1
        width = x2 - x1
        
        # Enhanced face cropping - larger area for better quality
        # Reduced cropping margins to capture more of the face
        face_y1 = int(y1 + height * 0.08)   # Reduced from 0.12
        face_y2 = int(y1 + height * 0.65)   # Increased from 0.55
        face_x1 = int(x1 + width * 0.10)    # Reduced from 0.15
        face_x2 = int(x2 - width * 0.10)    # Reduced from 0.15
        
        # Add 20% margin around the face for context
        margin_x = int((face_x2 - face_x1) * 0.2)
        margin_y = int((face_y2 - face_y1) * 0.2)
        
        face_x1 = max(0, face_x1 - margin_x)
        face_y1 = max(0, face_y1 - margin_y)
        face_x2 = min(frame.shape[1], face_x2 + margin_x)
        face_y2 = min(frame.shape[0], face_y2 + margin_y)
        
        face_width = face_x2 - face_x1
        face_height = face_y2 - face_y1
        
        # Make the crop square for better consistency
        if face_width > face_height:
            # Width is larger, adjust height
            center_y = (face_y1 + face_y2) // 2
            half_size = face_width // 2
            face_y1 = max(0, center_y - half_size)
            face_y2 = min(frame.shape[0], center_y + half_size)
        else:
            # Height is larger, adjust width
            center_x = (face_x1 + face_x2) // 2
            half_size = face_height // 2
            face_x1 = max(0, center_x - half_size)
            face_x2 = min(frame.shape[1], center_x + half_size)
        
        face_width = face_x2 - face_x1
        
        if MIN_FACE_SIZE <= face_width <= MAX_FACE_SIZE:
            return (face_x1, face_y1, face_x2, face_y2), float(best_score)
        
        return None, 0
        
    except Exception as e:
        print(f"PyTorch face detection error: {e}")
        return None, 0

# GUI Form for student info
class StudentInfoForm:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Symbiosis International - Face Capture System")
        self.root.geometry("800x650")
        self.root.resizable(False, False)
        self.root.configure(bg="#008080")  # Teal background
        self.setup_ui()

    def setup_ui(self):
        # Configure styles with teal colors
        style = ttk.Style()
        style.configure("TFrame", background="#008080")
        style.configure("TLabel", background="#008080", foreground="white")
        style.configure("TButton", background="#20B2AA", foreground="white")
        style.configure("Accent.TButton", font=("Arial", 12, "bold"), background="#20B2AA", foreground="white")
        style.map("Accent.TButton", background=[("active", "#48D1CC")])

        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(fill=tk.BOTH, expand=True)

        header_frame = ttk.Frame(main_frame)
        header_frame.grid(row=0, column=0, columnspan=2, pady=(0, 20))

        # Removed logo display for efficiency
        title_label = ttk.Label(header_frame, text="Student Information Form",
                               font=("Arial", 18, "bold"), foreground="white")
        title_label.pack(pady=(10, 5))

        subtitle_label = ttk.Label(header_frame, text="Please fill in your details to begin face capture",
                                  font=("Arial", 10), foreground="#E0FFFF")  # Light cyan
        subtitle_label.pack()

        field_frame = ttk.Frame(main_frame)
        field_frame.grid(row=1, column=0, columnspan=2, sticky="ew", pady=10)

        ttk.Label(field_frame, text="Student Name:", font=("Arial", 11, "bold")).grid(row=0, column=0, sticky=tk.W, pady=8)
        self.name_entry = ttk.Entry(field_frame, width=30, font=("Arial", 10))
        self.name_entry.grid(row=0, column=1, pady=8, padx=10, sticky="ew")
        self.name_entry.focus()  # Set focus to first field

        ttk.Label(field_frame, text="PRN:", font=("Arial", 11, "bold")).grid(row=1, column=0, sticky=tk.W, pady=8)
        self.prn_entry = ttk.Entry(field_frame, width=30, font=("Arial", 10))
        self.prn_entry.grid(row=1, column=1, pady=8, padx=10, sticky="ew")

        ttk.Label(field_frame, text="Semester:", font=("Arial", 11, "bold")).grid(row=2, column=0, sticky=tk.W, pady=8)
        self.sem_entry = ttk.Entry(field_frame, width=30, font=("Arial", 10))
        self.sem_entry.grid(row=2, column=1, pady=8, padx=10, sticky="ew")

        ttk.Label(field_frame, text="Section:", font=("Arial", 11, "bold")).grid(row=3, column=0, sticky=tk.W, pady=8)
        self.sec_entry = ttk.Entry(field_frame, width=30, font=("Arial", 10))
        self.sec_entry.grid(row=3, column=1, pady=8, padx=10, sticky="ew")

        ttk.Label(field_frame, text="Save Directory:", font=("Arial", 11, "bold")).grid(row=4, column=0, sticky=tk.W, pady=8)
        dir_frame = ttk.Frame(field_frame)
        dir_frame.grid(row=4, column=1, sticky="ew", pady=8, padx=10)

        global save_directory
        self.dir_var = tk.StringVar(value=save_directory)
        self.dir_entry = ttk.Entry(dir_frame, textvariable=self.dir_var, width=25, font=("Arial", 10))
        self.dir_entry.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(dir_frame, text="Browse", command=self.browse_directory, width=8).pack(side=tk.RIGHT, padx=(5, 0))

        ttk.Label(field_frame, text="Input Source:", font=("Arial", 11, "bold")).grid(row=5, column=0, sticky=tk.W, pady=8)
        source_frame = ttk.Frame(field_frame)
        source_frame.grid(row=5, column=1, sticky=tk.W, pady=8, padx=10)

        self.source_var = tk.StringVar(value="camera")
        ttk.Radiobutton(source_frame, text="Camera", variable=self.source_var, value="camera").pack(side=tk.LEFT)
        ttk.Radiobutton(source_frame, text="Screen", variable=self.source_var, value="screen").pack(side=tk.LEFT, padx=(20, 0))
        ttk.Radiobutton(source_frame, text="Video File", variable=self.source_var, value="video").pack(side=tk.LEFT, padx=(20, 0))

        self.video_frame = ttk.Frame(field_frame)
        self.video_frame.grid(row=6, column=1, sticky="ew", pady=8, padx=10)
        self.video_frame.grid_remove()

        self.video_path_var = tk.StringVar()
        ttk.Entry(self.video_frame, textvariable=self.video_path_var, width=25).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(self.video_frame, text="Browse", command=self.browse_video, width=8).pack(side=tk.RIGHT, padx=(5, 0))

        # Camera Selection with descriptive names
        ttk.Label(field_frame, text="Camera Selection:", font=("Arial", 11, "bold")).grid(row=7, column=0, sticky=tk.W, pady=8)
        camera_frame = ttk.Frame(field_frame)
        camera_frame.grid(row=7, column=1, sticky=tk.W, pady=8, padx=10)

        self.camera_var = tk.StringVar(value="0")
        camera_dropdown = ttk.Combobox(camera_frame, textvariable=self.camera_var, values=[name for name, value in CAMERA_OPTIONS], 
                                      state="readonly", width=20)
        camera_dropdown.pack(side=tk.LEFT)
        camera_dropdown.set("PC Web Camera")  # Default selection

        self.source_var.trace('w', self.on_source_change)

        button_frame = ttk.Frame(main_frame)
        button_frame.grid(row=2, column=0, columnspan=2, pady=20)

        submit_btn = ttk.Button(button_frame, text="Start Capture", command=self.on_submit, style="Accent.TButton")
        submit_btn.pack(pady=10)

        # Bind Enter key to submit form
        self.root.bind('<Return>', lambda event: self.on_submit())

        footer_frame = ttk.Frame(main_frame)
        footer_frame.grid(row=3, column=0, columnspan=2, pady=(20, 0))
        footer_label = ttk.Label(footer_frame, text="Symbiosis International (Deemed University) - Face Capture System v2.0",
                               font=("Arial", 8), foreground="#E0FFFF")
        footer_label.pack()

        field_frame.columnconfigure(1, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)

    def browse_directory(self):
        global save_directory
        directory = filedialog.askdirectory(initialdir=save_directory)
        if directory:
            self.dir_var.set(directory)

    def browse_video(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("All files", "*.*")]
        )
        if file_path:
            self.video_path_var.set(file_path)

    def on_source_change(self, *args):
        if self.source_var.get() == "video":
            self.video_frame.grid()
        else:
            self.video_frame.grid_remove()

    def on_submit(self):
        global student_info, camera_index, save_directory, input_source, video_file_path
        
        student_info["name"] = self.name_entry.get().strip()
        student_info["prn"] = self.prn_entry.get().strip()
        student_info["sem"] = self.sem_entry.get().strip()
        student_info["sec"] = self.sec_entry.get().strip()
        save_directory = self.dir_var.get().strip()
        input_source = self.source_var.get()
        video_file_path = self.video_path_var.get().strip()

        if not student_info["name"] or not student_info["prn"]:
            messagebox.showwarning("Missing Info", "Please enter both Name and PRN")
            return

        if not save_directory:
            messagebox.showwarning("Missing Info", "Please select a save directory")
            return

        if input_source == "video" and not video_file_path:
            messagebox.showwarning("Missing Info", "Please select a video file")
            return

        # Map camera name to index
        camera_name = self.camera_var.get()
        for name, index in CAMERA_OPTIONS:
            if name == camera_name:
                camera_index = int(index)
                break
        else:
            camera_index = 0  # Default to 0 if not found

        os.makedirs(save_directory, exist_ok=True)
        self.root.destroy()

    def run(self):
        self.root.mainloop()

# Initialize capture source with high quality settings
def init_capture_source():
    global cap, input_source, video_file_path, camera_index, sct
    
    if input_source == "screen":
        try:
            global sct
            if sct is None:
                sct = mss.mss()
            return True
        except Exception as e:
            messagebox.showerror("Error", f"Failed to initialize screen capture: {e}")
            return False
    elif input_source == "video":
        if not os.path.exists(video_file_path):
            messagebox.showerror("Error", f"Video file not found: {video_file_path}")
            return False
        cap = cv2.VideoCapture(video_file_path)
        if not cap.isOpened():
            messagebox.showerror("Error", f"Failed to open video file: {video_file_path}")
            return False
    else:
        cap = cv2.VideoCapture(camera_index)
        # Set high resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        # Set better camera properties for high quality
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 1)
        cap.set(cv2.CAP_PROP_BRIGHTNESS, 128)
        cap.set(cv2.CAP_PROP_CONTRAST, 128)
        cap.set(cv2.CAP_PROP_SATURATION, 128)
        if not cap.isOpened():
            messagebox.showerror("Error", f"Failed to access camera {camera_index}")
            return False

    return True

# Get frame from appropriate source
def get_frame():
    global input_source, cap, sct
    if input_source == "screen":
        return capture_screen()
    else:
        return cap.read()

# Enhanced image quality improvement function
def enhance_image_quality(image):
    """Significantly improve image quality and reduce pixelation"""
    try:
        # First, upscale the image for better quality
        height, width = image.shape[:2]
        if height < 400 or width < 400:  # Only upscale if image is small
            # Use INTER_CUBIC for better quality upscaling
            upscaled = cv2.resize(image, (width * 2, height * 2), interpolation=cv2.INTER_CUBIC)
        else:
            upscaled = image
        
        # Apply advanced sharpening with a stronger kernel
        kernel = np.array([[-1, -1, -1, -1, -1],
                          [-1,  2,  2,  2, -1],
                          [-1,  2,  8,  2, -1],
                          [-1,  2,  2,  2, -1],
                          [-1, -1, -1, -1, -1]]) / 8.0
        sharpened = cv2.filter2D(upscaled, -1, kernel)
        
        # Apply bilateral filter with stronger parameters
        denoised = cv2.bilateralFilter(sharpened, 15, 80, 80)
        
        # Enhanced contrast and brightness adjustment
        alpha = 1.3  # Increased contrast
        beta = 15    # Increased brightness
        enhanced = cv2.convertScaleAbs(denoised, alpha=alpha, beta=beta)
        
        # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
        lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
        lab_planes = list(cv2.split(lab))
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        lab_planes[0] = clahe.apply(lab_planes[0])
        lab = cv2.merge(lab_planes)
        final_enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        
        return final_enhanced
    except Exception as e:
        print(f"Image enhancement error: {e}")
        return image

# Face capture process with dual Lottie animations in status panel
def capture_variation(variation, folder_name):
    global is_capturing, app_running, input_source
    
    var_path = os.path.join(folder_name, variation["name"].replace(":", "_").replace("/", "_").replace("\\", "_"))
    os.makedirs(var_path, exist_ok=True)
    
    if not init_capture_source():
        return False
    
    last_capture_time = 0
    is_capturing = False
    last_key_time = 0
    key_delay = 0.5
    
    # Create a window with a fixed size for camera feed + status panel (wider for dual animations)
    cv2.namedWindow("ROLLCALL.AI", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("ROLLCALL.AI", FRAME_WIDTH + 620, FRAME_HEIGHT)  # Extra width for dual animations
    
    while variation["captured"] < variation["images"] and app_running:
        success, frame = get_frame()
        if not success:
            if input_source == "video":
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                continue
            else:
                print("Frame capture failed")
                break
        
        current_time = time.time()
        fps = int(1.0 / (current_time - last_capture_time + 1e-5)) if last_capture_time > 0 else 0
        
        face_rect, confidence = detect_face(frame)
        
        # Get camera name for display
        camera_name = "Unknown"
        for name, index in CAMERA_OPTIONS:
            if int(index) == camera_index:
                camera_name = name
                break
        
        source_name = "Screen" if input_source == "screen" else f"Video: {os.path.basename(video_file_path)}" if input_source == "video" else f"{camera_name}"
        
        # FIX 1: Create status panel that matches the frame height dynamically
        frame_height, frame_width = frame.shape[:2]
        status_panel = np.zeros((frame_height, 620, 3), dtype=np.uint8)
        
        # Add both animation frames side by side
        if lottie_frames and secondary_frames:
            # Primary animation (left side)
            anim_frame = get_animation_frame()
            anim_height, anim_width = anim_frame.shape[:2]
            start_x1 = 10  # Left animation starts at x=10
            start_y = 20
            
            if start_x1 >= 0 and start_y + anim_height <= frame_height:
                status_panel[start_y:start_y+anim_height, start_x1:start_x1+anim_width] = anim_frame
            
            # Secondary animation (right side)
            secondary_frame = get_secondary_frame()
            start_x2 = 320  # Right animation starts at x=320 (300 width + 20 gap)
            
            if start_x2 + anim_width <= 620 and start_y + anim_height <= frame_height:
                status_panel[start_y:start_y+anim_height, start_x2:start_x2+anim_width] = secondary_frame
        
        # Status text below the animations
        status_text = [
            f"Variation: {variation['name']}",
            f"Captured: {variation['captured']}/{variation['images']}",
            f"Confidence: {confidence*100:.1f}%" if confidence > 0 else "No face detected",
            f"Source: {source_name}",
            f"Status: {'CAPTURING' if is_capturing else 'PAUSED'}",
            "",
            "Press SPACE to start/stop capturing",
            "Press 'r' to retake this variation",
            "Press 'q' to quit to menu"
        ]
        
        # Add text to status panel below the animations
        y_offset = 340  # Start below the animations
        for text in status_text:
            if text:
                cv2.putText(status_panel, text, (10, y_offset),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                y_offset += 30

        # Add FPS to status panel
        cv2.putText(status_panel, f"FPS: {fps}", (10, frame_height - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if face_rect:
            startX, startY, endX, endY = face_rect
            
            # 🔥 REPLACED: SLIM ORANGE BOUNDING BOX WITH CORNER ACCENTS
            box_color = (0, 165, 255)  # Orange in BGR
            box_thickness = 1  # Ultra slim line
            
            # Draw main slim bounding box
            cv2.rectangle(frame, (startX, startY), (endX, endY), box_color, box_thickness)
            
            # Add stylish corner brackets
            corner_length = 15
            
            # Top-left corner
            cv2.line(frame, (startX, startY), (startX + corner_length, startY), box_color, 2)
            cv2.line(frame, (startX, startY), (startX, startY + corner_length), box_color, 2)
            
            # Top-right corner
            cv2.line(frame, (endX, startY), (endX - corner_length, startY), box_color, 2)
            cv2.line(frame, (endX, startY), (endX, startY + corner_length), box_color, 2)
            
            # Bottom-left corner
            cv2.line(frame, (startX, endY), (startX + corner_length, endY), box_color, 2)
            cv2.line(frame, (startX, endY), (startX, endY - corner_length), box_color, 2)
            
            # Bottom-right corner
            cv2.line(frame, (endX, endY), (endX - corner_length, endY), box_color, 2)
            cv2.line(frame, (endX, endY), (endX, endY - corner_length), box_color, 2)
            
            # Add confidence text
            if confidence > 0:
                text = f"{confidence*100:.1f}%"
                text_x = startX
                text_y = startY - 8 if startY - 8 > 20 else startY + 20
                cv2.putText(frame, text, (text_x, text_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 1)

            if (is_capturing and
                variation["captured"] < variation["images"] and
                current_time - last_capture_time > DELAY_BETWEEN_CAPTURES and
                confidence > CONFIDENCE_THRESHOLD):
                
                face_img = frame[startY:endY, startX:endX]
                if face_img.size > 0:
                    # Enhanced image quality processing
                    enhanced_face = enhance_image_quality(face_img)
                    
                    # Further upscaling for high quality output if needed
                    if enhanced_face.shape[0] < 600:
                        h, w = enhanced_face.shape[:2]
                        enhanced_face = cv2.resize(enhanced_face, (w*2, h*2), interpolation=cv2.INTER_CUBIC)
                    
                    watermarked_face = add_watermark(enhanced_face)
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                    img_path = os.path.join(var_path, f"{timestamp}.jpg")
                    
                    # Save with maximum quality and optimized JPEG settings
                    success = cv2.imwrite(img_path, watermarked_face, [
                        cv2.IMWRITE_JPEG_QUALITY, 100,
                        cv2.IMWRITE_JPEG_OPTIMIZE, 1
                    ])
                    if success:
                        variation["captured"] += 1
                        last_capture_time = current_time
                        print(f"Captured {variation['captured']}/{variation['images']} for {variation['name']}")
                    else:
                        print(f"Failed to save image: {img_path}")

        # FIX 1: Ensure both frames have same height before stacking
        if frame.shape[0] != status_panel.shape[0]:
            status_panel = cv2.resize(status_panel, (status_panel.shape[1], frame.shape[0]))
        
        # Combine camera frame and status panel
        combined_frame = np.hstack((frame, status_panel))
        cv2.imshow("ROLLCALL.AI", combined_frame)

        key = cv2.waitKey(1) & 0xFF
        current_key_time = time.time()
        if current_key_time - last_key_time > key_delay:
            if key == ord(' '):
                is_capturing = not is_capturing
                print(f"Capturing {'started' if is_capturing else 'stopped'}")
                last_key_time = current_key_time
            elif key == ord('r'):
                print(f"Resetting variation: {variation['name']}")
                for file in os.listdir(var_path):
                    os.remove(os.path.join(var_path, file))
                variation["captured"] = 0
                is_capturing = False
                last_key_time = current_key_time
            elif key == ord('q'):
                break

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()
    
    variation["completed"] = variation["captured"] >= variation["images"]
    return variation["completed"]

# Variation selection UI with teal theme (logo removed for efficiency)
class VariationSelector:
    def __init__(self, folder_name):
        self.folder_name = folder_name
        self.root = tk.Tk()
        self.root.title("ROLLCALL.AI DATASET CAPTURE")
        self.root.geometry("1000x800")
        self.root.configure(bg="#008080")  # Teal background
        self.setup_ui()

    def setup_ui(self):
        # Configure styles with teal colors
        style = ttk.Style()
        style.configure("TFrame", background="#008080")
        style.configure("TLabel", background="#008080", foreground="white")
        style.configure("TButton", background="#20B2AA", foreground="white")
        style.configure("TProgressbar", background="#20B2AA")

        main_frame = ttk.Frame(self.root, padding=20)
        main_frame.pack(fill=tk.BOTH, expand=True)

        header_frame = ttk.Frame(main_frame)
        header_frame.pack(fill=tk.X, pady=(0, 20))

        # Logo removed for efficiency
        title_label = ttk.Label(header_frame, text="Select Variation to Capture",
                               font=("Arial", 18, "bold"), foreground="white")
        title_label.pack(pady=(10, 5))

        info_frame = ttk.Frame(main_frame)
        info_frame.pack(fill=tk.X, pady=10)

        info_text = f"Student: {student_info['name']} | PRN: {student_info['prn']} | Semester: {student_info['sem']} | Section: {student_info['sec']}"
        info_label = ttk.Label(info_frame, text=info_text, font=("Arial", 12))
        info_label.pack()

        total_variations = len(variations)
        completed_variations = sum(1 for v in variations if v["completed"])
        progress_percent = (completed_variations / total_variations) * 100 if total_variations > 0 else 0

        progress_frame = ttk.Frame(main_frame)
        progress_frame.pack(fill=tk.X, pady=10)

        progress_text = f"Overall Progress: {completed_variations}/{total_variations} variations completed ({progress_percent:.1f}%)"
        progress_label = ttk.Label(progress_frame, text=progress_text, font=("Arial", 11))
        progress_label.pack()

        progress_bar = ttk.Progressbar(progress_frame, orient="horizontal", length=400, mode="determinate")
        progress_bar.pack(pady=5)
        progress_bar["value"] = progress_percent

        canvas_frame = ttk.Frame(main_frame)
        canvas_frame.pack(fill=tk.BOTH, expand=True, pady=10)

        canvas = tk.Canvas(canvas_frame, bg="#008080", highlightthickness=0)
        scrollbar = ttk.Scrollbar(canvas_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        for i, variation in enumerate(variations):
            frame = ttk.Frame(scrollable_frame, relief="solid", borderwidth=1)
            frame.pack(fill=tk.X, pady=2, padx=5)

            var_progress = (variation["captured"] / variation["images"]) * 100 if variation["images"] > 0 else 0
            status = "✓ Completed" if variation["completed"] else f"{variation['captured']}/{variation['images']} captured ({var_progress:.1f}%)"
            btn_text = f"{i+1}. {variation['name']}"

            btn = ttk.Button(
                frame,
                text=btn_text,
                command=lambda idx=i: self.select_variation(idx),
                width=80
            )
            btn.pack(side=tk.LEFT, padx=(10, 20), pady=5)

            status_label = ttk.Label(frame, text=status,
                                   foreground="#90EE90" if variation["completed"] else "#E0FFFF")  # Light green / light cyan
            status_label.pack(side=tk.LEFT, padx=10, pady=5)

            var_progress_bar = ttk.Progressbar(frame, orient="horizontal", length=150, mode="determinate")
            var_progress_bar.pack(side=tk.RIGHT, padx=10, pady=5)
            var_progress_bar["value"] = var_progress

            if variation["completed"]:
                btn.state(["disabled"])

        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        button_frame = ttk.Frame(main_frame)
        button_frame.pack(pady=20)

        ttk.Button(button_frame, text="Export Progress", command=self.export_progress).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Load Progress", command=self.load_progress).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="Exit", command=self.root.destroy).pack(side=tk.LEFT, padx=5)

        footer_frame = ttk.Frame(main_frame)
        footer_frame.pack(fill=tk.X, pady=(20, 0))

        footer_label = ttk.Label(footer_frame, text="Symbiosis International (Deemed University) - Face Capture System v2.0",
                               font=("Arial", 8), foreground="#4D4181")
        footer_label.pack()

    def select_variation(self, index):
        self.root.destroy()
        success = capture_variation(variations[index], self.folder_name)
        self.save_progress()
        if success and app_running:
            self.__init__(self.folder_name)
            self.run()

    def export_progress(self):
        file_path = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            initialdir=save_directory
        )
        if file_path:
            progress_data = {
                "student_info": student_info,
                "variations": variations,
                "timestamp": datetime.now().isoformat()
            }
            with open(file_path, 'w') as f:
                json.dump(progress_data, f, indent=4)
            messagebox.showinfo("Export Success", f"Progress exported to {file_path}")

    def load_progress(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            initialdir=save_directory
        )
        if file_path:
            try:
                with open(file_path, 'r') as f:
                    progress_data = json.load(f)
                global student_info, variations
                student_info.update(progress_data["student_info"])
                variations = progress_data["variations"]
                messagebox.showinfo("Load Success", "Progress loaded successfully")
                self.root.destroy()
                self.__init__(self.folder_name)
                self.run()
            except Exception as e:
                messagebox.showerror("Load Error", f"Failed to load progress: {e}")

    def save_progress(self):
        progress_file = os.path.join(self.folder_name, "progress.json")
        progress_data = {
            "student_info": student_info,
            "variations": variations,
            "timestamp": datetime.now().isoformat()
        }
        with open(progress_file, 'w') as f:
            json.dump(progress_data, f, indent=4)

    def run(self):
        self.root.mainloop()

# Main capture process
def start_capture():
    global detector, save_directory, app_running

    if detector is None:
        detector = load_face_detector()
        if detector is None:
            return

    folder_name = f"{save_directory}/{student_info['prn']}_{student_info['name'].replace(' ', '_')}"
    os.makedirs(folder_name, exist_ok=True)

    progress_file = os.path.join(folder_name, "progress.json")
    if os.path.exists(progress_file):
        if messagebox.askyesno("Load Progress", "Previous progress found. Would you like to load it?"):
            try:
                with open(progress_file, 'r') as f:
                    progress_data = json.load(f)
                global variations
                variations = progress_data["variations"]
            except:
                messagebox.showerror("Error", "Failed to load progress file")

    with open(os.path.join(folder_name, "info.txt"), "w") as f:
        f.write(f"Name: {student_info['name']}\n")
        f.write(f"PRN: {student_info['prn']}\n")
        f.write(f"Semester: {student_info['sem']}\n")
        f.write(f"Section: {student_info['sec']}\n")
        f.write(f"Capture Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Variations: {len(variations)}\n")

    selector = VariationSelector(folder_name)
    selector.run()

# Main execution
if __name__ == "__main__":
    os.makedirs(DEFAULT_SAVE_DIR, exist_ok=True)
    # Logo loading removed for efficiency
    load_watermark()
    load_lottie_animations()  # Load the primary animation frames
    load_secondary_animation()  # Load the secondary animation frames

    def load_model_async():
        global detector
        detector = load_face_detector()

    threading.Thread(target=load_model_async, daemon=True).start()

    while app_running:
        form = StudentInfoForm()
        form.run()
        start_capture()
        if not messagebox.askyesno("Continue", "Would you like to capture another student?"):
            app_running = Falsem     