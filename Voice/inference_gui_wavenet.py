import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import sounddevice as sd
import numpy as np
import tkinter as tk
from tkinter import ttk
import threading
import socket
import os
import time
from collections import deque
import platform

# === TCP Settings (Sesuaikan dengan Server Game) ===
TCP_HOST = '127.0.0.1'
TCP_PORT = 5005

socketClient = None


# === Konfigurasi Model (HARUS SAMA DENGAN TRAINING) ===
SAMPLE_RATE = 16000
DURATION = 1.0 
NUM_CLASSES = 4
LABELS = ['BAWAH (Asfal)', 'KIRI (Yasar)', 'KANAN (Yamin)', 'ATAS (A\'la)'] 

# Hyperparameters WaveNet (Sesuai kode training Anda)
INPUT_CHANNELS = 1
RESIDUAL_CHANNELS = 32
DILATION_CHANNELS = 32
SKIP_CHANNELS = 64
NUM_LAYERS = 8
NUM_STACKS = 2
KERNEL_SIZE = 2
DROPOUT_RATE = 0.3

# Lokasi Model (Ganti path ini ke file .pth yang sudah didownload)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "best_model_wavenet.pth") 

# === Parameter Logika Prediksi ===
CONF_THRESH = 0.4       # Ambang batas yakin (bisa dinaikkan jika terlalu sensitif)
AGREE_WINDOW = 3        # Harus konsisten dalam 3 frame berturut-turut
COOLDOWN_SECONDS = 0.5  # Jeda antar perintah

# === Definisi Arsitektur WaveNet (Copy dari Training) ===
class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, **kwargs):
        super(CausalConv1d, self).__init__()
        self.padding = dilation * (kernel_size - 1)
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=self.padding, dilation=dilation, **kwargs)

    def forward(self, x):
        x = self.conv(x)
        if self.padding > 0:
            x = x[:, :, :-self.padding]
        return x

class WaveNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, skip_channels, kernel_size, dilation):
        super(WaveNetBlock, self).__init__()
        self.dilated_conv = CausalConv1d(in_channels, out_channels * 2, kernel_size, dilation)
        self.residual_conv = nn.Conv1d(out_channels, in_channels, kernel_size=1)
        self.skip_conv = nn.Conv1d(out_channels, skip_channels, kernel_size=1)

    def forward(self, x, skip_sum):
        residual = x
        x = self.dilated_conv(x)
        x_filter, x_gate = torch.chunk(x, 2, dim=1)
        x = torch.tanh(x_filter) * torch.sigmoid(x_gate)
        skip = self.skip_conv(x)
        skip_sum += skip
        residual_out = self.residual_conv(x)
        x = residual_out + residual
        return x, skip_sum

class WaveNetClassifier(nn.Module):
    def __init__(self, input_channels=1, num_classes=4, num_layers=8, num_stacks=2,
                 residual_channels=32, dilation_channels=32, skip_channels=64,
                 kernel_size=2, dropout_rate=0.3):
        super(WaveNetClassifier, self).__init__()
        
        self.input_channels = input_channels
        self.start_conv = CausalConv1d(input_channels, residual_channels, kernel_size=1, dilation=1)
        
        self.wavenet_blocks = nn.ModuleList()
        for i in range(num_stacks):
            for j in range(num_layers):
                dilation = 2**j
                self.wavenet_blocks.append(
                    WaveNetBlock(residual_channels, dilation_channels, skip_channels, kernel_size, dilation)
                )

        self.end_conv = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv1d(skip_channels, skip_channels, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Conv1d(skip_channels, num_classes, kernel_size=1),
        )
        
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        x = self.start_conv(x)
        skip_sum = 0
        for block in self.wavenet_blocks:
            x, skip_sum = block(x, skip_sum)
            
        x = self.end_conv(skip_sum)
        x = self.adaptive_pool(x)
        x = x.squeeze(-1)
        return x

# === Load Model ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

model = WaveNetClassifier(
    input_channels=INPUT_CHANNELS,
    num_classes=NUM_CLASSES,
    num_layers=NUM_LAYERS,
    num_stacks=NUM_STACKS,
    residual_channels=RESIDUAL_CHANNELS,
    dilation_channels=DILATION_CHANNELS,
    skip_channels=SKIP_CHANNELS,
    kernel_size=KERNEL_SIZE,
    dropout_rate=DROPOUT_RATE
).to(device)

try:
    # Load weights
    if os.path.exists(MODEL_PATH):
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        print(f"✓ WaveNet model loaded from {MODEL_PATH}")
    else:
        print(f"✗ Model file not found at: {MODEL_PATH}")
        print("  Pastikan file .pth sudah ditaruh di folder yang sama dengan script ini.")
except Exception as e:
    print(f"✗ Failed to load model: {e}")

model.eval()

# === Fungsi TCP ===
def send_tcp_command(command):
    """Mengirim perintah ke Server Game Unity/Godot/Python via TCP"""
    try:
        if socketClient:
            full_msg = f"{command.upper()}\n"
            socketClient.sendall(full_msg.encode('utf-8'))
            print(f"[TCP] Sent: {command}")
    except Exception as e:
        print(f"[TCP] Error: {e}")

# === Logic Loop Audio ===
is_listening = False
pred_history = deque(maxlen=AGREE_WINDOW)
last_cmd_time = 0

def continuous_listen():
    global is_listening, last_cmd_time
    
    print("[AUDIO] Sistem Siap! Ucapkan: 'Yamin', 'Yasar', 'A\\'la', atau 'Asfal'")

    while is_listening:
        try:
            # 1. Rekam audio 1 detik
            recording = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype='float32')
            sd.wait()
            
            # --- Preprocessing ---
            audio = recording.flatten()
            
            # 2. Cek Volume
            rms = np.sqrt(np.mean(audio**2))
            volume_level.set(min(rms * 500, 100)) # Update GUI Bar
            
            # === TUNING SENSITIVITAS ===
            # Turunkan dikit biar suara pelan masuk, tapi hening tetap ke-filter
            SILENCE_THRESHOLD = 0.02 
            
            if rms < SILENCE_THRESHOLD:
                # Print di satu baris biar gak nyampah (pake end='\r')
                print(f"--- Hening (Vol: {rms:.3f}) ---", end='\r')
                continue

            # 3. Normalisasi (PENTING untuk Yasar/Kiri)
            # Memperjelas gelombang suara yang pelan
            max_val = np.abs(audio).max()
            if max_val > 0:
                audio = audio / max_val 
            
            # 4. Inferensi Model
            waveform = torch.tensor(audio, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            
            with torch.no_grad():
                output = model(waveform)
                probs = torch.softmax(output, dim=1)
                max_prob, pred = torch.max(probs, dim=1)
                
                label = LABELS[pred.item()]
                confidence = max_prob.item()
                
                # Debug Print
                print(f"DETEKSI: {label} | Yakin: {confidence:.2f} | Vol Asli: {rms:.3f}")

                # 5. Logika Kirim (Filter Ragu-ragu)
                pred_history.append(label)
                
                # Syarat: Yakin > 50% (diturunkan dikit untuk Kiri/Yasar)
                if confidence > 0.50:
                    if (time.time() - last_cmd_time > COOLDOWN_SECONDS):
                        result_var.set(f"{label}\n({confidence:.2f})")
                        
                        # Kirim perintah bersih ke game (ambil kata pertama aja, misal 'KANAN')
                        cmd_clean = label.split(" ")[0].lower() 
                        # Mapping balik ke bahasa inggris untuk game engine (kalo perlu)
                        if "kanan" in cmd_clean: cmd_clean = "right"
                        elif "kiri" in cmd_clean: cmd_clean = "left"
                        elif "atas" in cmd_clean: cmd_clean = "up"
                        elif "bawah" in cmd_clean: cmd_clean = "down"
                        
                        send_tcp_command(cmd_clean) 
                        last_cmd_time = time.time()
                        pred_history.clear()
                    else:
                        result_var.set(f"Tunggu... ({label})")
                else:
                    result_var.set(f"Kurang Jelas ({label})")

        except Exception as e:
            print(f"\nError in audio loop: {e}")
            is_listening = False
            break

def start_listening():
    global is_listening, socketClient
    if not is_listening:
        try:
            socketClient = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            socketClient.connect((TCP_HOST, TCP_PORT))
            print("[TCP] Connected to Game Server")
        except Exception as e:
            print(f"[TCP] Connection failed: {e}")
            print("      Berjalan dalam mode Offline (Tanpa TCP)")
            socketClient = None

        is_listening = True
        result_var.set("🎧 Listening (WaveNet)...")
        threading.Thread(target=continuous_listen, daemon=True).start()
        start_btn.config(state="disabled")
        stop_btn.config(state="normal")

def stop_listening():
    global is_listening, socketClient
    is_listening = False
    if socketClient:
        socketClient.close()
    start_btn.config(state="normal")
    stop_btn.config(state="disabled")
    result_var.set("⏹ Stopped")

# === GUI Setup ===
root = tk.Tk()
root.title("WaveNet Voice Controller")
root.geometry("400x300")
root.configure(bg="#202020")

style = ttk.Style()
style.theme_use('clam')

frame = tk.Frame(root, bg="#202020")
frame.pack(expand=True, fill='both', padx=20, pady=20)

lbl_title = tk.Label(frame, text="WaveNet Controller", font=("Helvetica", 16, "bold"), fg="white", bg="#202020")
lbl_title.pack(pady=10)

result_var = tk.StringVar(value="Ready")
lbl_result = tk.Label(frame, textvariable=result_var, font=("Helvetica", 20, "bold"), fg="#00ff00", bg="#202020")
lbl_result.pack(pady=20)

# Volume Bar
volume_level = tk.DoubleVar()
progress = ttk.Progressbar(frame, orient='horizontal', length=300, mode='determinate', variable=volume_level, maximum=100)
progress.pack(pady=10)

btn_frame = tk.Frame(frame, bg="#000000")
btn_frame.pack(pady=20)

start_btn = tk.Button(btn_frame, text="START", command=start_listening, bg="green", fg="white", font=("Arial", 10, "bold"), width=10)
start_btn.pack(side="left", padx=10)

stop_btn = tk.Button(btn_frame, text="STOP", command=stop_listening, bg="red", fg="white", font=("Arial", 10, "bold"), width=10, state="disabled")
stop_btn.pack(side="right", padx=10)

lbl_info = tk.Label(frame, text=f"Model: {os.path.basename(MODEL_PATH)}", fg="#888", bg="#000000", font=("Arial", 8))
lbl_info.pack(side="bottom")

root.mainloop()