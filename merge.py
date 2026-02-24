import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import time
import numpy as np
from time import gmtime, strftime

# ---------------- THEME COLORS ---------------- #
BG = "#121826"
CARD = "#1e293b"
ACCENT = "#6366f1"
SUCCESS = "#22c55e"
DANGER = "#ef4444"
TEXT = "#e2e8f0"

TITLE_FONT = ("Segoe UI", 20, "bold")
BODY_FONT = ("Segoe UI", 11)


# ---------------- FILE INIT ---------------- #
def initializeFiles(name, age):
    with open("patientBlinkRate.txt", "w") as patientLog:
        patientLog.write(f"Name: {name}\nAge: {age}\n")

    with open("patientBlinkTime.txt", "w") as patientTimeLog:
        patientTimeLog.write(f"Name: {name}\nAge: {age}\n")


# ---------------- MAIN APP ---------------- #
class AdhdGUI(tk.Tk):
    def __init__(self):
        super().__init__()

        self.title("ADD-ZERO")
        self.geometry("900x600")
        self.configure(bg=BG)

        container = tk.Frame(self, bg=BG)
        container.pack(fill="both", expand=True)

        self.frames = {}
        for F in (StartPage, PageOne, PageTwo):
            frame = F(container, self)
            self.frames[F.__name__] = frame
            frame.place(relwidth=1, relheight=1)

        self.show_frame("StartPage")
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def show_frame(self, name):
        page_two = self.frames.get("PageTwo")
        if page_two:
            page_two.stop_camera()

        frame = self.frames[name]
        frame.tkraise()

    def on_close(self):
        page_two = self.frames.get("PageTwo")
        if page_two:
            page_two.stop_camera()
        self.destroy()


# ---------------- START PAGE ---------------- #
class StartPage(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=BG)
        self.controller = controller

        card = tk.Frame(self, bg=CARD, bd=0)
        card.place(relx=0.5, rely=0.5, anchor="center", width=500, height=420)

        tk.Label(card, text="ADHD Zero", font=("Segoe UI", 30, "bold"), fg=TEXT, bg=CARD).pack(pady=20)

        self.name = self._entry(card, "Patient Name")
        self.age = self._entry(card, "Patient Age")
        self.doc = self._entry(card, "Consulting Doctor")

        ttk.Button(card, text="Start", command=self.save).pack(pady=15)
        ttk.Button(card, text="Exit", command=self.controller.on_close).pack()

    def _entry(self, parent, label):
        tk.Label(parent, text=label, bg=CARD, fg=TEXT, font=BODY_FONT).pack(anchor="w", padx=40)
        e = tk.Entry(parent, font=BODY_FONT, bg="#0f172a", fg=TEXT, insertbackground=TEXT, bd=0)
        e.pack(fill="x", padx=40, pady=6, ipady=6)
        return e

    def save(self):
        if not self.name.get() or not self.age.get() or not self.doc.get():
            messagebox.showwarning("Missing Info", "Please fill all fields")
            return

        initializeFiles(self.name.get(), self.age.get())
        self.controller.show_frame("PageOne")


# ---------------- CONFIG PAGE ---------------- #
class PageOne(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=BG)
        self.controller = controller

        card = tk.Frame(self, bg=CARD)
        card.place(relx=0.5, rely=0.5, anchor="center", width=500, height=300)

        tk.Label(card, text="Test Configuration", font=TITLE_FONT, bg=CARD, fg=TEXT).pack(pady=40)

        tk.Button(card, text="Start Test", bg=ACCENT, fg="white", bd=0,
                  command=lambda: controller.show_frame("PageTwo"),
                  font=BODY_FONT, padx=15, pady=8).pack(pady=10)

        tk.Button(card, text="Back", bg="#334155", fg="white", bd=0,
                  command=lambda: controller.show_frame("StartPage"),
                  font=BODY_FONT, padx=15, pady=8).pack()


# ---------------- CAMERA PAGE ---------------- #
class PageTwo(tk.Frame):
    def __init__(self, parent, controller):
        super().__init__(parent, bg=BG)
        self.controller = controller

        self.running = False
        self.cap = None

        self.face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
        self.eye_cascade = cv2.CascadeClassifier("CustomBlinkCascade.xml")

        self.blink_times = []

        control = tk.Frame(self, bg=CARD)
        control.pack(fill="x", pady=20)

        tk.Button(control, text="Start", bg=SUCCESS, fg="white", bd=0,
                  command=self.start_camera, padx=15, pady=6).pack(side="left", padx=10)

        tk.Button(control, text="Stop", bg=DANGER, fg="white", bd=0,
                  command=self.stop_camera, padx=15, pady=6).pack(side="left")

        tk.Button(control, text="Back", bg="#475569", fg="white", bd=0,
                  command=lambda: controller.show_frame("PageOne"), padx=15, pady=6).pack(side="right", padx=10)

        self.result = tk.Label(self, text="Results will appear here", font=BODY_FONT,
                               bg=BG, fg=TEXT, justify="left")
        self.result.pack(pady=30)

    # ---------------- CAMERA ---------------- #
    def start_camera(self):
        if self.running:
            return

        self.running = True
        self.blink_times.clear()

        self.cap = cv2.VideoCapture(0)
        self.loop()

    def loop(self):
        if not self.running or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.stop_camera()
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi_gray = gray[y:y + h, x:x + w]
            eyes = self.eye_cascade.detectMultiScale(roi_gray, 1.2, 5)

            if len(eyes) > 0:
                self.blink_times.append(time.time())

                with open("patientBlinkTime.txt", "a") as f:
                    f.write("Blink Detected\n")
                    f.write("Time: " + strftime("%Y-%m-%d %H:%M:%S", gmtime()) + "\n")

        cv2.imshow("ADD-ZERO Camera", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            self.stop_camera()
            return

        self.after(10, self.loop)

    # ---------------- STOP + ANALYSIS ---------------- #
    def stop_camera(self):
        if not self.running:
            return

        self.running = False

        if self.cap:
            self.cap.release()
            self.cap = None

        cv2.destroyAllWindows()

        result_text = "Not enough blinks recorded"

        if len(self.blink_times) >= 2:
            times = np.array(self.blink_times)
            intervals = np.diff(times)

            mean_interval = np.mean(intervals)
            std_interval = np.std(intervals)

            variability = std_interval / mean_interval if mean_interval else 0

            ideal = 0.2
            accuracy = max(0, 1 - abs(variability - ideal)) * 100

            result_text = (
                f"Total Blinks: {len(self.blink_times)}\n"
                f"Mean Interval: {mean_interval:.3f}s\n"
                f"Std Dev: {std_interval:.3f}s\n"
                f"Variability Score: {variability:.3f}\n"
                f"Accuracy: {accuracy:.1f}%"
            )

            with open("patientBlinkRate.txt", "a") as f:
                f.write("\n--- Session ---\n" + result_text + "\n")

        self.result.config(text=result_text)


# ---------------- RUN ---------------- #
if __name__ == "__main__":
    app = AdhdGUI()
    app.mainloop()