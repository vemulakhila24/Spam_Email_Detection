import tkinter as tk
from tkinter import messagebox
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ---------------- TRAINING DATA ----------------

messages = [
    "Congratulations you have won a free prize",
    "Claim your free cash reward now",
    "You have won a lottery",
    "Click here to claim your free gift",
    "Win a free mobile phone today",
    "Congratulations you are a lucky winner",
    "Get free money now",
    "Limited offer buy now",
    "You have won a free ticket",
    "Claim your reward immediately",
    "Free entry in a prize draw",
    "Urgent claim your cash prize",
    "Earn money quickly from home",
    "You won a special bonus",
    "Click now to get a free gift",
    "Hello how are you",
    "Are we meeting today",
    "Please call me when you are free",
    "Can you send me the notes",
    "Your appointment is tomorrow",
    "I will reach home soon",
    "Please attend the meeting",
    "Thank you for your help",
    "The class starts at ten",
    "I have completed my homework",
    "What time will you arrive",
    "Please check your email",
    "Let us meet this evening",
    "Your order has been delivered",
    "Happy birthday have a great day"
]

labels = [
    "Spam", "Spam", "Spam", "Spam", "Spam",
    "Spam", "Spam", "Spam", "Spam", "Spam",
    "Spam", "Spam", "Spam", "Spam", "Spam",
    "Not Spam", "Not Spam", "Not Spam", "Not Spam",
    "Not Spam", "Not Spam", "Not Spam", "Not Spam",
    "Not Spam", "Not Spam", "Not Spam", "Not Spam",
    "Not Spam", "Not Spam", "Not Spam"
]


# ---------------- MACHINE LEARNING MODEL ----------------

X_train, X_test, y_train, y_test = train_test_split(
    messages,
    labels,
    test_size=0.25,
    random_state=42,
    stratify=labels
)

model = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", MultinomialNB())
])

model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions) * 100


# ---------------- GUI FUNCTIONS ----------------

def check_message():
    text = message_box.get("1.0", tk.END).strip()

    if not text:
        messagebox.showwarning(
            "Empty Message",
            "Please enter an email or message first!"
        )
        return

    prediction = model.predict([text])[0]

    result_box.config(state="normal")
    result_box.delete("1.0", tk.END)

    if prediction == "Spam":
        result_box.insert(
            tk.END,
            "⚠ SPAM MESSAGE DETECTED!\n\n"
            "This message looks suspicious.\n"
            "Avoid clicking unknown links or sharing personal details."
        )
        result_box.config(
            bg="#3B1720",
            fg="#FF6B81"
        )

    else:
        result_box.insert(
            tk.END,
            "✓ NOT SPAM\n\n"
            "This message appears similar to normal messages "
            "in the training data.\n"
            "Always verify suspicious links and senders."
        )
        result_box.config(
            bg="#123B35",
            fg="#5CFFB0"
        )

    result_box.config(state="disabled")


def clear_fields():
    message_box.delete("1.0", tk.END)

    result_box.config(state="normal")
    result_box.delete("1.0", tk.END)
    result_box.insert(tk.END, "Your prediction will appear here.")
    result_box.config(
        bg="#202B3C",
        fg="#B8C7DC",
        state="disabled"
    )


# ---------------- MAIN WINDOW ----------------

root = tk.Tk()
root.title("AI Spam Email Detection")
root.geometry("850x720")
root.minsize(700, 650)
root.configure(bg="#101827")


# ---------------- HEADER ----------------

header = tk.Frame(root, bg="#17243A", pady=22)
header.pack(fill="x")

title = tk.Label(
    header,
    text="AI SPAM EMAIL DETECTOR",
    font=("Segoe UI", 23, "bold"),
    bg="#17243A",
    fg="#56D8FF"
)
title.pack()

subtitle = tk.Label(
    header,
    text="Machine Learning Based Message Classification",
    font=("Segoe UI", 11),
    bg="#17243A",
    fg="#D1DDED"
)
subtitle.pack(pady=(7, 0))


# ---------------- MAIN CONTENT ----------------

content = tk.Frame(root, bg="#101827", padx=35, pady=20)
content.pack(fill="both", expand=True)

input_label = tk.Label(
    content,
    text="Enter Your Email or Message",
    font=("Segoe UI", 13, "bold"),
    bg="#101827",
    fg="white"
)
input_label.pack(anchor="w", pady=(0, 10))


message_box = tk.Text(
    content,
    height=6,
    font=("Segoe UI", 12),
    bg="#202B3C",
    fg="white",
    insertbackground="white",
    relief="flat",
    wrap="word",
    padx=12,
    pady=12
)
message_box.pack(fill="x")

message_box.insert(
    "1.0",
    "Congratulations! You have won a free prize. Claim now!"
)


# ---------------- BUTTONS ----------------

button_frame = tk.Frame(content, bg="#101827")
button_frame.pack(pady=18)

check_button = tk.Button(
    button_frame,
    text="CHECK MESSAGE",
    command=check_message,
    font=("Segoe UI", 11, "bold"),
    bg="#087EA4",
    fg="white",
    activebackground="#05617F",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    padx=24,
    pady=12
)
check_button.pack(side="left", padx=8)

clear_button = tk.Button(
    button_frame,
    text="CLEAR",
    command=clear_fields,
    font=("Segoe UI", 11, "bold"),
    bg="#37465C",
    fg="white",
    activebackground="#29374A",
    activeforeground="white",
    relief="flat",
    cursor="hand2",
    padx=28,
    pady=12
)
clear_button.pack(side="left", padx=8)


# ---------------- RESULT AREA ----------------

result_label = tk.Label(
    content,
    text="DETECTION RESULT",
    font=("Segoe UI", 13, "bold"),
    bg="#101827",
    fg="white"
)
result_label.pack(anchor="w", pady=(5, 10))

result_box = tk.Text(
    content,
    height=5,
    font=("Segoe UI", 11),
    bg="#202B3C",
    fg="#B8C7DC",
    relief="flat",
    wrap="word",
    padx=12,
    pady=12
)
result_box.pack(fill="x")

result_box.insert(
    tk.END,
    "Your prediction will appear here."
)
result_box.config(state="disabled")


# ---------------- MODEL INFORMATION ----------------

accuracy_label = tk.Label(
    content,
    text=f"Model Test Accuracy: {accuracy:.2f}%",
    font=("Segoe UI", 12, "bold"),
    bg="#101827",
    fg="#56D8FF"
)
accuracy_label.pack(pady=(18, 5))

note_label = tk.Label(
    content,
    text="Educational demo | Predictions depend on the training data",
    font=("Segoe UI", 9),
    bg="#101827",
    fg="#9AAAC0"
)
note_label.pack()


# ---------------- START APPLICATION ----------------

root.mainloop()
