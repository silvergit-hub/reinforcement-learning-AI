import os
import re
import time
import cv2
import easyocr
import keyboard
import mss
import numpy as np
import pydirectinput
import torch
import torch.nn as nn

model_data_path = "model.pth"


def LoadTemplate(path):
    if os.path.exists(path):
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    print(f"Warning: template missing -> {path}")
    return None


driver_down_png = LoadTemplate("templates/driver_down.png")
fuel_text_png = LoadTemplate("templates/fuel_text.png")
out_of_fuel_png = LoadTemplate("templates/out_of_fuel.png")
full_fuel_png = LoadTemplate("templates/full_fuel.png")

model = nn.Sequential(
    nn.Linear(4 * 64 * 64, 32), nn.ReLU(),
    nn.Linear(32, 16), nn.ReLU(),
    nn.Linear(16, 3),
)


def LoadData():
    if os.path.exists(model_data_path):
        model.load_state_dict(torch.load(model_data_path))
        print("Model Loaded!")

LoadData()

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.SmoothL1Loss()


def train(X, Y):
    prediction = model(X)
    loss = loss_fn(prediction, Y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


reader = easyocr.Reader(["en"], gpu=False)


def read_distance(frame):
    h, w = frame.shape
    crop = frame[int(h * 0.29):int(h * 0.38), int(w * 0.60):int(w * 0.97)]
    _, clean = cv2.threshold(crop, 200, 255, cv2.THRESH_BINARY)
    clean = cv2.copyMakeBorder(clean, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=0)
    text = "".join(reader.readtext(clean, detail=0)).replace(" ", "")
    print("OCR raw:", text)
    nums = re.findall(r"\d+", text)
    return int(nums[-1]) if nums else None


def is_match(frame, img):
    if img is None:
        return False
    res = cv2.matchTemplate(frame, img, cv2.TM_CCOEFF_NORMED)
    _, value, _, _ = cv2.minMaxLoc(res)
    return value >= 0.8


def keybind(act):
    if act == 1:
        pydirectinput.keyDown("right")
        pydirectinput.keyUp("left")
    elif act == 2:
        pydirectinput.keyDown("left")
        pydirectinput.keyUp("right")
    else:
        pydirectinput.keyUp("right")
        pydirectinput.keyUp("left")
    time.sleep(0.05)


epsilon = 0.1

step_reward = 0.01
stopping_reward = -0.01
low_fuel_reward = -0.05
dead_reward = -1.0
full_fuel_reward = 0.03


def Engine():
    reward = 0
    dead = False
    is_stopped = False

    prev_frame = None
    prev_x = None
    prev_act = None

    region = {"top": 0, "left": 0, "width": 1800, "height": 1000}
    frames = []

    with mss.mss() as sct:
        while True:
            if keyboard.is_pressed("esc"):
                is_stopped = True
                break

            frame = np.array(sct.grab(region))
            gray = cv2.cvtColor(frame, cv2.COLOR_BGRA2GRAY)
            small = cv2.resize(gray, (64, 64))

            input_numbers = small.astype(np.float32) / 255.0

            if len(frames) == 0:
                for _ in range(4):
                    frames.append(input_numbers)
            else:
                frames.pop(0)
                frames.append(input_numbers)

            state = np.stack(frames, axis=0)
            x = torch.from_numpy(state).flatten()

            if prev_frame is not None:
                diff = np.mean(np.abs(small.astype(np.float32) - prev_frame.astype(np.float32)))
            else:
                diff = 0
            prev_frame = small
    
            #! Check Statements
            if is_match(gray, driver_down_png) or is_match(gray, out_of_fuel_png):
                r = dead_reward
                dead = True
            elif is_match(gray, fuel_text_png):
                r = low_fuel_reward
            elif is_match(gray, full_fuel_png):
                r = full_fuel_reward
            elif diff < 1.0:
                r = stopping_reward
            else:
                r = step_reward
            reward += r

            #? Training part
            if prev_x is not None:
                with torch.no_grad():
                    target = model(prev_x).clone()
                    target[prev_act] = r if dead else r + 0.95 * model(x).max()
                train(prev_x, target)

            if dead:
                time.sleep(0.5)
                end_frame = np.array(sct.grab(region))
                end_gray = cv2.cvtColor(end_frame, cv2.COLOR_BGRA2GRAY)
                print("Distance:", read_distance(end_gray))
                print("Reward:", reward)
                is_stopped = False
                dead = False
                break
            
            #! Final Result
            if np.random.rand() < epsilon:
                act = np.random.randint(0, 3)
            else:
                with torch.no_grad():
                    act = model(x).argmax().item()

            keybind(act)
            prev_x = x
            prev_act = act
            time.sleep(0.1)

        torch.save(model.state_dict(), model_data_path)
        keybind(0)
        return is_stopped


def Restart():
    time.sleep(1)
    pydirectinput.press("enter")
    time.sleep(0.5)
    pydirectinput.press("enter")
    time.sleep(1)


if __name__ == "__main__":
    print("started")
    keyboard.wait("ctrl+shift+k")

    epoch = 1
    pydirectinput.press("enter")
    while True:
        print(f"{4 * '--'}Epoch {epoch}{4 * '--'}")
        if Engine():
            break
        Restart()
        epoch += 1
