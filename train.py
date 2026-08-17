import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ================= Config =================
DATASET_DIR = "dataset"
LABELS_CSV = os.path.join(DATASET_DIR, "labels.csv")
BATCH_SIZE = 8
EPOCHS = 50
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ANGLE_MAX = 180.0      # for normalizing angle label to ~[0,1]
DIST_MAX = 2.0         # for normalizing distance label to ~[0,1]

ANGLE_BASELINE = 7.5   # deg -> paper's "correct" threshold (15/2)
DIST_BASELINE = 0.5    # m   -> paper's "correct" threshold (1/2)

# ================= Load labels + split (70/10/20, matches paper) =================
labels = pd.read_csv(LABELS_CSV)

train_df, temp_df = train_test_split(
    labels, test_size=0.30, random_state=42, stratify=labels["angle"]
)
val_df, test_df = train_test_split(
    temp_df, test_size=2 / 3, random_state=42, stratify=temp_df["angle"]
)

print(f"Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")

# ================= Find max time-frame length so samples can be batched =================
def get_max_frames(df):
    max_t = 0
    for fname in df["filename"]:
        arr = np.load(os.path.join(DATASET_DIR, fname))
        max_t = max(max_t, arr.shape[1])
    return max_t

MAX_T = get_max_frames(labels)
print("Padding all samples (time axis) to:", MAX_T, "frames")

# ================= Dataset =================
class IPDDataset(Dataset):
    def __init__(self, df):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        arr = np.load(os.path.join(DATASET_DIR, row["filename"]))  # (F, T)

        # zero-pad time axis only; frequency resolution (native) stays untouched
        f, t = arr.shape
        if t < MAX_T:
            pad = np.zeros((f, MAX_T - t), dtype=np.float32)
            arr = np.concatenate([arr, pad], axis=1)
        elif t > MAX_T:
            arr = arr[:, :MAX_T]

        arr = arr / 180.0   # wrapped IPD in degrees -> roughly [-1, 1]
        x = torch.from_numpy(arr).unsqueeze(0).float()   # (1, F, MAX_T)

        y = torch.tensor(
            [row["angle"] / ANGLE_MAX, row["distance"] / DIST_MAX],
            dtype=torch.float32,
        )
        return x, y


train_loader = DataLoader(IPDDataset(train_df), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(IPDDataset(val_df), batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(IPDDataset(test_df), batch_size=BATCH_SIZE, shuffle=False)

# ================= Model =================
# Same spirit as the paper's CNN-R (2 conv layers, then dense regression head),
# adapted with AdaptiveAvgPool2d so it accepts the native (non-square) input size.
class CNN_R(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 128, kernel_size=7, padding=3)
        

        self.conv2 = nn.Conv2d(128, 16, kernel_size=7, padding=3)
        
        self.relu = nn.ReLU()
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc1 = nn.Linear(16 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, 512)
        self.out = nn.Linear(512, 2)   # [angle_norm, distance_norm], linear output

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.flatten(1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        return self.out(x)


model = CNN_R().to(DEVICE)
criterion = nn.L1Loss()   # MAE, matches paper's loss function
optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-3)


# ================= Eval (accuracy uses paper's baseline-threshold definition) =================
def evaluate(loader):
    model.eval()
    total_loss, angle_correct, dist_correct, n = 0.0, 0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            pred = model(x)
            total_loss += criterion(pred, y).item() * x.size(0)

            pred_angle, pred_dist = pred[:, 0] * ANGLE_MAX, pred[:, 1] * DIST_MAX
            true_angle, true_dist = y[:, 0] * ANGLE_MAX, y[:, 1] * DIST_MAX

            angle_correct += (torch.abs(pred_angle - true_angle) < ANGLE_BASELINE).sum().item()
            dist_correct += (torch.abs(pred_dist - true_dist) < DIST_BASELINE).sum().item()
            n += x.size(0)

    return total_loss / n, angle_correct / n * 100, dist_correct / n * 100

# ================= Training history =================

train_losses = []
val_losses = []
val_angle_accs = []
val_dist_accs = []
# ================= Train =================
best_val_loss = float("inf")
best_val_loss = float("inf")

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss = 0.0

    for x, y in train_loader:
        x, y = x.to(DEVICE), y.to(DEVICE)

        optimizer.zero_grad()

        pred = model(x)
        loss = criterion(pred, y)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)

    train_loss = running_loss / len(train_loader.dataset)

    val_loss, val_angle_acc, val_dist_acc = evaluate(val_loader)

    # Store results for this epoch
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_angle_accs.append(val_angle_acc)
    val_dist_accs.append(val_dist_acc)

    print(
        f"Epoch {epoch:3d} | "
        f"train MAE {train_loss:.4f} | "
        f"val MAE {val_loss:.4f} | "
        f"val angle acc {val_angle_acc:.1f}% | "
        f"val dist acc {val_dist_acc:.1f}%"
    )

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), "best_cnn_r.pt")

# ================= Plot MAE =================

epochs = range(1, EPOCHS + 1)

plt.figure(figsize=(8, 5))

plt.plot(epochs, train_losses, label="Training MAE")
plt.plot(epochs, val_losses, label="Validation MAE")

plt.xlabel("Epoch")
plt.ylabel("MAE")
plt.title("Training and Validation MAE")
plt.legend()
plt.grid(True)

plt.show()

# ================= Final test evaluation =================
model.load_state_dict(torch.load("best_cnn_r.pt"))
test_loss, test_angle_acc, test_dist_acc = evaluate(test_loader)
print(f"\nTEST | MAE {test_loss:.4f} | angle acc {test_angle_acc:.1f}% | distance acc {test_dist_acc:.1f}%")