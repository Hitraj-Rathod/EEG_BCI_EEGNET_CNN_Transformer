# ================================================================
# EEG BCI PIPELINE — MI + ME, 2 Models, 3 Phases
# Models    : EEGNet | CNN-Transformer
# Paradigms : MI (Motor Imagery) + ME (Movement Execution)
# Tasks     : 2-finger (Thumb vs Pinky) | 3-finger (Thumb/Index/Pinky)
# Phases    : 1-Train (offline) → 2-Finetune (online base, NEW subjects
#             held out) → 3-Test (online held-out sessions)
# Run       : python pipeline.py
# ================================================================

import os, warnings, time
import numpy as np
import scipy.io as sio
from scipy.signal import butter, filtfilt, resample, iirnotch
import pywt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score,
                              recall_score, f1_score,
                              confusion_matrix, classification_report)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings('ignore')

# ================================================================
# SETTINGS
# ================================================================

RAW_DATA_PATH = r"D:\Devlopment\ML\EEG\Data"
RESULTS_PATH  = r"D:\Devlopment\ML\EEG\results"
os.makedirs(RESULTS_PATH, exist_ok=True)

ORIGINAL_SR   = 1024
TARGET_SR     = 100
LOWCUT        = 4.0
HIGHCUT       = 40.0
NOTCH_FREQ    = 50.0
TRIAL_SAMPLES = int(2.0 * TARGET_SR)   # 200 samples = 2second
WAVELET       = 'db4'
WAVELET_LEVEL = 5

EPOCHS        = 100
BATCH_SIZE    = 32
LR            = 5e-4
TEST_SIZE     = 0.2
DEVICE        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Subjects used only for online fine-tuning (held-out from offline train)
# Adjust this list based on your actual subject IDs

# 1. Automatically find all subject folders (e.g., S01, S02...)
all_subject_folders = sorted([
    e for e in os.listdir(RAW_DATA_PATH)
    if os.path.isdir(os.path.join(RAW_DATA_PATH, e)) and e.upper().startswith('S')
])

# 2. Calculate how many to hold out (e.g., 20%)
num_finetune = max(1, int(len(all_subject_folders) * 0.2)) 

# 3. Slice the list (Take the last 20% as your "New" subjects)
FINETUNE_SUBJECTS = set(all_subject_folders[-num_finetune:])

print(f"Total subjects found: {len(all_subject_folders)}")
print(f"Automatically held out for Phase 2/3: {FINETUNE_SUBJECTS}")
print(f"Device  : {DEVICE}")
print(f"Results : {RESULTS_PATH}")

# ================================================================
# PARADIGM FOLDER MAPPING
# ================================================================

PARADIGM_CONFIG = {
    'MI': {
        'offline_folder'     : 'OfflineImagery',
        'online_base_2'      : 'OnlineImagery_Sess01_2class_Base',
        'online_base_3'      : 'OnlineImagery_Sess01_3class_Base',
        'online_test_folders': [
            'OnlineImagery_Sess02_2class_Base',
            'OnlineImagery_Sess02_2class_Finetune',
            'OnlineImagery_Sess02_3class_Base',
            'OnlineImagery_Sess02_3class_Finetune',
        ]
    },
    'ME': {
        'offline_folder'     : 'OfflineMovement',
        'online_base_2'      : 'OnlineMovement_Sess01_2class_Base',
        'online_base_3'      : 'OnlineMovement_Sess01_3class_Base',
        'online_test_folders': [
            'OnlineMovement_Sess02_2class_Base',
            'OnlineMovement_Sess02_2class_Finetune',
            'OnlineMovement_Sess02_3class_Base',
            'OnlineMovement_Sess02_3class_Finetune',
        ]
    }
}

# ================================================================
# PREPROCESSING
# ================================================================

def apply_car(eeg):
    return eeg - np.mean(eeg, axis=0, keepdims=True)

def apply_notch(eeg, freq, fs):
    b, a = iirnotch(freq, 30.0, fs)
    return filtfilt(b, a, eeg, axis=1)

def apply_bandpass(eeg, lo, hi, fs, order=4):
    nyq = 0.5 * fs
    b, a = butter(order, [lo/nyq, hi/nyq], btype='band')
    return filtfilt(b, a, eeg, axis=1)

def apply_downsample(eeg, orig, target):
    return resample(eeg, int(eeg.shape[1] * target / orig), axis=1)

def apply_wavelet_denoise(eeg, wavelet='db4', level=5):
    out = np.zeros_like(eeg)
    for ch in range(eeg.shape[0]):
        s   = eeg[ch]
        c   = pywt.wavedec(s, wavelet, level=level)
        thr = (np.median(np.abs(c[-1])) / 0.6745) * np.sqrt(2 * np.log(len(s)))
        ct  = [pywt.threshold(x, thr, mode='soft') for x in c]
        out[ch] = pywt.waverec(ct, wavelet)[:len(s)]
    return out

def apply_zscore(trial):
    m = np.mean(trial, axis=1, keepdims=True)
    s = np.std(trial,  axis=1, keepdims=True)
    s[s == 0] = 1
    return (trial - m) / s

def extract_trials(eeg, events, labels, n):
    X, y = [], []
    for i, onset in enumerate(events):
        onset = int(onset)
        if onset + n > eeg.shape[1]:
            continue
        X.append(eeg[:, onset:onset+n])
        y.append(labels[i])
    return np.array(X), np.array(y)

# ================================================================
# LOAD ONE .mat FILE
# ================================================================

def load_mat(filepath):
    mat = sio.loadmat(filepath, struct_as_record=False, squeeze_me=True)

    # --- EEG signal ---
    eeg = None
    for key in ['eeg', 'EEG']:
        if key not in mat:
            continue
        raw = mat[key]
        for field in ['data', 'EEG', 'signal', 'x']:
            if hasattr(raw, field):
                eeg = np.array(getattr(raw, field))
                break
        if eeg is None and not hasattr(raw, '__dict__'):
            eeg = np.array(raw)
        break

    # --- Events and labels ---
    events, labels = None, None
    if 'event' in mat:
        items  = mat['event']
        items  = items.flatten() if isinstance(items, np.ndarray) else [items]
        samps, labs = [], []
        for item in items:
            # sample index
            s = None
            for sf in ['sample', 'latency']:
                if hasattr(item, sf):
                    try:
                        s = int(np.array(getattr(item, sf)).flatten()[0])
                    except:
                        pass
                    break
            if s is None:
                continue
            # skip trial-end markers
            et = getattr(item, 'type', None)
            if isinstance(et, np.ndarray):
                et = et.flatten()[0]
            if isinstance(et, bytes):
                et = et.decode()
            if isinstance(et, str) and 'trialend' in et.lower():
                continue
            # label
            lb = None
            for lf in ['value', 'label', 'class', 'type']:
                if hasattr(item, lf):
                    v = getattr(item, lf)
                    if v is None:
                        continue
                    if isinstance(v, np.ndarray):
                        v = v.flatten()
                        v = v[0] if v.size == 1 else v
                    if isinstance(v, bytes):
                        v = v.decode()
                    lb = v
                    break
            samps.append(s)
            labs.append(lb)
        if samps:
            events = np.array(samps, dtype=int)
            if any(l is not None for l in labs):
                labels = np.array(labs)

    if 'labels' in mat:
        labels = np.array(mat['labels']).flatten()
    elif labels is None:
        for k in ['label', 'y', 'class']:
            if k in mat:
                labels = np.array(mat[k]).flatten()
                break

    if labels is not None:
        cleaned = []
        for lb in labels:
            try:
                cleaned.append(int(float(str(lb).strip())))
            except:
                digits = ''.join(filter(str.isdigit, str(lb)))
                cleaned.append(int(digits) if digits else -1)
        labels = np.array(cleaned, dtype=int)
        if events is not None and len(events) == len(labels):
            mask   = labels != -1
            labels = labels[mask]
            events = events[mask]

    return eeg, events, labels

# ================================================================
# PREPROCESS ONE FILE
# ================================================================

def preprocess_file(filepath):
    eeg, events, labels = load_mat(filepath)
    if eeg is None or events is None or labels is None:
        return None, None
    if eeg.ndim == 2 and eeg.shape[0] > eeg.shape[1]:
        eeg = eeg.T

    eeg = apply_car(eeg)
    eeg = apply_notch(eeg, NOTCH_FREQ, ORIGINAL_SR)
    eeg = apply_bandpass(eeg, LOWCUT, HIGHCUT, ORIGINAL_SR)
    eeg = apply_downsample(eeg, ORIGINAL_SR, TARGET_SR)
    events = (events * TARGET_SR / ORIGINAL_SR).astype(int)
    eeg = apply_wavelet_denoise(eeg, WAVELET, WAVELET_LEVEL)

    X, y = extract_trials(eeg, events, labels, TRIAL_SAMPLES)
    if len(X) == 0:
        return None, None

    X = np.array([apply_zscore(t) for t in X])
    return X, y

# ================================================================
# LOAD ALL FILES FROM A FOLDER TYPE
# Optionally restrict to specific subjects (for finetune split)
# ================================================================

def load_folder_type(data_path, folder_name, subject_filter=None, exclude_subjects=None):
    """
    subject_filter: if a set, only load those subject IDs.
                    if None, load all subjects.
    exclude_subjects: if a set, exclude those subject IDs.
    """
    all_X, all_y = [], []
    subjects = sorted([
        e for e in os.listdir(data_path)
        if os.path.isdir(os.path.join(data_path, e))
        and e.upper().startswith('S')
        and e[1:].isdigit()
    ])

    for sub in subjects:
        if subject_filter is not None and sub not in subject_filter:
            continue
        if exclude_subjects and sub in exclude_subjects:
            continue
        target_dir = os.path.join(data_path, sub, folder_name)
        if not os.path.isdir(target_dir):
            continue
        sub_X, sub_y = [], []
        for fname in sorted(os.listdir(target_dir)):
            if not fname.endswith('.mat'):
                continue
            X, y = preprocess_file(os.path.join(target_dir, fname))
            if X is not None:
                sub_X.append(X)
                sub_y.append(y)
        if sub_X:
            all_X.append(np.concatenate(sub_X))
            all_y.append(np.concatenate(sub_y))

    if not all_X:
        return None, None
    return np.concatenate(all_X), np.concatenate(all_y)

# ================================================================
# FILTER TO TASK LABELS
# ================================================================

def prepare_task(X, y, task):
    if task == '2finger':
        mask = np.isin(y, [1, 4])
        X, y = X[mask], y[mask]
        
        # --- Under-sampling for Balance ---
        counts = np.bincount(y)
        min_samples = min(counts[1], counts[4])
        
        idx1 = np.where(y == 1)[0][:min_samples]
        idx4 = np.where(y == 4)[0][:min_samples]
        
        balanced_idx = np.sort(np.concatenate([idx1, idx4]))
        X, y = X[balanced_idx], y[balanced_idx]
        # ----------------------------------
        
        y = np.where(y == 1, 0, 1)
        return X, y, 2, ['Thumb', 'Pinky']
    
    else: # 3-finger task
        mask = np.isin(y, [1, 2, 4])
        X, y = X[mask], y[mask]
        
        # --- Under-sampling for Balance ---
        # Remap first to make bincount easier
        remap = {1: 0, 2: 1, 4: 2}
        y_temp = np.array([remap[l] for l in y])
        
        counts = np.bincount(y_temp)
        min_samples = min(counts) # This will likely be the Index (64 samples)
        
        idx_thumb = np.where(y_temp == 0)[0][:min_samples]
        idx_index = np.where(y_temp == 1)[0][:min_samples]
        idx_pinky = np.where(y_temp == 2)[0][:min_samples]
        
        balanced_idx = np.sort(np.concatenate([idx_thumb, idx_index, idx_pinky]))
        X, y = X[balanced_idx], y_temp[balanced_idx]
        # ----------------------------------
        
        return X, y, 3, ['Thumb', 'Index', 'Pinky']
# ================================================================
# MODEL 1 — EEGNet (Lawhern et al. 2018)
# ================================================================

class EEGNet(nn.Module):
    def __init__(self, n_classes, n_ch=128, n_t=100,
                 F1=8, D=2, F2=16, drop=0.5):
        super().__init__()
        self.b1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(F1))
        self.b2 = nn.Sequential(
            nn.Conv2d(F1, F1*D, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1*D), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(drop))
        self.b3 = nn.Sequential(
            nn.Conv2d(F1*D, F2, (1, 16), padding=(0, 8), bias=False),
            nn.BatchNorm2d(F2), nn.ELU(),
            nn.AvgPool2d((1, 8)), nn.Dropout(drop))
        with torch.no_grad():
            flat = self.b3(self.b2(self.b1(
                torch.zeros(1, 1, n_ch, n_t)))).view(1, -1).shape[1]
        self.fc = nn.Linear(flat, n_classes)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.b3(self.b2(self.b1(x)))
        return self.fc(x.view(x.size(0), -1))

    def freeze_base(self):
        for p in list(self.b1.parameters()) + list(self.b2.parameters()):
            p.requires_grad = False

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True

# ================================================================
# MODEL 2 — CNN-Transformer
# ================================================================

class CNNTransformer(nn.Module):
    def __init__(self, n_classes, n_ch=128, n_t=100, drop=0.3):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, (1, 25), padding=(0, 12), bias=False),
            nn.BatchNorm2d(32), nn.ELU(),
            nn.Conv2d(32, 64, (n_ch, 1), bias=False),
            nn.BatchNorm2d(64), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(drop),
            nn.Conv2d(64, 128, (1, 15), padding=(0, 7), bias=False),
            nn.BatchNorm2d(128), nn.ELU(),
            nn.AvgPool2d((1, 4)), nn.Dropout(drop))
        with torch.no_grad():
            d_model = self.cnn(torch.zeros(1, 1, n_ch, n_t)).shape[1]
        enc = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8,
            dim_feedforward=256, dropout=drop,
            batch_first=True)
        self.transformer = nn.TransformerEncoder(enc, num_layers=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(drop)
        self.fc   = nn.Linear(d_model, n_classes)

    def forward(self, x):
        x = self.cnn(x.unsqueeze(1)).squeeze(2)
        x = self.transformer(x.permute(0, 2, 1)).permute(0, 2, 1)
        return self.fc(self.drop(self.pool(x).squeeze(-1)))

    def freeze_base(self):
        # Freeze first two CNN conv blocks
        for layer in list(self.cnn.children())[:4]:
            for p in layer.parameters():
                p.requires_grad = False

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True

# ================================================================
# BUILD MODEL
# ================================================================

def build_model(model_name, n_classes, n_ch, n_t):
    if model_name == 'EEGNet':
        return EEGNet(n_classes, n_ch, n_t).to(DEVICE)
    elif model_name == 'CNNTransformer':
        return CNNTransformer(n_classes, n_ch, n_t).to(DEVICE)
    raise ValueError(f"Unknown model: {model_name}")

# ================================================================
# TRAINING UTILITIES
# ================================================================

def train_epoch(model, loader, opt, crit):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        opt.zero_grad()
        out  = model(xb)
        loss = crit(out, yb)
        loss.backward()
        opt.step()
        total_loss += loss.item()
        correct    += (out.argmax(1) == yb).sum().item()
        total      += yb.size(0)
    return total_loss / len(loader), correct / total

def evaluate(model, loader):
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            out = model(xb)
            preds.extend(out.argmax(1).cpu().numpy())
            labels.extend(yb.numpy())
    return np.array(preds), np.array(labels)

def make_loader(X, y, shuffle=True):
    return DataLoader(
        TensorDataset(torch.FloatTensor(X), torch.LongTensor(y)),
        batch_size=BATCH_SIZE, shuffle=shuffle)

# ================================================================
# PHASE 1 — Train on offline data
# ================================================================

def phase1_train(X_tr, y_tr, X_va, y_va, model, model_name):
    print(f"\n  [Phase 1] Training {model_name}  "
          f"({sum(p.numel() for p in model.parameters()):,} params)")

    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    opt   = optim.Adam(model.parameters(), lr=LR)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)

    tr_ld = make_loader(X_tr, y_tr, shuffle=True)
    va_ld = make_loader(X_va, y_va, shuffle=False)

    best_acc, best_state = 0.0, None
    patience, pat_max    = 0, 40

    for ep in range(EPOCHS):
        tl, ta    = train_epoch(model, tr_ld, opt, crit)
        vp, vy    = evaluate(model, va_ld)
        va        = accuracy_score(vy, vp)
        sched.step(tl)

        if va > best_acc:
            best_acc   = va
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience   = 0
        else:
            patience += 1

        if (ep + 1) % 20 == 0:
            print(f"    Ep {ep+1:3d} | tr_loss:{tl:.4f} "
                  f"tr_acc:{ta:.4f} | val_acc:{va:.4f} | best:{best_acc:.4f}")

        if patience >= pat_max:
            print(f"    Early stop at epoch {ep+1}")
            break

    model.load_state_dict(best_state)
    print(f"  [Phase 1] Best val acc: {best_acc*100:.2f}%")
    return model

# ================================================================
# PHASE 2 — Fine-tune on HELD-OUT subjects' online base session
#
# WHY THIS IS SAFE:
#   FINETUNE_SUBJECTS are excluded from offline training.
#   We fine-tune only on those subjects' Sess01 base data.
#   We test on those subjects' Sess02 data → no leakage.
# ================================================================

def phase2_finetune(X_ft, y_ft, model, model_name):
    if X_ft is None or len(X_ft) == 0:
        print(f"  [Phase 2] No finetune data — skipping")
        return model

    print(f"\n  [Phase 2] Fine-tuning {model_name} on held-out subjects...")
    model.freeze_base()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params (unfrozen): {trainable:,}")

    crit  = nn.CrossEntropyLoss()
    opt   = optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR * 0.1)
    ft_ld = make_loader(X_ft, y_ft, shuffle=True)

    best_acc, best_state = 0.0, None
    for ep in range(50):
        tl, ta = train_epoch(model, ft_ld, opt, crit)
        if ta > best_acc:
            best_acc   = ta
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if (ep + 1) % 10 == 0:
            print(f"    FT Ep {ep+1:2d} | loss:{tl:.4f} acc:{ta:.4f}")

    model.load_state_dict(best_state)
    model.unfreeze_all()
    print(f"  [Phase 2] Fine-tune done")
    return model

# ================================================================
# PHASE 3 — Evaluate on held-out test sessions
# ================================================================

def phase3_test(X_te, y_te, model, model_name, class_names):
    print(f"\n  [Phase 3] Evaluating {model_name}...")

    if X_te is None or len(X_te) == 0:
        print("  No test data available.")
        return None

    te_ld        = make_loader(X_te, y_te, shuffle=False)
    preds, labels = evaluate(model, te_ld)

    acc  = accuracy_score(labels, preds)
    prec = precision_score(labels, preds, average='macro', zero_division=0)
    rec  = recall_score(labels,  preds, average='macro', zero_division=0)
    f1   = f1_score(labels,      preds, average='macro', zero_division=0)
    cm   = confusion_matrix(labels, preds)

    print(f"\n  ── {model_name} RESULTS ──────────────────────")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1 Score  : {f1*100:.2f}%")
    print(classification_report(labels, preds,
          target_names=class_names, zero_division=0))

    return {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'cm': cm}

# ================================================================
# PAPER-READY PLOTS
# (1) Normalized confusion matrix per condition
# (2) One grouped bar chart comparing both models across all conditions
# ================================================================

def save_confusion_matrix(cm, class_names, title, path):
    """Normalized confusion matrix — standard for BCI papers."""
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                vmin=0, vmax=1, ax=ax, linewidths=0.5)
    ax.set_xlabel('Predicted Label', fontsize=11)
    ax.set_ylabel('True Label',      fontsize=11)
    ax.set_title(title,              fontsize=12)
    plt.tight_layout()
    fname = title.replace(' ', '_').replace('|', '').replace('/', '')
    plt.savefig(os.path.join(path, f"cm_{fname}.png"), dpi=300)
    plt.close()

def save_comparison_bar(all_results, path):
    """
    Grouped bar chart: EEGNet vs CNN-Transformer
    across all 4 conditions (MI/ME × 2-/3-finger).
    Includes source-paper reference lines.
    """
    models     = ['EEGNet', 'CNNTransformer']
    conditions = ['MI_2finger', 'MI_3finger', 'ME_2finger', 'ME_3finger']
    labels     = ['MI\n2-finger', 'MI\n3-finger', 'ME\n2-finger', 'ME\n3-finger']
    ref_vals   = [80.56, 60.61, 81.10, 60.11]  # source paper EEGNet
    chance     = [50, 33.3, 50, 33.3]

    x      = np.arange(len(conditions))
    width  = 0.35
    colors = ['#4C72B0', '#DD8452']

    fig, ax = plt.subplots(figsize=(10, 5))

    for i, (model, color) in enumerate(zip(models, colors)):
        accs = []
        for cond in conditions:
            key = f"{cond}_{model}"
            r   = all_results.get(key)
            accs.append(r['acc'] * 100 if r else 0)
        bars = ax.bar(x + i * width - width/2, accs,
                      width, label=model, color=color, alpha=0.85,
                      edgecolor='white')
        for bar, val in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.8,
                    f'{val:.1f}', ha='center', va='bottom', fontsize=8)

    # Reference lines
    for ci, (ref, ch) in enumerate(zip(ref_vals, chance)):
        ax.plot([ci - 0.4, ci + 0.4], [ref, ref],
                color='red', ls='--', lw=1.2,
                label='Source paper' if ci == 0 else '')
        ax.plot([ci - 0.4, ci + 0.4], [ch, ch],
                color='gray', ls=':', lw=1.0,
                label='Chance level' if ci == 0 else '')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel('Accuracy (%)', fontsize=11)
    ax.set_title('EEGNet vs CNN-Transformer — MI and ME Classification',
                 fontsize=12)
    ax.set_ylim(0, 110)
    ax.legend(fontsize=9, loc='upper right')
    ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(path, 'comparison_accuracy.png'), dpi=300)
    plt.close()
    print("  Comparison bar chart saved.")

# ================================================================
# RUN ONE EXPERIMENT (Phase 1 → 2 → 3)
# ================================================================

def run_experiment(paradigm, task, model_name,
                   X_off, y_off,
                   X_ft,  y_ft,
                   X_te,  y_te):

    tag = f"{paradigm} | {task} | {model_name}"
    print(f"\n{'='*60}")
    print(f"  {tag}")
    print(f"{'='*60}")

    X_o, y_o, n_cls, cls_names = prepare_task(X_off, y_off, task)

    X_f = y_f = X_t = y_t = None
    if X_ft is not None and len(X_ft):
        X_f, y_f, _, _ = prepare_task(X_ft, y_ft, task)
    if X_te is not None and len(X_te):
        X_t, y_t, _, _ = prepare_task(X_te, y_te, task)

    print(f"  Offline:{len(y_o)}  "
          f"Finetune:{len(y_f) if y_f is not None else 0}  "
          f"Test:{len(y_t) if y_t is not None else 0}")

    X_tr, X_va, y_tr, y_va = train_test_split(
        X_o, y_o, test_size=TEST_SIZE, random_state=42, stratify=y_o)

    n_ch, n_t = X_o.shape[1], X_o.shape[2]
    model     = build_model(model_name, n_cls, n_ch, n_t)

    # Phase 1
    model = phase1_train(X_tr, y_tr, X_va, y_va, model, model_name)

    # Phase 2 — only if held-out finetune data exists
    if X_f is not None and len(X_f) > 0:
        model = phase2_finetune(X_f, y_f, model, model_name)

    # Phase 3
    result = phase3_test(X_t, y_t, model, model_name, cls_names)

    # Confusion matrix (paper figure)
    if result is not None:
        title = f"{paradigm} {task} {model_name}"
        save_confusion_matrix(result['cm'], cls_names, title, RESULTS_PATH)

    return result

# ================================================================
# MAIN
# ================================================================

def main():
    t0 = time.time()
    print("=" * 60)
    print("  EEG BCI PIPELINE")
    print("  2 Models x 2 Paradigms x 2 Tasks = 8 experiments")
    print("  Models: EEGNet | CNN-Transformer")
    print("=" * 60)

    all_results = {}

    for paradigm in ['MI', 'ME']:
        cfg = PARADIGM_CONFIG[paradigm]
        print(f"\n{'#'*60}")
        print(f"  PARADIGM: {paradigm}")
        print(f"{'#'*60}")

        # ── Phase 1 data: offline, excluding finetune subjects ──
        print(f"\nLoading {paradigm} offline data (train subjects)...")
        X_off, y_off = load_folder_type(
    RAW_DATA_PATH, cfg['offline_folder'],
    subject_filter=None,
    exclude_subjects=FINETUNE_SUBJECTS)        # uses all; refine if needed
        if X_off is None:
            print(f"  No offline data for {paradigm}. Skipping.")
            continue
        print(f"  Offline X:{X_off.shape}  "
              f"labels:{dict(zip(*np.unique(y_off, return_counts=True)))}")

        # ── Phase 2 data: held-out subjects' Sess01 base ──
        print(f"\nLoading {paradigm} finetune data (held-out subjects)...")
        X_ft2, y_ft2 = load_folder_type(
            RAW_DATA_PATH, cfg['online_base_2'],
            subject_filter=FINETUNE_SUBJECTS)
        X_ft3, y_ft3 = load_folder_type(
            RAW_DATA_PATH, cfg['online_base_3'],
            subject_filter=FINETUNE_SUBJECTS)
        ft_parts = [(X, y) for X, y in [(X_ft2, y_ft2), (X_ft3, y_ft3)]
                    if X is not None]
        if ft_parts:
            X_ft = np.concatenate([p[0] for p in ft_parts])
            y_ft = np.concatenate([p[1] for p in ft_parts])
            print(f"  Finetune X:{X_ft.shape}")
        else:
            X_ft, y_ft = None, None
            print(f"  No finetune data found")

        # ── Phase 3 data: held-out subjects' Sess02 ──
        print(f"\nLoading {paradigm} test data (Sess02, held-out subjects)...")
        te_parts = []
        for folder in cfg['online_test_folders']:
            Xt, yt = load_folder_type(
                RAW_DATA_PATH, folder,
                subject_filter=FINETUNE_SUBJECTS)
            if Xt is not None:
                te_parts.append((Xt, yt))
        if te_parts:
            X_te = np.concatenate([p[0] for p in te_parts])
            y_te = np.concatenate([p[1] for p in te_parts])
            print(f"  Test X:{X_te.shape}")
        else:
            X_te, y_te = None, None
            print(f"  No test data found")

        # ── Run experiments ──
        for task in ['2finger', '3finger']:
            for model_name in ['EEGNet', 'CNNTransformer']:
                key = f"{paradigm}_{task}_{model_name}"
                all_results[key] = run_experiment(
                    paradigm, task, model_name,
                    X_off, y_off,
                    X_ft,  y_ft,
                    X_te,  y_te)

    # ── Summary table ──
    print(f"\n{'='*72}")
    print(f"  FINAL RESULTS SUMMARY")
    print(f"{'='*72}")
    print(f"{'Paradigm':<10}{'Task':<12}{'Model':<18}"
          f"{'Acc':>8}{'Prec':>8}{'Recall':>8}{'F1':>8}")
    print("-" * 72)
    for paradigm in ['MI', 'ME']:
        for task in ['2finger', '3finger']:
            for model_name in ['EEGNet', 'CNNTransformer']:
                key = f"{paradigm}_{task}_{model_name}"
                r   = all_results.get(key)
                if r:
                    print(f"{paradigm:<10}{task:<12}{model_name:<18}"
                          f"{r['acc']*100:>7.2f}%"
                          f"{r['prec']*100:>7.2f}%"
                          f"{r['rec']*100:>7.2f}%"
                          f"{r['f1']*100:>7.2f}%")

    print(f"\n  Source paper (EEGNet) reference:")
    print(f"  {'MI 2-finger':30} 80.56%")
    print(f"  {'MI 3-finger':30} 60.61%")
    print(f"  {'ME 2-finger':30} 81.10%")
    print(f"  {'ME 3-finger':30} 60.11%")

    # ── Paper figures ──
    save_comparison_bar(all_results, RESULTS_PATH)

    elapsed = time.time() - t0
    print(f"\nTotal time : {elapsed/60:.1f} min")
    print(f"Results    : {RESULTS_PATH}")
    print("Done!")

if __name__ == "__main__":
    main()