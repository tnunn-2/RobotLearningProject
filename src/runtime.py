from pathlib import Path
import os
from collections import Counter
import joblib
import numpy as np
import torch
import torch.nn.functional as F
import pybullet as p

from gesture_detector import losoEvaluate
from show_results import plot_single_subject_results
from simulation.load_model import connect_gui, load_kuka, step  
from DANN import DANN
from simulation.emg_to_iiwa import run_robot_realtime  
from data_loader import BuildSubjectDict, ExtractAllFeatures, SlidingWindowGenerator, WindowData
import scipy.io as scipy

# Real-time parameters
WINDOW_SIZE = 20
OVERLAP_SIZE = 15
CHANNELS = 70
BUFFER_MAXLEN = WINDOW_SIZE
SMOOTH_K = 5            # length for majority vote
STEP = 0.02             # Cartesian step 
SLEEP = 1/240.0         # step rate for PyBullet
device = "cpu"


def load_ninapro_file(f):
    mat = scipy.loadmat(f)
    emg = mat["emg"]
    labels = mat["stimulus"].flatten()

    return preprocess_realtime_emg(emg, labels)


def preprocess_realtime_emg(emg_raw, labels_raw,
                            windowSize=WINDOW_SIZE,
                            overlapSize=OVERLAP_SIZE,
                            temporal_window=20,
                            temporal_stride=5):
    """
    Full preprocessing pipeline that attempts to reproduce
    what training used:
    - SlidingWindowGenerator on raw EMG
    - ExtractAllFeatures()
    - WindowData()
    - Transpose
    
    Returns:
        X_stream: (N, 20, 70)
        y_stream: (N,)
    """

    feature_list = []
    label_list = []

    for windowedSignal, label in SlidingWindowGenerator(emg_raw, labels_raw,
                                                       windowSize, overlapSize):
        feat = ExtractAllFeatures(windowedSignal)
        feature_list.append(feat)
        label_list.append(label)

    features = np.array(feature_list)
    labels = np.array(label_list)

    X_tw, y_tw = WindowData(features, labels,
                            window=temporal_window,
                            stride=temporal_stride)

    X_tw = np.transpose(X_tw, (0, 2, 1))

    return X_tw, y_tw


def balance_and_shuffle(X_stream, y_stream):
    """
    Downsamples the majority 'Rest' class (Label 0) to balance the data stream
    before simulation.
    """
    rest_indices = np.where(y_stream == 0)[0]
    gesture_indices = np.where(y_stream != 0)[0]

    target_rest_size = 300 

    if len(rest_indices) > target_rest_size:
        downsampled_rest_indices = np.random.choice(
            rest_indices, target_rest_size, replace=False
        )
    else:
        downsampled_rest_indices = rest_indices 

    final_indices = np.concatenate([downsampled_rest_indices, gesture_indices])
    
    np.random.shuffle(final_indices)
    
    return X_stream[final_indices], y_stream[final_indices]

def select_few_shot_per_class(X, y, K=5, rms_thresh_pct=40):
    """
    Select K samples per class using an RMS threshold to avoid transitions/rest.
    X: (N, 20, 70) feature windows
    y: (N,)
    returns indices array
    """
    N = X.shape[0]
    energy = np.mean(np.abs(X), axis=(1,2))  # (N,)
    global_thresh = np.percentile(energy, rms_thresh_pct)
    few_idx = []
    classes = np.unique(y)
    for c in classes:
        idx = np.where((y == c) & (energy >= global_thresh))[0]
        if len(idx) < K:
            idx_all = np.where(y == c)[0]
            chosen = idx_all[:K]
        else:
            chosen = idx[:K]
        few_idx.extend(chosen.tolist())
    return np.array(few_idx)

def main(mode="train"):
    """
    mode = "train"     trains LOSO, saves encoder/head/scalers/classifiers
    mode = "realtime"  loads saved models and runs realtime control
    mode = "both"      trains LOSO, saves params, and performs realtime
    """

    subjectList = [1,2,3,4,5,6,7,8,9,10]
    testSubj = 7
    newPatientNum = 7
    eNum = 2
    dann_epochs = 50

    PROJECT_ROOT = Path(__file__).parent.parent
    BASE_DATA = PROJECT_ROOT / 'data' / 'ninapro' / 'DB1'
    new_patient_files = [BASE_DATA / f'S{newPatientNum}' / f'S{newPatientNum}_A1_E{eNum}.mat']

    SAVE_DIR = "saved_models"
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Dynamic filenames based on test subject and number of epochs
    encoder_path    = f"{SAVE_DIR}/encoder_subj{testSubj}_ep{dann_epochs}.pt"
    head_path       = f"{SAVE_DIR}/head_subj{testSubj}_ep{dann_epochs}.pt"
    restclf_path    = f"{SAVE_DIR}/restClf_subj{testSubj}_ep{dann_epochs}.pkl"
    restscaler_path = f"{SAVE_DIR}/restScaler_subj{testSubj}_ep{dann_epochs}.pkl"
    gestureclf_path = f"{SAVE_DIR}/gestureClf_subj{testSubj}_ep{dann_epochs}.pkl"
    scaler_path     = f"{SAVE_DIR}/scaler_subj{testSubj}_ep{dann_epochs}.pkl"

    if mode == "train" or mode == "both":
        print("[1] Building training dataset...")
        subject_dict = BuildSubjectDict(subjectList, eNum)

        print("[2] LOSO training...")
        results, encPath, headPath, restClf, restScaler, gestureClf, scaler = losoEvaluate(
            subject_dict,
            subjects_to_test=[testSubj],
            few_shot_K=5,
            knn_neighbors=3,
            do_prototype=True,
            do_knn=True,
            do_dann=True,
            dann_epochs=dann_epochs,
            dann_batch=128,
            device="cpu"
        )

        plot_single_subject_results(results, subj=testSubj)

        print("[Saving runtime artifacts...]")
        torch.save(torch.load(encPath), encoder_path)
        torch.save(torch.load(headPath), head_path)
        joblib.dump(restClf, restclf_path)
        joblib.dump(restScaler, restscaler_path)
        joblib.dump(gestureClf, gestureclf_path)
        joblib.dump(scaler, scaler_path)

        print("[Training complete] Saved:")
        print(" encoder:", encoder_path)
        print(" head:", head_path)
        print(" restClf:", restclf_path)
        print(" restScaler:", restscaler_path)
        print(" gestureClf:", gestureclf_path)
        print(" scaler:", scaler_path)

    if mode == "realtime" or mode == "both":
        print("\n[Realtime Mode] Loading saved model artifacts...")

        required_files = [
            encoder_path, head_path, restclf_path,
            restscaler_path, gestureclf_path, scaler_path
        ]
        for fpath in required_files:
            if not os.path.exists(fpath):
                raise FileNotFoundError(f"Missing {fpath}. Run main(mode='train') first.")

        restClf = joblib.load(restclf_path)
        restScaler = joblib.load(restscaler_path)
        gestureClf = joblib.load(gestureclf_path)
        scaler = joblib.load(scaler_path)  
        # Load encoder checkpoint
        ckpt = torch.load(encoder_path)
        print("Loaded encoder checkpoint.")

        in_ch = ckpt["conv.0.weight"].shape[1]
        fc_in = ckpt["fc.weight"].shape[1]
        last_ch = ckpt["conv.6.weight"].shape[0]
        window_size = fc_in // last_ch
        print(f"Inferred: input_channels={in_ch}, window_size={window_size}")

        # Build full DANN object and load encoder weights into the encoder submodule
        model = DANN(
            input_channels=in_ch,
            window_size=window_size,
            hidden_dim=128,
            num_classes=12
        )
        # ckpt contains encoder state. Load into model.encoder
        model.encoder.load_state_dict(ckpt)
        model.encoder.eval()
        model.to(device)
        print("Encoder loaded into DANN model.")

        ckpt_head = torch.load(head_path)
        num_classes_ckpt = ckpt_head['weight'].size(0)
        head = torch.nn.Linear(128, num_classes_ckpt)
        head.load_state_dict(ckpt_head)
        head.eval()
        head.to(device)
        print(f"Head loaded with {num_classes_ckpt} classes.")

        print("[Loading new patient file for realtime simulation...]")
        X_new_list, y_new_list = [], []
        for f in new_patient_files:
            Xf, yf = load_ninapro_file(f)
            X_new_list.append(Xf)
            y_new_list.append(yf)

        X_new = np.concatenate(X_new_list, axis=0)
        y_new = np.concatenate(y_new_list, axis=0)

        print("Before balance_and_shuffle:")
        print("Class distribution:", Counter(y_new))

        N = X_new.shape[0]
        X_flat_for_scaler = X_new.reshape(-1, X_new.shape[-1])
        try:
            X_flat_scaled = scaler.transform(X_flat_for_scaler)
        except Exception as e:
            print("Scaler transform failed: ", e)
            print("Skipping scaling (not recommended).")
            X_flat_scaled = X_flat_for_scaler
        X_new = X_flat_scaled.reshape(N, X_new.shape[1], X_new.shape[2])

        X_new, y_new = balance_and_shuffle(X_new, y_new)
        print("X_new:", X_new.shape)
        print("Example frame:", X_new[0].shape)
        print("\nAfter balance_and_shuffle:")
        print("Class distribution:", Counter(y_new))


        print("[Few-Shot Calibration] Selecting stable frames per class...")

        FEW_SHOT_K = 5
        few_idx = select_few_shot_per_class(X_new, y_new, K=FEW_SHOT_K, rms_thresh_pct=40)
        print(f"Selected {len(few_idx)} few-shot windows for {len(np.unique(y_new))} classes.")

        few_shot_X = X_new[few_idx]
        few_shot_y = y_new[few_idx]
        lat_list = []
        with torch.no_grad():
            for fr in few_shot_X:
                t = torch.tensor(fr, dtype=torch.float32).unsqueeze(0).to(device)
                h_full = model.encoder(t)
                h_flat = h_full.view(1, -1).cpu().numpy()
                lat_list.append(h_flat)
        lat_list = np.vstack(lat_list)

        latent_mean = lat_list.mean(axis=0)
        latent_std  = lat_list.std(axis=0) + 1e-8

        prototypes = {}
        for g in np.unique(few_shot_y):
            mask = (few_shot_y == g)
            proto = lat_list[mask].mean(axis=0).reshape(-1)
            proto_norm = (proto - latent_mean) / latent_std
            prototypes[int(g)] = proto_norm

        print("Built prototypes for classes:", sorted(list(prototypes.keys())))

        run_robot_realtime(
            encoder=model.encoder,
            head=head,
            X_stream=X_new,
            y_stream=y_new,
            prototype_dict=prototypes,
            latent_mean=latent_mean,
            latent_std=latent_std,
        )


    if mode not in ["train", "realtime", "both"]:
        raise ValueError("mode must be 'train', 'realtime', or 'both'")

if __name__ == "__main__":
    # main(mode="realtime",
    # encoder_path="results/encodersubject_2_epochs20.pt",
    # head_path="results/head_subject2_epochs20.pt")

    # main(mode="train")
    main(mode = "realtime")
    # main(mode="both")