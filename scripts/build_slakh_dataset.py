import os
import yaml
import numpy as np
import librosa
from tqdm import tqdm

SR = 44100
N_MELS = 80
PATCH_T = 64   # 약 0.7초 길이
HOP = 1024

# inst_class → 6 클래스 매핑
INST_MAP = {
    "Bass": "bass",
    "Drums": "drums",
    "Guitar": "guitar",
    "Piano": "piano",
    "Strings": "strings",
}


def map_inst(inst):
    if inst in INST_MAP:
        return INST_MAP[inst]
    return "other"


def extract_logmel(audio_path: str) -> np.ndarray:
    wav, _ = librosa.load(audio_path, sr=SR, mono=True)
    mel = librosa.feature.melspectrogram(
        y=wav,
        sr=SR,
        n_mels=N_MELS,
        hop_length=HOP,
    )
    logmel = librosa.power_to_db(mel, ref=np.max)
    return logmel  # (80, T)


def slice_patches(mel: np.ndarray) -> list:
    patches = []
    T = mel.shape[1]
    for i in range(0, T - PATCH_T + 1, PATCH_T):
        p = mel[:, i:i + PATCH_T]
        if p.shape[1] == PATCH_T:
            patches.append(p)
    return patches


def process_track(track_path: str, track_id: int):
    meta_path = os.path.join(track_path, "metadata.yaml")
    if not os.path.exists(meta_path):
        return [], [], []

    with open(meta_path, "r") as f:
        meta = yaml.safe_load(f)

    stems = meta.get("stems", {})

    X_list, y_list, tid_list = [], [], []

    stems_path = os.path.join(track_path, "stems")
    if not os.path.isdir(stems_path):
        return [], [], []

    for stem_id, stem_meta in stems.items():
        if not stem_meta.get("audio_rendered", False):
            continue

        inst_class = stem_meta.get("inst_class", "other")
        inst = map_inst(inst_class)

        audio_path = os.path.join(stems_path, f"{stem_id}.flac")
        if not os.path.exists(audio_path):
            continue

        mel = extract_logmel(audio_path)
        patches = slice_patches(mel)

        for p in patches:
            X_list.append(p[np.newaxis, :, :])  # (1, 80, 64)
            y_list.append(inst)
            tid_list.append(track_id)

    return X_list, y_list, tid_list


def main():
    # ✅ 여기만 네 환경에 맞게 바꿔주면 됨
    # 예) 맥북:
    # SLAKH_ROOT = "/Volumes/X31/slakh2100_flac_redux/slakh2100_flac_redux 2"
    # 예) 클라우드:
    # SLAKH_ROOT = "/mnt/slakh2100_flac_redux/slakh2100_flac_redux"
    SLAKH_ROOT = "/path/to/slakh2100_flac_redux/slakh2100_flac_redux"

    splits = ["train", "validation", "test", "omitted"]

    track_dirs = []
    for split in splits:
        split_path = os.path.join(SLAKH_ROOT, split)
        if not os.path.isdir(split_path):
            continue
        for d in os.listdir(split_path):
            full = os.path.join(split_path, d)
            if os.path.isdir(full):
                track_dirs.append(full)

    print(f"Processing {len(track_dirs)} tracks...")

    inst_to_idx = {"bass": 0, "drums": 1, "guitar": 2, "piano": 3, "strings": 4, "other": 5}

    ALL_X, ALL_Y, ALL_TID = [], [], []

    for tid, tdir in enumerate(tqdm(track_dirs)):
        X_list, Y_list, T_list = process_track(tdir, tid)
        if not X_list:
            continue
        ALL_X.extend(X_list)
        ALL_Y.extend([inst_to_idx[y] for y in Y_list])
        ALL_TID.extend(T_list)

    X = np.array(ALL_X, dtype=np.float32)
    y = np.array(ALL_Y, dtype=np.int64)
    track_ids = np.array(ALL_TID, dtype=np.int64)

    os.makedirs("dataset", exist_ok=True)
    np.save("dataset/X.npy", X)
    np.save("dataset/y.npy", y)
    np.save("dataset/track_ids.npy", track_ids)

    print("Done.")
    print("X:", X.shape, "y:", y.shape, "track_ids:", track_ids.shape)

    # 간단히 클래스 분포도 찍어두면 좋음
    unique, counts = np.unique(y, return_counts=True)
    print("Class distribution:")
    for cls_idx, cnt in zip(unique, counts):
        print(f"  {cls_idx}: {cnt}")


if __name__ == "__main__":
    main()
