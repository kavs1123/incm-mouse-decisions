import gc
import hashlib
import urllib.request
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from . import config as C


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force=False):
    C.RAW.mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in C.RAW_FILES.items():
        path = C.RAW / name
        if path.exists() and not force and sha256(path) == digest:
            print(f"{name}: ok")
            continue
        print(f"{name}: downloading")
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        if sha256(tmp) != digest:
            tmp.unlink()
            raise RuntimeError(f"{name}: checksum mismatch")
        tmp.replace(path)


def iter_sessions():
    """Yield raw session dicts one file at a time; each file is ~1.4 GB in memory."""
    for name, (_, digest) in C.RAW_FILES.items():
        path = C.RAW / name
        if not path.exists():
            raise FileNotFoundError(f"{path} missing, run `python run.py download`")
        # files are pickled, so never load one that fails the checksum
        if sha256(path) != digest:
            raise RuntimeError(f"{name}: checksum mismatch, re-download it")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with np.load(path, allow_pickle=True) as z:
                dat = z["dat"]
        for i in range(len(dat)):
            session, dat[i] = dat[i], None
            yield session
        del dat
        gc.collect()


def session_id(s):
    return f"{s['mouse_name']}_{s['date_exp']}"


def valid_rt_mask(response, rt, direction):
    with np.errstate(invalid="ignore"):
        return ((response != 0) & np.isfinite(rt) & (rt >= C.RT_MIN) & (rt <= C.RT_MAX)
                & (direction == response))


def trial_table(s):
    rt = np.asarray(s["reaction_time"], float)
    df = pd.DataFrame({
        "session": session_id(s),
        "mouse": s["mouse_name"],
        "trial": np.arange(len(s["response"])),
        "contrast_left": s["contrast_left"],
        "contrast_right": s["contrast_right"],
        "response": s["response"].astype(int),
        "rt": rt[:, 0] / 1000.0,
        "rt_direction": rt[:, 1],
        "feedback": s["feedback_type"].astype(int),
        "go_cue": s["gocue"][:, 0],
        "response_time": s["response_time"][:, 0],
    })
    df["delta_c"] = df.contrast_left - df.contrast_right
    df["valid_rt"] = valid_rt_mask(df.response.to_numpy(), df.rt.to_numpy(),
                                   df.rt_direction.to_numpy())
    return df


def active_units(spks):
    baseline_hz = spks[:, :, :C.STIM_BIN].mean(axis=(1, 2)) / C.BIN
    return baseline_hz >= C.MIN_BASELINE_HZ


def preprocess():
    C.NEURAL.mkdir(parents=True, exist_ok=True)
    trials, sessions = [], []
    for s in iter_sessions():
        sid = session_id(s)
        df = trial_table(s)
        trials.append(df)
        area = np.asarray(s["brain_area"])
        keep = active_units(s["spks"])
        units = {a.lower(): s["spks"][(area == a) & keep] for a in ("VISp", "MOs")}
        sessions.append({
            "session": sid, "mouse": s["mouse_name"], "n_trials": len(df),
            "n_valid_rt": int(df.valid_rt.sum()),
            "n_visp_raw": int((area == "VISp").sum()), "n_visp": len(units["visp"]),
            "n_mos_raw": int((area == "MOs").sum()), "n_mos": len(units["mos"]),
        })
        if max(len(u) for u in units.values()) >= C.MIN_UNITS:
            np.savez_compressed(C.NEURAL / f"{sid}.npz", **units)
        print(f"{sid}: {len(df)} trials, VISp {len(units['visp'])}, MOs {len(units['mos'])}")
    trials = pd.concat(trials, ignore_index=True)
    sessions = pd.DataFrame(sessions)
    trials.to_csv(C.PROCESSED / "trials.csv", index=False)
    sessions.to_csv(C.PROCESSED / "sessions.csv", index=False)
    drive = visp_drive(trials)
    np.savez(C.PROCESSED / "visp_drive.npz", **drive)
    return trials, sessions, drive


def load_trials():
    return pd.read_csv(C.PROCESSED / "trials.csv")


def load_sessions():
    return pd.read_csv(C.PROCESSED / "sessions.csv")


def load_units(sid, area):
    with np.load(C.NEURAL / f"{sid}.npz") as z:
        return z[area.lower()]


def load_drive():
    with np.load(C.PROCESSED / "visp_drive.npz") as z:
        return {k: z[k] for k in z.files}


def population_response(spks, trial_groups):
    """sqrt of each unit's smoothed PSTH, averaged over units, minus pre-stimulus baseline."""
    sigma = C.DRIVE_SMOOTH_S / C.BIN
    out = []
    for idx in trial_groups:
        psth = spks[:, idx].mean(axis=1) / C.BIN
        psth = gaussian_filter1d(psth, sigma, axis=-1)
        pop = np.sqrt(np.clip(psth, 0, None)).mean(axis=0)
        out.append(pop - pop[:C.STIM_BIN].mean())
    return np.array(out)


def visp_drive(trials):
    """Left-hemisphere VISp response to each contralateral (right) and ipsilateral (left) contrast.

    Only the left hemisphere was recorded, so the model mirrors `contra` onto both screens.
    """
    contra, ipsi, n_units, used = [], [], 0, []
    for sid, df in trials.groupby("session", sort=False):
        path = C.NEURAL / f"{sid}.npz"
        if not path.exists():
            continue
        spks = load_units(sid, "VISp")
        if len(spks) < C.MIN_UNITS:
            continue
        cl, cr = df.contrast_left.to_numpy(), df.contrast_right.to_numpy()
        contra.append(population_response(spks, [np.flatnonzero(cr == c) for c in C.CONTRASTS]))
        ipsi.append(population_response(spks, [np.flatnonzero(cl == c) for c in C.CONTRASTS]))
        n_units += len(spks)
        used.append(sid)
    contra, ipsi = np.array(contra), np.array(ipsi)
    return {
        "time": C.TIME, "contrasts": np.array(C.CONTRASTS),
        "contra": contra.mean(0), "ipsi": ipsi.mean(0),
        "contra_sem": contra.std(0, ddof=1) / np.sqrt(len(contra)),
        "ipsi_sem": ipsi.std(0, ddof=1) / np.sqrt(len(ipsi)),
        "sessions": np.array(used), "n_units": np.array(n_units),
    }


def psychometric(trials):
    """Per delta_c: P(left | moved), P(no-go), with SEM across sessions."""
    per_session = (trials.assign(left=trials.response == 1, nogo=trials.response == 0,
                                 moved=trials.response != 0)
                   .groupby(["session", "delta_c"])
                   .apply(lambda g: pd.Series({
                       "p_left": g.left.sum() / max(g.moved.sum(), 1),
                       "p_nogo": g.nogo.mean(), "n": len(g)}), include_groups=False)
                   .reset_index())
    return (per_session.groupby("delta_c")
            .agg(p_left=("p_left", "mean"), p_left_sem=("p_left", "sem"),
                 p_nogo=("p_nogo", "mean"), p_nogo_sem=("p_nogo", "sem"),
                 n_trials=("n", "sum"), n_sessions=("session", "nunique"))
            .reset_index())


def chronometric(trials):
    """Median valid RT by |delta_c| and outcome, with SEM of per-session medians."""
    t = trials[trials.valid_rt & (trials.delta_c != 0)].copy()
    t["abs_dc"] = t.delta_c.abs()
    t["outcome"] = np.where(np.sign(t.delta_c) == t.response, "correct", "error")
    per_session = t.groupby(["session", "abs_dc", "outcome"]).rt.median().rename("rt").reset_index()
    summary = (per_session.groupby(["abs_dc", "outcome"])
               .agg(rt_median=("rt", "mean"), rt_sem=("rt", "sem"), n_sessions=("session", "nunique"))
               .reset_index())
    counts = t.groupby(["abs_dc", "outcome"]).size().rename("n_trials").reset_index()
    return summary.merge(counts, on=["abs_dc", "outcome"])
