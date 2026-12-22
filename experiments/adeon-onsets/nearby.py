"""T-1152: a receiver challenge, not a test of animal behaviour.

Use the merged detector. No downloads. Without arguments use synthetic noise;
with the specified spent March FLAC also vary the lead-in to the third train.
Each row is one paired condition, not an independent encounter.
"""

import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import acoustic as ac
import forecast as f

SHA = "6a6994781c0087959a89a6ea97479f957bdbb4fe434285225002b5a6b902946f"
FS = ac.FS
DURATION = 40
N = 24


def scene(
    seed: int, level: float, kind: str, deg: float = 0, ratio: float = 1.0
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    if (
        not 0 <= seed < N
        or level not in (8, 16)
        or kind not in ("steady", "fast", "turn", "steady+", "both")
    ):
        raise ValueError("invalid synthetic scene")
    if (
        kind in ("steady+", "both")
        and (deg not in (4.5, 6, 9) or ratio not in (1.0, 0.9))
    ) or (kind not in ("steady+", "both") and (deg != 0 or ratio != 1.0)):
        raise ValueError("invalid direction/period settings")
    # Injection is downstream of any propagation: arrival times at corner Ch3.
    # Direction in the two horizontal arms, at unit speed 5.26 samples/arm.
    rng = np.random.default_rng(45120 + seed)
    audio = rng.standard_normal((DURATION * FS, 4), dtype="f") * 0.001
    a0 = 22.0 - np.cumsum(np.r_[0, rng.uniform(0.784, 0.816, 19)])[::-1]
    fast = kind in ("fast", "turn", "both")
    a = np.r_[
        a0, 22.0 + np.cumsum(rng.uniform(0.784, 0.816, 21) * (0.5 if fast else 1.0))
    ]
    b0 = 28.05 - np.cumsum(np.r_[0, rng.uniform(0.905, 0.955, 23)])[::-1]
    b = np.r_[b0, b0[-1] + np.cumsum(np.r_[0.46, 0.44, 0.47, np.repeat(0.93, 9)])]
    c = (
        22.0
        + 0.8 * (seed + 0.5) / N
        + np.cumsum(np.r_[0, rng.uniform(0.784, 0.816, 20) * ratio])
    )
    truth = {}
    for key, times, theta in [("A", a, 23.0), ("B", b, 121.0), ("C", c, 23.0 + deg)]:
        if key == "C" and kind not in ("steady+", "both"):
            continue
        truth[key] = times
        for t in times:
            angle = np.radians(
                theta
                + (
                    min(max(t - 22, 0) / 1.2, 1) * 6.0
                    if key == "A" and kind == "turn"
                    else 0.0
                )
            )
            delay = 5.26 * np.array([0, np.sin(angle), 0, -np.cos(angle)])
            ctr = round(t * FS)
            ix = np.arange(-56, 57)
            z = ix[:, None] + delay[None, :] + (ctr - t * FS)
            # Short broadband analytic pulse, continuous fractional interchannel lags.
            phase = rng.uniform(-np.pi, np.pi)
            carrier = rng.uniform(2850.0, 3450.0)
            w = np.exp(-0.5 * (z / 7.0) ** 2) * np.cos(
                phase + 2 * np.pi * (carrier * z / FS + 0.0028 * z * z)
            )
            audio[ctr + ix] += 0.001 * (16 if key == "B" else level) * w
    return audio, truth


def flags(a):
    p, q = a[-4::2, 1:4], a[-3::2, 1:4]
    return min(p[0] @ p[1], q[0] @ q[1]) >= np.cos(np.radians(2)) and (
        p @ q.T
    ).max() <= np.cos(np.radians(3))


def label(times, truth):
    result = ""
    for t in times:
        near = [k for k, x in truth.items() if np.min(np.abs(x - t)) <= 0.003]
        result += near[0] if len(near) == 1 else "?"
    return result


def scenes(bg: np.ndarray, seed: int):
    if bg.shape != (40 * FS, 4) or bg.dtype != np.float32 or not np.isfinite(bg).all():
        raise ValueError("40 s four-channel float32 required")
    scale = (
        np.median(
            abs(
                sosfilt(
                    butter(3, [1900, 7400], fs=FS, btype="bandpass", output="sos"),
                    bg[:, 0],
                )
            )
        )
        / 0.67449
    )
    if not scale > 0:
        raise ValueError("no background")
    noise = (
        np.random.default_rng(45120 + seed).standard_normal(bg.shape, dtype="f") * 0.001
    )
    for kind in ("steady", "fast", "steady+"):
        raw, truth = scene(seed, 16, kind, 4.5 if kind == "steady+" else 0)
        x = bg + (raw - noise) * np.float32(scale / 0.001)
        yield kind, x, truth
        if kind != "steady+":
            continue
        earlier = truth["C"][0] - 0.8 * np.arange(8, 0, -1)
        t = {**truth, "C": np.r_[earlier, truth["C"]]}
        # Extend C without moving or resampling the existing A/B/C pulses.
        theta = np.radians(27.5)
        lag = 5.26 * np.array([0, np.sin(theta), 0, -np.cos(theta)])
        for mode in ("ramp", "present"):
            y = x.copy()
            rng = np.random.default_rng(735 + seed)
            for i, at in enumerate(earlier):
                k = round(at * FS)
                ix = np.arange(-56, 57)
                z = ix[:, None] + lag[None, :] + (k - at * FS)
                phase = rng.uniform(-np.pi, np.pi)
                carrier = rng.uniform(2850.0, 3450.0)
                pulse = np.exp(-0.5 * (z / 7.0) ** 2) * np.cos(
                    phase + 2 * np.pi * (carrier * z / FS + 0.0028 * z * z)
                )
                y[k + ix] += scale * 16 * (i / 8 if mode == "ramp" else 1) * pulse
            yield mode, y, t


def score(x: np.ndarray, truth: dict[str, np.ndarray]):
    rows, tr, _ = f.analyze(f.select(ac.detect(x)), 40)
    found = []
    for r in rows:
        if not (r["cue"] and 22 <= r["t"] < 26):
            continue
        a = tr[r["A"]]
        b = tr[r["B"]]
        j = r["ia"]
        k = r["ib"]
        end = r["end"] if r["end"] >= 0 else k
        az = np.degrees(np.arctan2([a[j, 1], b[k, 1]], [-a[j, 2], -b[k, 2]]))
        if not (10 < az[0] < 45 and 105 < az[1] < 135):
            continue
        ta = a[j - 9 : j + 1, 0]
        tb = b[end - 9 : end + 1, 0]
        if r["y"] == 1 and r["end"] < 0:
            raise ValueError("positive without endpoint")
        found.append(
            [
                r["t"],
                r["y"],
                r["reason"],
                label(ta, truth),
                label(tb, truth),
                int(flags(a[: j + 1])),
                ";".join(str(round(t * FS)) for t in ta),
                ";".join(str(round(t * FS)) for t in tb),
            ]
        )
    if len(found) > 1:
        raise ValueError("multiple pairs: extend output schema before counting")
    return found[0] if found else ["", "-", "no_pair", "", "", "", "", ""]


def main(path: Path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("wrong recording")
    full = ac.decode(path)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "block",
            "seed",
            "mode",
            "t",
            "y",
            "reason",
            "A",
            "B",
            "veto",
            "a_samples",
            "b_samples",
        ]
    )
    for block in range(12):
        bg = full[block * 40 * FS : (block + 1) * 40 * FS]
        out.writerow([block, "", "bg", *score(bg, {})])
        for trial in (0, 1):
            seed = (block * 5 + 12 * trial) % 24
            for kind, x, truth in scenes(bg, seed):
                out.writerow([block, seed, kind, *score(x, truth)])
        sys.stdout.flush()


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if len(sys.argv) == 2:
        main(Path(sys.argv[1]))
    elif len(sys.argv) == 1:
        writer.writerow(
            [
                "seed",
                "mode",
                "t",
                "y",
                "reason",
                "A",
                "B",
                "veto",
                "a_samples",
                "b_samples",
            ]
        )
        for seed in range(N):
            for mode in ("steady", "steady+", "different", "fast", "turn"):
                kind = "steady+" if mode == "different" else mode
                x, truth = scene(
                    seed,
                    16,
                    kind,
                    4.5 if kind == "steady+" else 0,
                    0.9 if mode == "different" else 1.0,
                )
                writer.writerow([seed, mode, *score(x, truth)])
    else:
        raise SystemExit("usage: nearby.py [AMAR705.20200322T043958Z.flac]")
