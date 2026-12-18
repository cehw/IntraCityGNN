"""Issue a six-hour forecast from a trained model or a search's selected ensemble."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .data import WEEK, read_observations
from .train import build_predictor, predict


def _same_metadata(observed, trained):
    """Allow exact matches or the rounding of either value to float32."""
    return np.all((observed == trained)
                  | (observed == trained.astype(np.float32))
                  | (observed.astype(np.float32) == trained))


def _member(folder, observations, device):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    settings = summary["settings"]
    history = settings["history"]
    if len(observations) < history:
        raise ValueError(f"{folder.name} needs {history} hourly observations through the origin")
    window = observations[-history:].astype(np.float64, copy=True)
    if not np.isfinite(window).all():
        raise ValueError("Forecast history contains non-finite observations")
    coordinates = np.asarray(summary["coordinates"])
    if window.shape[1] != len(coordinates) or not _same_metadata(window[:, :, 6:8], coordinates):
        raise ValueError("Station coordinates and order must match training throughout the history")
    altitude = np.asarray(summary["altitude"])
    if not _same_metadata(window[:, :, 8], altitude):
        raise ValueError("Station altitude must match training throughout the history")

    # Keep the static features identical to those used for the graph and scaler.
    window[:, :, 6:8] = coordinates
    window[:, :, 8] = altitude
    mean = np.asarray(summary["feature_mean"])
    scale = np.asarray(summary["feature_scale"])
    x = torch.as_tensor((window - mean) / scale, dtype=torch.float32, device=device)
    model, edges = build_predictor(settings, coordinates, device)
    state = torch.load(folder / "model.pth", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    output = predict(model, x.transpose(0, 1).unsqueeze(0), edges)[0].cpu().numpy()
    return coordinates, output * np.float32(scale[0]) + np.float32(mean[0])


@torch.inference_mode()
def forecast(run, data, *, origin=None, device="cpu"):
    """Return the origin hour, [station, lon/lat] coordinates and [station, lead] °C.

    The origin is the last observed hour, defaulting to the end of the input.
    Each selected trial uses its own history length and training normalization.
    """
    run = Path(run)
    values, start = read_observations(Path(data))
    when = start + len(values) - 1 if origin is None else np.datetime64(origin)
    if when != when.astype("datetime64[h]") or not start <= when < start + len(values):
        raise ValueError("The origin must be a whole hour within the observation period")
    hour = when.astype("datetime64[h]")
    stop = int((hour - start) / np.timedelta64(1, "h")) + 1
    observations = values[:stop]

    search = run / "search.json"
    if search.is_file():
        names = json.loads(search.read_text(encoding="utf-8"))["selected"]
        if not names:
            raise ValueError("The search did not select any models")
        members = [run / name for name in names]
    else:
        members = [run]
    coordinates, forecasts = zip(*(_member(folder, observations, device) for folder in members))
    return hour, coordinates[0], np.mean(forecasts, axis=0, dtype=np.float64)


def write_csv(output, origin, coordinates, predictions):
    """Write one row per station and lead, using zero-based station indices."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["station_index", "lon", "lat", "origin", "lead_hours",
                         "valid_time", "temperature_c"])
        for station, (lon, lat) in enumerate(coordinates):
            for lead, temperature in enumerate(predictions[station], start=1):
                writer.writerow([station, lon, lat, origin, lead, origin + lead, temperature])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Training or search output directory")
    parser.add_argument("--data", type=Path, default=WEEK)
    parser.add_argument("--origin", help="Last observed hour, e.g. 2019-02-03T23 (default: latest)")
    parser.add_argument("--output", type=Path, required=True, help="New forecast CSV file")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    hour, coordinates, temperatures = forecast(
        args.run, args.data, origin=args.origin, device=args.device
    )
    write_csv(args.output, hour, coordinates, temperatures)
    print(f"Wrote {temperatures.size} forecasts from {hour} to {args.output}")


if __name__ == "__main__":
    main()
