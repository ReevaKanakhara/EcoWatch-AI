"""Download real Sentinel-2 pictures of one area for two date ranges."""

from pathlib import Path

import ee
import requests

PROJECT_ID = "ecowatch-ai-2026"

# A small box in Mizoram (about 2 km x 2 km)
AREA = {"west": 92.930, "south": 23.150, "east": 92.950, "north": 23.170}

# Dry-season months, when there are usually fewer clouds.
# The end date itself is not included.
PERIODS = {
    "before": ("2024-01-01", "2024-04-01"),
    "after": ("2026-01-01", "2026-04-01"),
}

# Cloud Score+ goes from 0 (cloudy) to 1 (clear)
CLEAR_THRESHOLD = 0.60

OUTPUT_DIR = Path(__file__).parent / "outputs"


def get_picture(region, start, end):
    """Combine the clear pixels from all satellite passes in the date range."""
    sentinel = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(region)
        .filterDate(start, end)
    )

    count = sentinel.size().getInfo()
    if count == 0:
        raise RuntimeError(f"No satellite pictures between {start} and {end}")

    cloud_scores = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")

    def remove_clouds(image):
        return image.updateMask(image.select("cs").gte(CLEAR_THRESHOLD))

    picture = (
        sentinel.linkCollection(cloud_scores, ["cs"])
        .map(remove_clouds)
        .median()
        .select(["B4", "B3", "B2", "B8"])
    )
    return picture, count


def clear_percent(picture, region):
    """How much of the box has at least one clear pixel."""
    value = (
        picture.select("B4")
        .mask()
        .gt(0)
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=region,
            scale=10,
            maxPixels=10_000_000,
        )
        .get("B4")
        .getInfo()
    )
    return round(value * 100, 1)


def save_png(picture, region, path):
    """Save a natural-colour PNG of the picture."""
    url = picture.getThumbURL(
        {
            "bands": ["B4", "B3", "B2"],
            "min": 0,
            "max": 3000,
            "region": region,
            "dimensions": 512,
            "format": "png",
        }
    )
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    path.write_bytes(response.content)


def main():
    ee.Initialize(project=PROJECT_ID)
    region = ee.Geometry.Rectangle(
        [AREA["west"], AREA["south"], AREA["east"], AREA["north"]]
    )
    OUTPUT_DIR.mkdir(exist_ok=True)

    for name, (start, end) in PERIODS.items():
        print(f"Getting the '{name}' picture...")
        picture, count = get_picture(region, start, end)
        path = OUTPUT_DIR / f"{name}.png"
        save_png(picture, region, path)
        print(f"  Satellite passes used: {count}")
        print(f"  Clear area: {clear_percent(picture, region)}%")
        print(f"  Saved: {path}")

    print("Done.")


if __name__ == "__main__":
    main()