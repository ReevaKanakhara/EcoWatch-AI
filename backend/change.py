"""Mark places where vegetation dropped between the two periods (no AI model)."""

import ee
import requests

from satellite import AREA, OUTPUT_DIR, PERIODS, PROJECT_ID, get_picture

# Starting values. We will tune them using places we have checked.
MIN_NDVI_BEFORE = 0.50  # the pixel had good vegetation earlier
MIN_NDVI_DROP = 0.20    # and its greenness fell by at least this much
MIN_PIXELS = 10         # ignore patches under 10 pixels (0.1 hectare)
WATER_BUFFER_M = 20     # also ignore this strip around water


def utm_crs():
    """Map projection measured in metres for the centre of the area."""
    lon = (AREA["west"] + AREA["east"]) / 2
    lat = (AREA["south"] + AREA["north"]) / 2
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def water_mask(before, after):
    """Pixels that look like water in either period, plus a small buffer."""
    water_before = before.normalizedDifference(["B3", "B8"]).gt(0)
    water_after = after.normalizedDifference(["B3", "B8"]).gt(0)
    return water_before.Or(water_after).focalMax(
        radius=WATER_BUFFER_M, units="meters"
    )


def main():
    ee.Initialize(project=PROJECT_ID)
    region = ee.Geometry.Rectangle(
        [AREA["west"], AREA["south"], AREA["east"], AREA["north"]]
    )
    OUTPUT_DIR.mkdir(exist_ok=True)
    crs = utm_crs()

    print("Comparing the two periods...")
    before, _ = get_picture(region, *PERIODS["before"])
    after, _ = get_picture(region, *PERIODS["after"])

    ndvi_before = before.normalizedDifference(["B8", "B4"])
    ndvi_after = after.normalizedDifference(["B8", "B4"])
    drop = ndvi_before.subtract(ndvi_after)

    loss = (
        drop.gte(MIN_NDVI_DROP)
        .And(ndvi_before.gte(MIN_NDVI_BEFORE))
        .And(water_mask(before, after).Not())
        .selfMask()
        .reproject(crs=crs, scale=10)
    )
    # Count patch sizes on the 10 m grid, whatever size the picture is
    patch_size = loss.connectedPixelCount(100, True).reproject(crs=crs, scale=10)
    patches = loss.updateMask(patch_size.gte(MIN_PIXELS))

    square_metres = (
        ee.Image.pixelArea()
        .updateMask(patches)
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=region,
            crs=crs,
            scale=10,
            maxPixels=10_000_000,
        )
        .get("area")
        .getInfo()
    )

    background = after.visualize(bands=["B4", "B3", "B2"], min=0, max=3000)
    red = patches.visualize(min=0, max=1, palette=["ff0000"])
    url = background.blend(red).getThumbURL(
        {"region": region, "dimensions": 512, "format": "png"}
    )
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    path = OUTPUT_DIR / "change.png"
    path.write_bytes(response.content)

    print(f"  Possible vegetation loss: {square_metres / 10000:.2f} hectares")
    print(f"  Saved: {path}")


if __name__ == "__main__":
    main()