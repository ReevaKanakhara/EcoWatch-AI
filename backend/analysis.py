"""Run the change analysis for any area and date ranges chosen by the user."""

from datetime import timedelta

import ee

from satellite import clear_percent, get_picture

# Starting values. We will tune them using places we have checked.
MIN_NDVI_BEFORE = 0.50  # the pixel had good vegetation earlier
MIN_NDVI_DROP = 0.20    # and its greenness fell by at least this much
MIN_PIXELS = 10         # ignore patches under 10 pixels (0.1 hectare)
WATER_BUFFER_M = 20     # also ignore this strip around water

MIN_CLEAR_PERCENT = 20   # below this we refuse to give a result
WARN_CLEAR_PERCENT = 80  # below this we warn the user


class TooCloudyError(Exception):
    """There is not enough clear picture to judge the area."""


def utm_crs(area):
    """Map projection measured in metres for the centre of the area."""
    lon = (area["west"] + area["east"]) / 2
    lat = (area["south"] + area["north"]) / 2
    zone = int((lon + 180) // 6) + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def water_mask(before, after):
    """Pixels that look like water in either period, plus a small buffer."""
    water_before = before.normalizedDifference(["B3", "B8"]).gt(0)
    water_after = after.normalizedDifference(["B3", "B8"]).gt(0)
    return water_before.Or(water_after).focalMax(
        radius=WATER_BUFFER_M, units="meters"
    )


def period_picture(region, start, end):
    """Picture for a date range. The end date is included."""
    try:
        picture, _ = get_picture(
            region, start.isoformat(), (end + timedelta(days=1)).isoformat()
        )
    except RuntimeError as error:
        raise TooCloudyError(str(error)) from error
    return picture


def thumbnail(image, region):
    return image.getThumbURL(
        {"region": region, "dimensions": 512, "format": "png"}
    )


def run_analysis(area, before_dates, after_dates):
    region = ee.Geometry.Rectangle(
        [area["west"], area["south"], area["east"], area["north"]]
    )
    crs = utm_crs(area)

    before = period_picture(region, *before_dates)
    after = period_picture(region, *after_dates)

    before_clear = clear_percent(before, region)
    after_clear = clear_percent(after, region)
    lowest = min(before_clear, after_clear)
    if lowest < MIN_CLEAR_PERCENT:
        raise TooCloudyError("Less than 20% of the area is clear")

    warning = None
    if lowest < WARN_CLEAR_PERCENT:
        warning = "Clouds hide part of this area, so some loss may be missed."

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
    patch_size = loss.connectedPixelCount(100, True).reproject(crs=crs, scale=10)
    patches = loss.updateMask(patch_size.gte(MIN_PIXELS))

    total_m2 = region.area(1).getInfo()
    loss_m2 = (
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

    def describe(feature):
        shape = feature.geometry().transform("EPSG:4326", 1)
        return ee.Feature(
            shape,
            {"hectares": shape.area(1).divide(10000), "label": "unclassified"},
        )

    shapes = (
        patches.reduceToVectors(
            geometry=region,
            crs=crs,
            scale=10,
            geometryType="polygon",
            eightConnected=True,
            maxPixels=10_000_000,
        )
        .map(describe)
        .getInfo()
    )

    features = []
    for number, feature in enumerate(shapes["features"], start=1):
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "id": number,
                    "hectares": round(feature["properties"]["hectares"], 2),
                    "label": feature["properties"]["label"],
                },
                "geometry": feature["geometry"],
            }
        )

    colours = {"bands": ["B4", "B3", "B2"], "min": 0, "max": 3000}
    after_colour = after.visualize(**colours)
    red = patches.visualize(min=0, max=1, palette=["ff0000"])

    return {
        "status": "ok",
        "method": "ndvi_baseline",
        "area_hectares": round(total_m2 / 10000, 1),
        "loss_hectares": round(loss_m2 / 10000, 2),
        "loss_percent": round(100 * loss_m2 / total_m2, 2),
        "confidence": None,
        "cloud": {
            "before_clear_percent": before_clear,
            "after_clear_percent": after_clear,
            "warning": warning,
        },
        "images": {
            "before_url": thumbnail(before.visualize(**colours), region),
            "after_url": thumbnail(after_colour, region),
            "mask_url": thumbnail(after_colour.blend(red), region),
        },
        "patches": {"type": "FeatureCollection", "features": features},
    }
