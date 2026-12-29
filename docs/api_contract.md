# EcoWatch AI: API contract (version 2)

This is the agreement between the backend (Reeva) and the frontend (Simoli).
If something here needs to change, both of you agree first and update this file.

All numbers below are made-up examples that show the format. They are not results.

Backend address while developing: `http://127.0.0.1:8000`

## 1. Health check

`GET /health`

```json
{
  "status": "ok",
  "model_loaded": false,
  "earth_engine_connected": true
}
```

## 2. Analyze an area

`POST /analyze`

### Request (frontend sends)

```json
{
  "area": { "west": 92.930, "south": 23.150, "east": 92.950, "north": 23.170 },
  "before": { "start": "2024-01-01", "end": "2024-03-31" },
  "after": { "start": "2026-01-01", "end": "2026-03-31" }
}
```

- `area` is the box the user draws on the map.
- `before` and `after` are date ranges, not single days, so that cloudy pictures can be skipped.
- Starting size limit: 5 km x 5 km. This may change after testing.

### Response (backend returns)

```json
{
  "status": "ok",
  "method": "ndvi_baseline",
  "area_hectares": 454.0,
  "loss_hectares": 6.2,
  "loss_percent": 1.4,
  "confidence": null,
  "cloud": {
    "before_clear_percent": 96,
    "after_clear_percent": 88,
    "warning": null
  },
  "images": {
    "before_url": "https://example.com/before.png",
    "after_url": "https://example.com/after.png",
    "mask_url": "https://example.com/mask.png"
  },
  "patches": {
    "type": "FeatureCollection",
    "features": [
      {
        "type": "Feature",
        "properties": {
          "id": 1,
          "hectares": 6.2,
          "label": "unclassified"
        },
        "geometry": {
          "type": "Polygon",
          "coordinates": [[
            [92.938, 23.158],
            [92.941, 23.158],
            [92.941, 23.160],
            [92.938, 23.160],
            [92.938, 23.158]
          ]]
        }
      }
    ]
  }
}
```

### Meaning of the fields

| Field | Meaning |
|---|---|
| `method` | `ndvi_baseline` now (no AI). It will change when the trained model is used. |
| `confidence` | `null` for now. With the model: `{ "score": 0 to 1, "level": "low", "medium" or "high" }`. The score is not accuracy. |
| `images` | Temporary links to the pictures. `mask_url` is the after picture with loss in red. |
| `cloud.warning` | `null`, or a sentence to show the user |
| `patches` | The places where forest loss was found. The list is empty if none was found. |
| `label` | `unclassified` for now. Later `jhum`, `lasting_loss` or `too_early`. |

## 3. Errors

If something goes wrong, the backend returns this and never a made-up result:

```json
{
  "status": "error",
  "code": "too_cloudy",
  "message": "The pictures for these dates are too cloudy. Try different dates."
}
```

| Code | When |
|---|---|
| `bad_request` | The area or dates are missing or wrong |
| `area_too_large` | The box is bigger than the limit |
| `too_cloudy` | No usable pictures for the dates |
| `earth_engine_unavailable` | Google Earth Engine cannot be reached |
| `model_unavailable` | The model is not loaded |

## 4. Done by the frontend

- Demo login (not real security, so never ask for a real password)
- PDF report, built from the response
- KML file for field visits, built from `patches`
