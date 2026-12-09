# cat-tracker
Per-cat litter/eat/drink recognition and food intake accounting

| Directory | What |
|---|---|
| `phone-npu/` | Resident YOLOv8 inference service for Snapdragon 8 Gen 3 phone NPUs (C++, QNN HTP v75), shell user, HTTP |
| `gateway/` | Frigate `zmq` detector gateway: routes to the phones (weighted, circuit breakers, 200 ms budget), metrics, Bark alerts; plus the phone supervisor and the Frigate protocol test client |

Builds and tests run in GitHub Actions (`.github/workflows/detector.yml`).
