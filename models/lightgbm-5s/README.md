# lightgbm-5s

The model `quantlab live demo` trades. It predicts each symbol's mid price 5 seconds ahead from
the 26 order-book features of Stage 5, and was trained on the hour recorded off the exchange for
Stage 5 (session 20261203-232448, its 12 bots on seed 7).

- **Out of sample** (walk-forward over that hour, 9 folds, 45 minutes of predictions): IC 0.478
  (t 15.3), and the direction right 64.3% of the time
- **`model.json`:** the features in order and their fingerprint (a trader refuses a model built for
  other features), the z-score scaling, the calibration from a prediction to the expected move in
  basis points (move = -0.50 + 20.02 x prediction), and how it was trained
- **`model.txt`:** the booster, 188 trees, in LightGBM's own text format. There is no pickle, so
  loading the model cannot run code

To train your own on a recording of your exchange:

```bash
quantlab lob record --seconds 3600            # an hour of the exchange's order books
quantlab live train --model lightgbm          # walk-forward record, calibration, final fit
quantlab live run <name> --minutes 40         # the name it printed, or this folder's path
```
