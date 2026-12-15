| run | code bits | probe 10-15 m | sign bits | probe 15-20 m | right color | image error |
|---|---|---|---|---|---|---|
| VAE, 32 gaussian numbers | 25 | 67.1 % | 0.09 | 60.0 % | 69.8 % | 13.6/255 |
| same VAE, seed 1 | 26 | 67.8 % | 0.09 | 60.5 % | 71.1 % | 13.6/255 |
| VAE, decoder twice as wide | 26 | 69.1 % | 0.11 | 60.1 % | 77.2 % | 12.9/255 |
| VAE, KL tolerance 64 nats | 89 | 60.3 % | 0.03 | 55.8 % | 76.3 % | 11.7/255 |
| VAE, 58 % sign frames per batch (labels) | 26 | 79.8 % | 0.27 | 63.8 % | 86.5 % | 13.6/255 |
| VQ-VAE, 3 tokens | 21 | 48.4 % | 0.00 | 48.1 % | 58.6 % | 20.3/255 |
| VQ-VAE, 64 tokens | 86 | 80.2 % | 0.28 | 66.6 % | 96.2 % | 12.5/255 |
| VQ-VAE, 512 tokens | 119 | 87.2 % | 0.45 | 71.4 % | 99.5 % | 12.0/255 |
