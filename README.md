# T20 Forecast

Win chances and player forecasts for men's T20 cricket, updated every day, with a public record of every prediction.

A neural network trained on about two million balls gives the chance of each outcome on every ball. A simulator then plays each match 10,000 times. On 2,017 past matches it had not seen, it picked 60% of winners in leagues and 75% in national-team matches.

- `site/predictions.json` holds every prediction. Each one is locked before the match day begins anywhere in the world.
- `.github/workflows/update.yml` runs `build_site.py --daily` once a day and publishes the website.
- `README.txt` explains how to train the models on your own computer.

**Data.** Match data: [Cricsheet](https://cricsheet.org), Open Data Commons Attribution License. Fixtures, results and bowling types (`tables/styles.csv`): Wikipedia contributors, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

A hobby project. Not betting advice.
