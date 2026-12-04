# ASMR on YouTube: a multilingual, longitudinal analysis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23398907.svg)](https://doi.org/10.5281/zenodo.23398907)

Code for collecting, enriching and analysing metadata of explicitly labelled ASMR videos on YouTube, and for reproducing the figures, tables and supplementary analyses of a manuscript by Md Shadab Alam and Pavlo Bazilinskyy (2026), currently under double-anonymous review. Its title is not given here until the review is over.

This is a descriptive platform-metadata study. It describes what is produced and how attention is distributed. It does not measure viewers, sleep quality, wellbeing, subjective ASMR experiences, or causal effects.

[![Word cloud of the 200 most frequent words in ASMR video titles](figures/wordcloud_title.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/wordcloud_title.html)

## What we did

1. **Built a sampling frame** of 93,785 video identifiers for the query "ASMR", uploaded between 1 January 2008 and 31 August 2026, in consecutive three-month upload windows. The frame came from an earlier collection that combined YouTube Data API search with `pytubefix` search (see [Collect a new dataset](#collect-a-new-dataset) for why we no longer use `pytubefix`).
2. **Re-retrieved all metadata through the official YouTube Data API only** (`asmr.collection.refresh_api`) on 4 December 2026, 14:17 to 14:23 UTC, with one API key and 2,191 requests: no search, scraping or downloads. All counts therefore form one cross-section. 86,467 videos were still available; after the inclusion rules (title contains "asmr", at least 59 seconds, uploaded in the study window) **86,150 videos from 15,666 channels in 89 language categories** remain.
3. **Derived** views per day (relative to the retrieval time), engagement, duration buckets, language (creator-declared, grouped by base language), title-style features and ten rule-based textual theme labels.
4. **Measured** how supply diversified over time and how concentrated attention is (Gini coefficients, top shares, Herfindahl-Hirschman index, entropy).
5. **Compared** how duration, themes, language and title style relate to views per day and engagement, with pooled models, a pooled model on the matched sample, and models with channel fixed effects, and checked the results in eight subsets.
6. **Audited** the text labels and the clustering for sensitivity to language, text field, scaling and the number of clusters.

```mermaid
flowchart LR
    I[(video ids<br/>sampling frame)] --> A[asmr.collection.refresh_api<br/>official API only, one key]
    A --> C[(data_api/asmr_results.json<br/>not shared)]
    C --> D[asmr.analysis.publication<br/>derived measures, themes,<br/>tables, figures, clusters, UMAP]
    D --> E[(_output/analysis/<br/>enriched dataset)]
    E --> F[asmr.analysis.supplementary<br/>label audit, diversification, models,<br/>duration reversal, robustness,<br/>driving case study, cluster diagnostics]
    D --> G[figures/]
    F --> G
```

## Main findings

All numbers come from the API-only retrieval of 4 December 2026 (86,150 videos), with views per day measured up to the retrieval time. The figures behind each finding are in the [figure gallery](#figure-gallery).

**The genre broadened and diversified.** Active channels grew from 302 (2008 to 2011) to 6,866 (2020 to 2023). The share of uploads from the most prolific 1% of channels fell from 85.3% to 28.4% (18.5% in 2024 to 2026). The non-English share rose from 3.2% to 34.2%, the number of language categories in a period from 21 to 62, and the normalised entropy of theme labels from 0.65 to 0.93 (`ecosystem_diversification`).

**Attention is extremely concentrated.** The Gini coefficient of views across videos is 0.91. The top 1% of videos hold 48.1% of all views, the top 10% hold 85.5%, and the top 1% of channels hold 64.4%. The median video gets 31.8 views per day against a mean of 1,307, and 62% of channels uploaded a single labelled ASMR video (`ecosystem_diversification`, `duration_vs_views`).

**Means mislead.** Videos under 10 minutes have the highest mean views per day (2,684) but the lowest median (1.4), a mean 1,939 times the median (`duration_reversal`, panel a). Ranked by mean, mukbang and no-talking videos lead; ranked by median, ear-focused, sleep and role-play videos lead.

**Pooled comparisons confound format with creator.** In a pooled model, videos under 10 minutes get 73.9% fewer views per day than 10 to 30 minute videos, and videos over 3 hours show no clear difference (+14%). Within the same channel the short-video gap is 7.6% and not significant, and videos over 3 hours get 193% more views per day. The pooled pattern holds on the videos and channels used by the within-channel model, and format explains only 12% of the variation within channels (`duration_reversal`, panel b).

**The within-channel advantage of longer videos is stable.** It is present in all eight subsets (three upload periods, English and non-English videos, and without the most-viewed or most prolific channels): +16% to +35% for 30 to 60 minutes, +59% to +109% for 60 to 180 minutes, and +140% to +644% for videos over 3 hours. The within-channel result for short videos varies between -28% and +10% across subsets (`duration_robustness`).

**Driving and car ASMR is a creator effect too.** A stricter title-only label finds 1,372 driving and car videos (1.6%) from 553 channels. They get a median of 1.57 views per day against 33.4 for all other videos. In the pooled model the label goes with 77.5% fewer views per day (95% CI -89.5% to -52.0%), but within the same channel the gap is 15% and not significant (-28.7% to +1.4%), and the like-rate gap falls from -29.7% to -1.7%. Two thirds of these videos come from specialist channels (at least half of their uploads carry the label), whose median average is 5,063 views per video against 47,818 for the channels of other videos. Uploads peaked in 2020 (344 videos, 4.8% of uploads) and fell to 0.4% in 2024 (`driving_case_study`).

**Text labels are language dependent.** The English-lexical rules find at least one theme in 54.6% of English videos but only 41.3% of non-English videos. Adding non-English stems doubles whisper labels among non-English videos (9.4% to 18.7%) and nearly triples sleep labels (9.0% to 24.1%). The most common theme depends on whether descriptions are searched.

**Cluster structure is weak.** After log-scaling the numeric inputs, k-means is best at k = 4 among k = 2 to 20 (silhouette 0.30, Davies-Bouldin 1.12, resampling ARI 0.996). The clusters separate mainly by attention regime and duration (a large mainstream group of longer videos, a low-attention tail, a group of very short videos with high daily views, and a small group with almost no likes), not by subgenre (`kmeans_k_diagnostics`, `cluster_umap_full_static_umap_full`).

## Figure gallery

> **Note:** The interactive figures are displayed using `htmlpreview.github.io`, which may be blocked on some institutional or education networks. If an interactive figure does not open, try another network or download the corresponding `.html` file from the [`figures/`](figures/) folder and open it in a browser.

Every figure is made with Plotly and written to [`figures/`](figures/) as interactive HTML, PNG and EPS. Click a picture to open the interactive version. Plotly.js is embedded in each HTML file, so the interactive figures also work offline once downloaded.

### Corpus overview

[![Word cloud of video titles](figures/wordcloud_title.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/wordcloud_title.html)
Word cloud of the 200 most frequent words in the titles of all videos, after stopword removal and text cleaning. Font size is proportional to corpus frequency.

[![Word cloud of video descriptions](figures/wordcloud_description.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/wordcloud_description.html)
Word cloud of the 200 most frequent words in the video descriptions, after stopword removal and text cleaning.

[![Word cloud of titles and descriptions](figures/wordcloud_both.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/wordcloud_both.html)
Word cloud of the concatenation of title and description, which is the text used for the theme labels and the clustering.

[![Monthly video counts](figures/monthly_video_counts.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/monthly_video_counts.html)
Number of videos uploaded per month. *Note:* the most recent months are thinly sampled because newly uploaded videos are retrieved less completely.

[![Duration against views](figures/duration_vs_views.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/duration_vs_views.html)
Log-log density heatmap (70 by 70 bins) of video duration against cumulative views. Colour is the logarithm of the number of videos in a cell. Videos with missing or zero duration or views cannot be shown on logarithmic axes.

[![Q-Q plot of log10 views](figures/log_views_qq_plot.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/log_views_qq_plot.html)
Quantile-quantile plot of log10 views against the normal distribution. Departures in both tails show that even the logarithm of views is not normally distributed.

### Supply and concentration of attention

[![Structure of supply and attention over time](figures/ecosystem_diversification.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/ecosystem_diversification.html)
Four panels: (a) uploads and active channels per year (log scale); (b) non-English share of uploads and number of language categories; (c) normalised theme entropy and mean number of theme labels per video; (d) Lorenz curves of cumulative views across videos and channels with Gini coefficients. *Note:* 2026 covers January to August only.

### Language and title style

[![Language growth over the years](figures/language_growth_over_years.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/language_growth_over_years.html)
Uploads per year for the larger language categories.

[![Mean views per day by language](figures/language_mean_views_per_day.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/language_mean_views_per_day.html)
Mean views per day for language categories with at least 20 videos. *Note:* very small categories are noisy.

[![Mean engagement rate by language](figures/language_mean_engagement_rate.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/language_mean_engagement_rate.html)
Mean engagement rate (likes divided by views) for language categories with at least 20 videos.

[![Title length and views](figures/title_length_mean_views.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/title_length_mean_views.html)
Mean views by title-length bucket (up to 5, 6 to 10, 11 to 20, and over 20 words).

[![Title length and engagement](figures/title_length_mean_engagement_rate.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/title_length_mean_engagement_rate.html)
Mean engagement rate by the same title-length buckets.

### Theme labels over time

[![Whisper videos per year](figures/has_whisper_trend_overall_fig.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_whisper_trend_overall_fig.html)
Number of videos per upload year whose title or description matches the whisper rule.

[![No talking videos per year](figures/has_no_talking_trend_overall_fig.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_no_talking_trend_overall_fig.html)
Number of videos per upload year whose title or description matches the no talking rule.

[![Sleep related videos per year](figures/has_sleep_trend_overall_fig.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_sleep_trend_overall_fig.html)
Number of videos per upload year whose title or description matches the sleep related rule.

[![Binaural / 3d audio videos per year](figures/has_binaural_trend_overall_fig.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_binaural_trend_overall_fig.html)
Number of videos per upload year whose title or description matches the binaural / 3D audio rule.

[![Role play videos per year](figures/has_roleplay_trend_overall_fig.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_roleplay_trend_overall_fig.html)
Number of videos per upload year whose title or description matches the role play rule.

[![Ear cleaning / ear focus videos per year](figures/has_ear_cleaning_trend_overall_fig.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_ear_cleaning_trend_overall_fig.html)
Number of videos per upload year whose title or description matches the ear cleaning / ear focus rule.

[![Mukbang / eating videos per year](figures/has_mukbang_trend_overall_fig.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_mukbang_trend_overall_fig.html)
Number of videos per upload year whose title or description matches the mukbang / eating rule.

[![Keyboard / typing videos per year](figures/has_keyboard_trend_overall_fig.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_keyboard_trend_overall_fig.html)
Number of videos per upload year whose title or description matches the keyboard / typing rule.

[![Visual triggers videos per year](figures/has_visual_trend_overall_fig.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_visual_trend_overall_fig.html)
Number of videos per upload year whose title or description matches the visual triggers rule.

[![Driving videos per year](figures/has_drive_trend_overall_fig.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_drive_trend_overall_fig.html)
Number of videos per upload year that match the driving rule.

[![Driving videos per year (legacy name)](figures/drive_trend_overall_fig.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/drive_trend_overall_fig.html)
Copy of the driving trend under the legacy file name used by earlier runs, kept for compatibility.

### Theme labels and attention

[![Views per day with and without whisper](figures/has_whisper_views_per_day_boxplot.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_whisper_views_per_day_boxplot.html)
Views per day for videos with and without the whisper label. Compare medians rather than means, because views per day is heavily skewed.

[![Views per day with and without no talking](figures/has_no_talking_views_per_day_boxplot.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_no_talking_views_per_day_boxplot.html)
Views per day for videos with and without the no talking label. Compare medians rather than means, because views per day is heavily skewed.

[![Views per day with and without sleep related](figures/has_sleep_views_per_day_boxplot.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_sleep_views_per_day_boxplot.html)
Views per day for videos with and without the sleep related label. Compare medians rather than means, because views per day is heavily skewed.

[![Views per day with and without binaural / 3D audio](figures/has_binaural_views_per_day_boxplot.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_binaural_views_per_day_boxplot.html)
Views per day for videos with and without the binaural / 3D audio label. Compare medians rather than means, because views per day is heavily skewed.

[![Views per day with and without driving](figures/has_drive_views_per_day_boxplot.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/has_drive_views_per_day_boxplot.html)
Views per day for videos with and without the driving label. Compare medians rather than means, because views per day is heavily skewed.

### Format, creators and attention (duration)

[![Means versus medians and pooled versus within-channel duration associations](figures/duration_reversal.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/duration_reversal.html)
(a) Mean and median views per day by duration bucket (log scale): short videos have the highest mean and the lowest median. (b) Ratio of views per day relative to videos of 10 to 30 minutes from three models: pooled on all videos, pooled on the videos used by the within-channel model, and within channel with channel and year fixed effects. Error bars are 95% confidence intervals from channel-clustered standard errors.

[![Stability of the duration associations](figures/duration_robustness.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/duration_robustness.html)
The same pooled and within-channel ratios, one panel per duration bucket, in eight subsets: all videos, three upload periods, English and non-English videos, and the corpus without the 1% of channels with the most views or the most uploads.

### Driving and car ASMR (case study)

[![Driving and car ASMR](figures/driving_case_study.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/driving_case_study.html)
(a) Videos with the title-only driving and car label per upload year (bars) and their share of all uploads (line); 2026 covers January to August. (b) Percentage difference in views per day associated with the label in the pooled model, the pooled model on the within-channel sample, and the within-channel model, with 95% confidence intervals from channel-clustered standard errors.

### Clusters (exploratory)

[![K-means elbow curve](figures/kmeans_elbow_both.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/kmeans_elbow_both.html)
Inertia against the number of clusters k. Shown for completeness; k was not chosen from the elbow.

[![Cluster-number diagnostics](figures/kmeans_k_diagnostics.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/kmeans_k_diagnostics.html)
(a) Mean silhouette coefficient, (b) Davies-Bouldin index and (c) stability under 80% subsampling (mean adjusted Rand index) for k = 2 to 20. The dotted line marks the reported k = 4.

[![Cluster sizes, UMAP run](figures/cluster_sizes_umap.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/cluster_sizes_umap.html)
Number of videos in each of the four clusters (UMAP run).

[![Mean views per day by cluster, UMAP run](figures/cluster_mean_views_per_day_umap.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/cluster_mean_views_per_day_umap.html)
Mean views per day in each cluster (UMAP run).

[![UMAP scatter coloured by cluster](figures/cluster_scatter_embedding_umap.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/cluster_scatter_embedding_umap.html)
Sampled two-dimensional UMAP projection of the feature space (text, duration, engagement, views per day and language), coloured by k-means cluster, with circles around the clusters.

[![Research-style UMAP](figures/cluster_umap_research_umap_research.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/cluster_umap_research_umap_research.html)
UMAP projection with labelled clusters and ellipses, downsampled for the browser.

[![UMAP of all videos](figures/cluster_umap_full_static_umap_full.png)](figures/cluster_umap_full_static_umap_full.png)
Static UMAP of all 86,150 videos coloured by cluster. *Note:* PNG and EPS only, because it is too large for an interactive version.

[![Cluster sizes, PCA run](figures/cluster_sizes_pca.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/cluster_sizes_pca.html)
Number of videos per cluster in the run whose two-dimensional embedding is PCA.

[![Mean views per day by cluster, PCA run](figures/cluster_mean_views_per_day_pca.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/cluster_mean_views_per_day_pca.html)
Mean views per day per cluster in the PCA-embedding run.

[![PCA scatter coloured by cluster](figures/cluster_scatter_embedding_pca.png)](https://htmlpreview.github.io/?https://github.com/Shaadalam9/ASMR-analysis/blob/main/figures/cluster_scatter_embedding_pca.html)
Sampled two-dimensional PCA projection coloured by k-means cluster.

## Repository structure

```text
main.py                         Entry point for video discovery (used by the cron job)
analysis.py                     Entry point for the publication analysis
common.py                       Paths, configuration (`config`, `default.config`), secrets and shared helpers
custom_logger.py, logmod.py     Logging helpers (`str.format`-style logger and log set-up)
asmr/                           Python package (run modules with `python -m ...`)
  collection/
    discover.py                 Windowed video discovery and initial metadata collection
    enrich_metadata.py          Optional refresh of existing metadata and video statistics
    recover_ids.py              Recovery of identifiers missing from the main JSON file
    refresh_api.py              Re-retrieval of known videos through the official API only (one key)
  processing/
    preprocessing.py            Derived measures, title features, language normalisation, theme labels
    keywords.py                 Keyword and lemma analysis, word-cloud pipelines
    text_tools.py               Stopwords and text normalisation helpers
  analysis/
    publication.py              Publication pipeline: measures, tables, figures, clustering, UMAP
    summaries.py                Descriptive summary tables and temporal counts
    clustering.py               Shared TF-IDF preprocessor, k-means, PCA and UMAP
    release.py                  Files for a dataset deposit and the supplementary package (see the warning below)
    release_readme.txt          readme.txt template of the supplementary package
    supplementary/              Supplementary analyses (one module per stage)
      measurement.py            Theme-label audit
      ecosystem.py              Diversification and concentration of attention
      models.py                 Multivariable models with year and channel fixed effects
      reversal.py               Means versus medians and pooled versus within-channel duration figure
      robustness.py             Stability of the duration associations across subsets
      driving.py                Case study of driving and car ASMR (title-only label, comparison, models)
      cluster_diagnostics.py    Cluster-number diagnostics and stability
      statistics.py             Gini, shares, entropy and HHI
      shared.py                 Paths, data loading and figure/table export
  visualization/
    figures.py                  Plotly figure generation and export
    summary_figures.py          Summary and trend figures
tests/                          Deterministic unit tests that do not require YouTube access
figures/                        Generated figures (HTML, PNG, EPS); all figures are made with Plotly
default.config                  Versioned publication defaults
pyproject.toml, uv.lock         Dependencies and lint configuration
```

## Reproducibility safeguards

* `analysis_reference_date` is set to the retrieval time of the data (`2026-12-04T14:23:05Z` for the reported results), so views per day and likes per day refer to the same moment as the counts and do not change when the analysis is rerun.
* The reported data were retrieved through the official YouTube Data API only, with one API key, in a single six-minute window, and every record stores its retrieval time and the source of its language label.
* Theme detection defaults to the deterministic rule-based method. It does not change according to whether a local spaCy model is installed.
* `force_recompute` defaults to `true`, so stale pickle files cannot silently determine results.
* Randomised algorithms and word cloud layouts use the configured seed of 42.
* Clustering uses log10-scaled duration, engagement rate and views per day. Missing numeric values are median imputed inside the fitted pipeline, and missingness is not used as a feature.
* Normality diagnostics are written to `_output/analysis/normality_tests.csv`.
* Every analysis run writes `_output/analysis/reproducibility_manifest.json` with the input data SHA256 digest, record count, settings, Python version, and package versions.
* Local configuration, credentials, raw data, caches, and generated output are excluded from version control.
* `asmr.collection.refresh_api` uses one key and stops when its daily quota is used up. The older collection scripts can rotate several keys on quota errors (HTTP 429); do not use several API projects to exceed the quota (see [The `secret` file](#the-secret-file)).
* Results that depend on ordering (for example which channels form the top 1%) break ties by channel identifier, so reruns give the same subsets.

## Requirements

* Python 3.12
* [`uv`](https://docs.astral.sh/uv/)

Install `uv`, clone the repository, and create the locked environment:

```bash
git clone https://github.com/Shaadalam9/ASMR-analysis.git
cd ASMR-analysis
uv sync --frozen
cp default.config config
```

The repository contains `.python-version`, `pyproject.toml`, and `uv.lock`. The frozen installation should therefore use the same dependency resolution as the publication release.

## Data

The repository contains neither API credentials nor YouTube data. YouTube's API Services terms do not allow redistributing the metadata or storing it for longer than 30 days without refreshing it, so the data behind the reported results are not shared here. To reproduce the analysis you need your own API key and a list of video identifiers; `asmr.collection.refresh_api` then fetches the metadata into `data_api/` (ignored by git):

```bash
uv run python -m asmr.collection.refresh_api --ids <file with video ids> --out data_api --start 2008-01-01 --until 2026-08-31
```

Set `data` in `config` to that folder and `analysis_reference_date` to the retrieval time printed in `data_api/refresh_report.json`. Because views, likes, titles and availability change, a new retrieval will give slightly different numbers from the reported ones. Delete or refresh `data_api/` within 30 days.

The analysis reads `asmr_results.json`, a JSON object keyed by YouTube video identifier:

```json
{
  "VIDEO_ID": {
    "title": "Example ASMR title",
    "description": "Example description",
    "duration": 1200,
    "channelId": "CHANNEL_ID",
    "author": "Channel name",
    "views": 100000,
    "likes": 4000,
    "uploadDate": "2020-01-01T12:00:00Z",
    "language": "en",
    "languageSource": "api:defaultAudioLanguage",
    "channel_average_views": 85000.0,
    "metadataCollectedAt": "2026-12-04T14:20:00+00:00"
  }
}
```

Every analysis run writes `_output/analysis/reproducibility_manifest.json` with the SHA256 digest of the input file, the record count, the settings, the Python version and the package versions.

An earlier snapshot of 90,189 videos (collected with the API and `pytubefix`, counts retrieved at different times) is archived at https://doi.org/10.5281/zenodo.23574347. It is not used for the current results.

## Configuration of project

Configuration of the project needs to be defined in `config`. Please use the `default.config` file for the required structure of the file. If no custom config file is provided, `default.config` is used. Create a local copy with:

```bash
cp default.config config
```

The `config` file is ignored by git. The loader stops with an error if `config` has fewer parameters than `default.config`. The config file has the following parameters:
- **`data`**: Directory containing the dataset (`asmr_results.json` and the collection state files).
- **`query`**: Search term used for collection. The lower-cased term must also appear in the video title for a video to be kept.
- **`analysis_text_source`**: Text used for the text-based analyses (theme labels, word clouds, clustering). Can be: `title`, `description` or `both`.
- **`date_before`**: Optional upper bound (YYYY-MM-DD) for the upload dates collected. `null` means up to today.
- **`date_after`**: Optional lower bound (YYYY-MM-DD) for the upload dates collected. `null` means from the start of the collection window.
- **`date`**: Older single-date setting used as the upper bound when `date_before` is `null`.
- **`date_window_months`**: Size in months of the upload-date windows that the YouTube API search is split into, to get around the cap of 5,000 results per search.
- **`analysis_reference_date`**: Fixed date used as the denominator for daily rates (views per day, likes per day). Set it to the time the metadata were retrieved, so that rates refer to the same moment as the counts.
- **`theme_detection_mode`**: Method for the textual theme labels. `rule_based` uses deterministic regular expressions. `spacy` is optional, exploratory, and fails explicitly if the model is unavailable.
- **`theme_rule_version`**: Version of the theme rules, recorded in the outputs and caches.
- **`force_recompute`**: Rebuild outputs instead of trusting cached files (good for reproducing results; set to `false` to reuse caches).
- **`refresh_existing_statistics`**: Whether the older enrichment step may overwrite existing view and like counts. Keep `false` to preserve stored values.
- **`random_seed`**: Seed for clustering, UMAP and sampling.
- **`clustering_n_clusters`**: Number of k-means clusters used in the reported solution (4). Chosen with `python -m asmr.analysis.supplementary cluster`.
- **`auto_open_plots`**: Set to `true` to open every saved HTML figure in the browser. Keep `false` for batch runs.
- **`font_family`**: Font family used in the figures.
- **`font_size`**: Font size used in the figures.
- **`plotly_template`**: Template for Plotly figures.
- **`logger_level`**: Level of console output. Can be: debug, info, warning, error.

### The `secret` file

API keys live in a file named `secret` (no extension) in the root of the project. It is ignored by git, so it is never committed. To create it, copy the template `default.secret` to `secret` and fill in the values you need:

```bash
cp default.secret secret
```

The file is a single JSON object:

```json
{
    "google-api-keys": ["key_one", "key_two"]
}
```

| Key | Used by | What for | Where to get it |
|---|---|---|---|
| `google-api-keys` | `asmr.collection.discover`, `asmr.collection.enrich_metadata`, `asmr.collection.recover_ids` | YouTube Data API v3 keys. `refresh_api` uses one key (the first, or the one chosen with `--key-index`). The older collection scripts rotate several keys when one key's quota is used up; the API terms do not allow using several projects to get around quota limits, so use one key or ask Google for more quota. | Google Cloud Console; see below |

Which keys you need depends on what you run:
- **running the analysis on data you already retrieved** (`analysis.py`, `asmr.analysis.supplementary`): none.
- **re-retrieving metadata through the API only** (`asmr.collection.refresh_api`): one key in `google-api-keys`, or the environment variable `YOUTUBE_API_KEY`.
- **collecting videos** (`main.py`, i.e. `asmr.collection.discover`): `google-api-keys`.
- **refreshing metadata** (`asmr.collection.enrich_metadata`) and **recovering missing identifiers** (`asmr.collection.recover_ids`): `google-api-keys`. As an alternative, `enrich_metadata` reads the environment variable `YOUTUBE_API_KEY` and `recover_ids` reads `YOUTUBE_API_KEYS` (comma separated) or `YOUTUBE_API_KEY`.

#### Getting a YouTube Data API key

The key is free. In the [Google Cloud Console](https://console.cloud.google.com/), create a project, enable the *YouTube Data API v3*, and create an API key under *Credentials*. The default quota is 10,000 units a day per project, and one search request costs 100 units, so a single key covers roughly 100 search pages a day. Collecting the whole history takes many requests, which is why several keys are supported. When the daily quota is used up, the collector logs a quota error, moves to the next key and, when all keys are exhausted, stops early instead of retrying. Never commit the `secret` file or paste keys into issues or logs.

## Reproduce the publication analysis

With the API data in the folder that `data` in `config` points to (see [Data](#data)), run:

```bash
uv run python -m asmr.analysis.publication
```

Add `--no-clustering` to skip k-means, PCA, UMAP and the elbow curve, and `--no-text-figures` to skip the word clouds and spaCy keyword counts. The verb word clouds and keyword counts need the spaCy model `en_core_web_sm` (`uv run python -m spacy download en_core_web_sm`); without it they are skipped with a warning.

The main machine readable outputs are written to `_output/analysis/`. Publication copies of figures are also written to `figures/`.

The supplementary analyses (theme-label audit, diversification and concentration measures, multivariable models, duration robustness, the driving and car case study and cluster-number diagnostics) are produced from the enriched dataset written by `asmr.analysis.publication`, so run that first:

```bash
uv run python -m asmr.analysis.supplementary            # all stages
uv run python -m asmr.analysis.supplementary models     # or: measurement, ecosystem, models, models_title_only, cluster, reversal, robustness, driving
```

Outputs are written to `_output/analysis/extra/` and `figures/`. The `cluster` stage fits k means for k = 2 to 20 and takes about ten to twenty minutes.

Important outputs include:

* `reproducibility_manifest.json`
* `asmr_videos_enriched.csv`
* `duration_stats.csv`
* `language_stats.csv`
* `title_style_stats.csv`
* `theme_flag_counts.csv`
* `normality_tests.csv`
* theme trend tables
* cluster summaries and full UMAP coordinates

Run the deterministic tests with:

```bash
uv run python -m unittest discover -s tests -v
```

## Collect a new dataset

Set valid date bounds in a local `config` file and provide a YouTube API key. Then run:

```bash
uv run python -m asmr.collection.discover
```

> **Warning:** `asmr.collection.discover`, `asmr.collection.enrich_metadata` and `asmr.collection.recover_ids` also use `pytubefix`, which reads YouTube's web pages. YouTube's Developer Policies forbid scraping (section III.E.6), so data collected this way may not be usable in publications. Use the Data API branch only, and retrieve metadata with `asmr.collection.refresh_api`.

The API branch partitions the configured period into consecutive three month windows. The `pytubefix` branch uses YouTube search relevance ordering and is therefore a supplementary discovery route rather than a guarantee of complete platform coverage.

A record is retained when:

* its title contains the configured query as a case insensitive substring;
* it is a standard video result;
* its known duration is at least 59 seconds;
* it passes the configured upload date bounds; and
* its video identifier is not already present.

Search results are not a census of all YouTube content. API limits, ranking, removed videos, private videos, missing fields, and platform changes affect recall.

## Refresh metadata through the official API only

`asmr.collection.refresh_api` re-retrieves the metadata of videos whose identifiers you already have, using only the YouTube Data API v3 (`videos.list` and `channels.list`, 50 ids per request) and one API key. It does not search, scrape or download anything, and it stops when that key's daily quota is used up instead of switching keys. Each record carries the time it was retrieved (`metadataCollectedAt`) and the source of its language label (`languageSource`).

```bash
uv run python -m asmr.collection.refresh_api --ids data/asmr_results.json --out data_api --start 2008-01-01 --until 2026-08-31
```

It writes `data_api/asmr_results.json` in the format the analysis reads and `data_api/refresh_report.json` (requested, returned and kept videos, dropped records, quota used). Point `data` in `config` to that folder and set `analysis_reference_date` to the retrieval time, so that views per day refer to one common time. About 90,000 videos need about 2,200 requests.

To run the analysis without the slow clustering and text figures:

```bash
uv run python -m asmr.analysis.publication --no-clustering --no-text-figures
```

Language codes are grouped by base language (`en-US` and `en-GB` count as English, `es-419` as Spanish, `pt-BR` as Portuguese), and YouTube's `zxx` code is kept as "No linguistic content".

## Create or refresh a metadata snapshot

Do not run `asmr.collection.enrich_metadata`, `asmr.collection.discover`, or `asmr.collection.recover_ids` when reproducing the reported analysis; use `asmr.collection.refresh_api` instead. These scripts can change the corpus or its metadata. For exact reproduction, run only the tests and `asmr.analysis.publication`.

To preserve stored values, `refresh_existing_statistics` is `false` by default. To deliberately refresh views and likes for all existing records, create a local override:

```json
{
  "refresh_existing_statistics": true
}
```

Then run:

```bash
uv run python -m asmr.collection.enrich_metadata
```

Archive the resulting JSON once the refresh finishes and report the actual retrieval period. A refresh performed after publication will not reproduce the original numerical results because YouTube metrics change continuously.

## Implemented measures

For video \(v\), with the fixed reference date used to calculate age:

```text
views_per_day(v) = views(v) / days_since_upload(v)
likes_per_day(v) = likes(v) / days_since_upload(v)
engagement_rate(v) = likes(v) / views(v)
```

Engagement is missing when views are zero or missing. Group means are calculated over the videos with a valid value for the relevant measure.

Duration groups are:

* under 10 minutes
* 10 to under 30 minutes
* 30 to under 60 minutes
* 60 to under 180 minutes
* 180 minutes or longer
* unknown

## Language labels

The collection code uses the following order:

1. YouTube `defaultAudioLanguage`
2. YouTube `defaultLanguage`
3. deterministic `langdetect` prediction from the concatenated title and description

The selected source is stored in `languageSource`. In the API-only data of 4 December 2026, 86,147 of 86,150 labels come from the creator-declared API fields and 3 from `langdetect`. The earlier 90,189 record snapshot retains the language labels but not their record level source field; the reproducibility manifest therefore reports the source as `unknown`. Language detection from short, mixed language, or creator supplied text can be inaccurate and should be interpreted as metadata level classification.
Codes are grouped by base language (`en-US`, `en-GB` and `en-CA` count as English, `es-419` as Spanish, `pt-BR` as Portuguese, `zh-Hans` as Chinese), and YouTube's `zxx` code is kept as "No linguistic content". Known code aliases are normalised to shared display names. Unrecognised nonempty codes are preserved rather than being merged with genuinely missing language values.

## Theme labels

The reported themes are Boolean textual indicators derived from lowercased titles and descriptions. The default rules match English lexical forms for:

* whisper
* no talking
* sleep
* binaural or spatial audio
* role play
* ear focused content
* mukbang or eating
* keyboard or typing
* visual triggers
* driving

These are not manually verified audiovisual content categories. The broad driving rule also searches descriptions and matches phrases unrelated to driving; the `driving` stage of the supplementary analyses uses a stricter title-only label instead. The dataset is multilingual, but the reported theme rules are primarily English lexical rules. Consequently, prevalence can be underestimated for creators who use equivalent labels only in other languages. The exact regular expressions are versioned in `utils/preprocessing.py`.

The optional `spacy` mode is retained for exploratory work. It is not the publication default and fails explicitly if the requested model is unavailable.

## Exploratory clustering

The clustering input combines:

* up to 5,000 TF IDF title and description unigram and bigram features, with minimum document frequency 5;
* log10-transformed and standardised duration, engagement rate, and views per day (rates are floored at 1e-4, and non-positive durations are treated as missing);
* one hot encoded language labels.

Before scaling, missing values in the three numeric clustering features are median imputed using statistics fitted on the clustering input. Missingness indicators are not included in the feature space, so clusters are not formed merely because a metric is unavailable. This prevents missing engagement, growth, or duration values from being treated as genuine zeros.

K means uses \(k=4\) (selected using silhouette, Davies Bouldin, and resampling stability diagnostics; see `python -m asmr.analysis.supplementary cluster`), seed 42, and ten initialisations. The numeric inputs are log transformed because raw duration, engagement, and views per day are heavy tailed and otherwise let a handful of extreme videos define whole clusters. UMAP is a visual projection of the fitted feature space, not a definitive taxonomy of ASMR subgenres. The two dimensional UMAP uses 50 TruncatedSVD components, 30 neighbours, minimum distance 0.1, cosine distance, and seed 42.

## Build a public dataset release

> **Warning:** the release contains titles, descriptions, channel names and counts retrieved from YouTube. YouTube's API Services terms do not allow redistributing such data, so check the terms and your institution's policy before publishing a release.

`asmr.analysis.release` turns the enriched dataset into the files for a repository deposit (for example Zenodo). Run it after `asmr.analysis.publication`:

```bash
uv run python -m asmr.analysis.release
```

It writes `release/` (ignored by git) with everything that was collected: `asmr_results.json.gz` (the complete source snapshot, with its SHA-256 digest recorded in the manifest), `seen_video_ids.txt` (all identifiers seen by the collector) and `asmr_videos.csv.gz` (the 45-variable video table, including the original language code, the provenance status and the status of likes). It also writes `data_dictionary.csv` (type, unit, description and missing count of each variable), `raw_snapshot_schema.csv` (fields of the source snapshot), `theme_rules.csv` (the ten regular expressions and the rule version), `reproducibility_manifest.json`, `release_summary.json` and `SHA256SUMS.txt`. The command stops if the snapshot in the data folder differs from the one the analysis used. Nothing is uploaded. Check the YouTube API Services Terms of Service and your institution's policy before publishing titles, descriptions and channel names.

## Supplementary analyses (`asmr.analysis.supplementary`)

Run after `asmr.analysis.publication`. Each stage writes CSV tables to `_output/analysis/extra/`.

| Stage | Question | Main outputs |
| --- | --- | --- |
| `measurement` | How sensitive are the theme labels to text field and language? | `theme_title_vs_full_text.csv`, `theme_detection_english_vs_non_english.csv`, `theme_multilingual_lexicon_sensitivity.csv`, `theme_validation_sample_to_annotate.csv` |
| `ecosystem` | How did supply diversify and how concentrated is attention? | `ecosystem_by_year.csv`, `ecosystem_by_period.csv`, `channel_entrants_by_year.csv`, figure `ecosystem_diversification` |
| `models` | How do duration, themes, language and title style relate to views per day and engagement, with year and channel fixed effects? | `model_coefficients.csv`, `model_block_r2.csv` |
| `models_title_only` | Do the model results hold when themes are defined from titles only? | `model_coefficients_title_only_themes.csv` |
| `cluster` | Which number of clusters is supported, and how stable is it? | `kmeans_k_diagnostics.csv`, `kmeans_per_cluster_silhouette.csv`, figure `kmeans_k_diagnostics` |
| `reversal` | Do means and medians, and pooled and within-channel models, disagree about duration? (run after `models`) | `duration_mean_vs_median.csv`, figure `duration_reversal` |
| `robustness` | Do the duration associations hold across periods, languages and after excluding prolific channels? | `duration_robustness.csv`, figure `duration_robustness` |
| `driving` | Who makes driving and car ASMR, and does its low attention hold within channels? Uses a stricter title-only label (the broad `has_drive` rule also matches description warnings such as "do not listen while driving", "hard drive" and "drive-thru"). | `driving_overview.csv`, `driving_by_year.csv`, `driving_by_duration.csv`, `driving_models.csv`, `driving_label_vs_theme_rule.csv`, figure `driving_case_study` |

`theme_validation_sample_to_annotate.csv` holds 20 flagged and 20 unflagged videos per theme for manual annotation. No manual precision or recall figure is reported yet.

## Licence

The code is released under the MIT Licence. The YouTube data remain subject to the terms and policies applicable to their source and repository deposition.
