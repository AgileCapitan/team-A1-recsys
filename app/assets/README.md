# TMDB logo

`tmdb.svg` is the unmodified approved blue long TMDB logo from:
https://www.themoviedb.org/assets/v4/logos/v2/blue_long_2-9665a76b1ae401a510ec1e0ca40ddcb3b0cfe45f1d51b77a308fea0845885648.svg

See [TMDB logos and attribution](https://www.themoviedb.org/about/logos-attribution)
and the [API attribution FAQ](https://developer.themoviedb.org/docs/faq).
Preserve its aspect ratio and colors and display the required notice in Credits.

## Alternate recommendation posters

`movie-artwork-ids.json` maps MovieLens movie IDs in the local MovieLens-1M
catalog to pairs of catalog release year and IMDb ID. The IDs come from
`links.csv` in [The Movies Dataset](https://www.kaggle.com/datasets/rounakbanik/the-movies-dataset).
Keep IMDb IDs as strings to preserve leading zeroes. The app checks the catalog
year before using a MetaHub poster. The React component tries the catalog image
first and renders an illustrated title cover when the available images fail.
