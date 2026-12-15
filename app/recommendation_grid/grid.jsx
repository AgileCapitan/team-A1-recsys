import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";

const STAR_VALUES = [1, 2, 3, 4, 5];

function StarIcon({ filled }) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <path
        d="M12 2.4l2.92 5.92 6.53.95-4.72 4.6 1.11 6.5L12 17.3l-5.84 3.07 1.11-6.5-4.72-4.6 6.53-.95L12 2.4z"
        fill={filled ? "currentColor" : "none"}
        stroke="currentColor"
        strokeWidth="1.75"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function StarRating({ movieId, title, userRating, canRate, onRate }) {
  const [hovered, setHovered] = useState(0);
  const [submitted, setSubmitted] = useState(null);
  const buttonRefs = useRef([]);

  useEffect(() => {
    setHovered(0);
  }, [movieId]);

  useEffect(() => {
    setSubmitted(null);
  }, [movieId, userRating]);

  const currentRating = submitted ?? userRating;

  if (!canRate && currentRating == null) {
    return null;
  }

  const activeRating = hovered || currentRating || 0;

  function handleKeyDown(event, index) {
    if (event.key === "ArrowRight" || event.key === "ArrowUp") {
      event.preventDefault();
      const nextIndex = (index + 1) % STAR_VALUES.length;
      setHovered(STAR_VALUES[nextIndex]);
      buttonRefs.current[nextIndex]?.focus();
    } else if (event.key === "ArrowLeft" || event.key === "ArrowDown") {
      event.preventDefault();
      const prevIndex = (index + STAR_VALUES.length - 1) % STAR_VALUES.length;
      setHovered(STAR_VALUES[prevIndex]);
      buttonRefs.current[prevIndex]?.focus();
    }
  }

  function selectRating(value) {
    if (value === currentRating) {
      return;
    }
    setSubmitted(value);
    setHovered(0);
    onRate({ movie_id: movieId, rating: value });
  }

  return (
    <div className="card-rating">
      <div
        className={currentRating != null ? "star-rating is-rated" : "star-rating"}
        role="radiogroup"
        aria-label={
          currentRating != null
            ? `Your rating for ${title}: ${currentRating} out of 5 stars`
            : `Rate ${title}`
        }
        onMouseLeave={() => setHovered(0)}
      >
        {STAR_VALUES.map((value, index) => {
          const isActive = hovered > 0 && value <= hovered;
          const isFilled = hovered === 0 && currentRating != null && value <= currentRating;
          const className = isActive
            ? "star-button is-active"
            : isFilled
              ? "star-button is-filled"
              : "star-button";
          return (
            <button
              key={value}
              ref={(node) => {
                buttonRefs.current[index] = node;
              }}
              type="button"
              role="radio"
              aria-checked={currentRating === value ? "true" : "false"}
              aria-label={
                currentRating != null
                  ? `Change rating to ${value} out of 5 stars`
                  : `Rate ${value} out of 5 stars`
              }
              title={`${value} / 5`}
              className={className}
              onMouseEnter={() => setHovered(value)}
              onFocus={() => setHovered(value)}
              onBlur={() => setHovered(0)}
              onKeyDown={(event) => handleKeyDown(event, index)}
              onClick={() => selectRating(value)}
            >
              <StarIcon filled={value <= activeRating} />
            </button>
          );
        })}
      </div>
      <span className="star-caption">
        {hovered
          ? `${hovered} / 5`
          : currentRating != null
            ? `Your rating · ${currentRating} / 5`
            : "Rate this movie"}
      </span>
    </div>
  );
}

export function WatchlistToggle({ movieId, title, inWatchlist, onToggleWatchlist }) {
  const [optimistic, setOptimistic] = useState(null);

  useEffect(() => {
    setOptimistic(null);
  }, [movieId, inWatchlist]);

  const isSaved = optimistic ?? Boolean(inWatchlist);

  return (
    <button
      type="button"
      className={isSaved ? "watchlist-button is-saved" : "watchlist-button"}
      aria-pressed={isSaved ? "true" : "false"}
      aria-label={isSaved ? `Remove ${title} from watchlist` : `Add ${title} to watchlist`}
      onClick={() => {
        const action = isSaved ? "remove" : "add";
        setOptimistic(!isSaved);
        onToggleWatchlist({ movie_id: movieId, title, action });
      }}
    >
      {isSaved ? "✓ In Watchlist" : "+ Watchlist"}
    </button>
  );
}

export function MovieCard({ movie, onRate, onToggleWatchlist, featured = false }) {
  const [failedSources, setFailedSources] = useState([]);
  const poster = [movie.poster, movie.alternate_poster].find(url => url && !failedSources.includes(url));
  const metaParts = [
    ...(movie.genres || []),
    movie.runtime_minutes ? `${movie.runtime_minutes} min` : null,
    movie.is_new_release ? "New to catalog" : null,
  ].filter(Boolean);
  const directors = (movie.directors || []).filter(Boolean).slice(0, 3);
  const cast = (movie.cast || []).filter(Boolean).slice(0, 4);
  const overview = typeof movie.overview === "string" ? movie.overview.trim() : "";
  const wp = movie.watch_providers && typeof movie.watch_providers === "object" ? movie.watch_providers : null;
  const streamProviders = [];
  const seenStream = new Set();
  for (const name of [...(wp?.flatrate || []), ...(wp?.free || [])]) {
    const cleaned = String(name || "").trim();
    if (cleaned && !seenStream.has(cleaned.toLowerCase())) {
      seenStream.add(cleaned.toLowerCase());
      streamProviders.push(cleaned);
    }
  }
  const rentBuyProviders = [];
  const seenRentBuy = new Set(seenStream);
  for (const name of [...(wp?.rent || []), ...(wp?.buy || [])]) {
    const cleaned = String(name || "").trim();
    if (cleaned && !seenRentBuy.has(cleaned.toLowerCase())) {
      seenRentBuy.add(cleaned.toLowerCase());
      rentBuyProviders.push(cleaned);
    }
  }
  const watchLink =
    typeof wp?.link === "string" && wp.link.startsWith("https://www.themoviedb.org/movie/")
      ? wp.link
      : null;

  return (
    <article className={featured ? "movie-card feature" : "movie-card"} style={{"--hue": (movie.movie_id * 47) % 360}}>
      <div className="movie-art">
        {poster
          ? <img src={poster} alt="" loading={featured ? "eager" : "lazy"} onError={() => setFailedSources(previous => [...previous, poster])} />
          : <div className="cover" aria-label="Illustrated title cover"><span>{movie.title.replace(/ \(\d{4}\)$/, "")}</span></div>}
        <span className="movie-rank" aria-label={`Rank ${movie.rank}`}>{movie.rank}</span>
      </div>
      <div className="movie-details">
        {featured && <p className="eyebrow">Featured recommendation</p>}
        <h3>{movie.title}</h3>
        {metaParts.length > 0 && <p className="movie-meta">{metaParts.join(" · ")}</p>}
        {(directors.length > 0 || cast.length > 0) && (
          <p className="movie-credits">
            {directors.length > 0 && (
              <>
                <strong>{directors.length === 1 ? "Director:" : "Directors:"}</strong>{" "}
                {directors.join(", ")}
              </>
            )}
            {directors.length > 0 && cast.length > 0 && " · "}
            {cast.length > 0 && (
              <>
                <strong>Cast:</strong> {cast.join(", ")}
              </>
            )}
          </p>
        )}
        {(streamProviders.length > 0 || rentBuyProviders.length > 0 || watchLink) && (
          <p className="movie-streaming">
            {streamProviders.length > 0 && (
              <>
                <strong>Stream on:</strong> {streamProviders.slice(0, 5).join(", ")}
              </>
            )}
            {streamProviders.length > 0 && (rentBuyProviders.length > 0 || watchLink) && " · "}
            {rentBuyProviders.length > 0 && (
              <>
                <strong>Rent/Buy:</strong> {rentBuyProviders.slice(0, 4).join(", ")}
              </>
            )}
            {rentBuyProviders.length > 0 && watchLink && " · "}
            {watchLink && (
              <a href={watchLink} target="_blank" rel="noopener noreferrer">
                Watch options
              </a>
            )}
          </p>
        )}
        {overview &&
          (featured ? (
            <p className="movie-overview">{overview}</p>
          ) : (
            <details className="movie-synopsis">
              <summary>Synopsis</summary>
              <p>{overview}</p>
            </details>
          ))}
        {movie.votes != null ? <>
          <p className="movie-score"><strong>{movie.average.toFixed(2)}</strong><span>Audience average / 5</span></p>
          <p className="movie-meta">{movie.votes.toLocaleString()} MovieLens ratings</p>
        </> : <>
        <p className="movie-score"><strong>{movie.score.toFixed(2)}</strong><span>Predicted rating / 5</span></p>
        <details>
          <summary>Why this movie?</summary>
          {movie.matched_genres.length > 0 && <p>Matches your selected genres: {movie.matched_genres.join(", ")}.</p>}
          <p>{movie.scoring_explanation}</p>
          {movie.training_rating_count != null && (
            <p>{movie.training_rating_count.toLocaleString()} ratings for this title in the training data.</p>
          )}
        </details>
        </>}
        <StarRating
          movieId={movie.movie_id}
          title={movie.title}
          userRating={movie.user_rating}
          canRate={movie.can_rate}
          onRate={onRate}
        />
        {onToggleWatchlist && movie.can_watchlist !== false && typeof movie.in_watchlist === "boolean" && (
          <WatchlistToggle
            movieId={movie.movie_id}
            title={movie.title}
            inWatchlist={movie.in_watchlist}
            onToggleWatchlist={onToggleWatchlist}
          />
        )}
      </div>
    </article>
  );
}

export function Shelf({ title, movies, onRate, onToggleWatchlist, description }) {
  const rail = useRef(null);
  const [edges, setEdges] = useState({ back: false, forward: false });
  useEffect(() => {
    const node = rail.current;
    if (!node) return;
    function measure() {
      const remaining = node.scrollWidth - node.clientWidth - node.scrollLeft;
      setEdges({ back: node.scrollLeft > 2, forward: remaining > 2 });
    }
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    node.addEventListener("scroll", measure, { passive: true });
    measure();
    return () => {
      observer.disconnect();
      node.removeEventListener("scroll", measure);
    };
  }, [movies.length]);
  if (!movies.length) return null;
  function scroll(direction) {
    const node = rail.current;
    const cards = node.children;
    if (cards.length < 2) return;
    const stride = cards[1].offsetLeft - cards[0].offsetLeft;
    const current = Math.round(node.scrollLeft / stride);
    const perPage = Math.max(1, Math.floor((node.clientWidth + 1) / stride));
    node.scrollTo({
      left: Math.max(0, current + direction * perPage) * stride,
      behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "instant" : "smooth",
    });
  }
  return <section className="shelf" aria-label={title}>
      <header><h2>{title}</h2>
        {(edges.back || edges.forward) && <div className="rail-controls">
          <button type="button" disabled={!edges.back} aria-label="Previous movies" onClick={() => scroll(-1)}>‹</button>
          <button type="button" disabled={!edges.forward} aria-label="Next movies" onClick={() => scroll(1)}>›</button>
        </div>}
      </header>
      {description && <p className="movie-meta">{description}</p>}
      <div className="rail" style={{"--columns": Math.min(5, movies.length)}} ref={rail} tabIndex={0} aria-label={title}>
        {movies.map(movie => <MovieCard key={movie.movie_id} movie={movie} onRate={onRate} onToggleWatchlist={onToggleWatchlist} />)}
      </div>
    </section>;
}

const roots = new WeakMap();

export default function render({ parentElement, data, setTriggerValue }) {
  const element = parentElement.querySelector(".movie-grid");
  let root = roots.get(element);
  if (!root) {
    root = createRoot(element);
    roots.set(element, root);
  }

  const movies = data?.movies ?? [];
  const onRate = rating => setTriggerValue("rating", rating);
  const onToggleWatchlist = payload => setTriggerValue("watchlist", payload);
  if (data?.community) {
    root.render(<Shelf title="Top rated on MovieLens" description={data.description} movies={movies} onRate={onRate} onToggleWatchlist={onToggleWatchlist} />);
  } else {
    const [first, ...others] = movies;
    root.render(first ? <>
      <MovieCard key={first.movie_id} movie={first} featured onRate={onRate} onToggleWatchlist={onToggleWatchlist} />
      <Shelf title="More for you" movies={others} onRate={onRate} onToggleWatchlist={onToggleWatchlist} />
    </> : null);
  }
}
