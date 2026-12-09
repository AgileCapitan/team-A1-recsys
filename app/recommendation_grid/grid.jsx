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
    setSubmitted(null);
  }, [movieId]);

  const savedRating = userRating ?? submitted;

  if (savedRating != null) {
    return (
      <div className="card-rating">
        <div
          className="star-rating is-rated"
          role="img"
          aria-label={`Your rating: ${savedRating} out of 5 stars`}
          title={`Your rating: ${savedRating} / 5`}
        >
          {STAR_VALUES.map((value) => (
            <span
              key={value}
              className={value <= savedRating ? "star-slot is-filled" : "star-slot"}
            >
              <StarIcon filled={value <= savedRating} />
            </span>
          ))}
        </div>
        <span className="star-caption">{`Your rating · ${savedRating} / 5`}</span>
      </div>
    );
  }

  if (!canRate) {
    return null;
  }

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
    setSubmitted(value);
    setHovered(0);
    onRate({ movie_id: movieId, rating: value });
  }

  return (
    <div className="card-rating">
      <div
        className="star-rating"
        role="radiogroup"
        aria-label={`Rate ${title}`}
        onMouseLeave={() => setHovered(0)}
      >
        {STAR_VALUES.map((value, index) => (
          <button
            key={value}
            ref={(node) => {
              buttonRefs.current[index] = node;
            }}
            type="button"
            role="radio"
            aria-checked="false"
            aria-label={`Rate ${value} out of 5 stars`}
            title={`Rate ${value} / 5`}
            className={value <= hovered ? "star-button is-active" : "star-button"}
            onMouseEnter={() => setHovered(value)}
            onFocus={() => setHovered(value)}
            onBlur={() => setHovered(0)}
            onKeyDown={(event) => handleKeyDown(event, index)}
            onClick={() => selectRating(value)}
          >
            <StarIcon filled={value <= hovered} />
          </button>
        ))}
      </div>
      <span className="star-caption">{hovered ? `${hovered} / 5` : "Rate this movie"}</span>
    </div>
  );
}

export function MovieCard({ movie, onRate, featured = false }) {
  const [failedSources, setFailedSources] = useState([]);
  const poster = [movie.poster, movie.alternate_poster].find(url => url && !failedSources.includes(url));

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
        <p className="movie-meta">{[movie.release_year, ...movie.genres].filter(Boolean).join(" · ")}</p>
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
      </div>
    </article>
  );
}

export function Shelf({ title, movies, onRate, description }) {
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
        {movies.map(movie => <MovieCard key={movie.movie_id} movie={movie} onRate={onRate} />)}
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
  if (data?.community) {
    root.render(<Shelf title="Top rated on MovieLens" description={data.description} movies={movies} onRate={onRate} />);
  } else {
    const [first, ...others] = movies;
    root.render(first ? <>
      <MovieCard key={first.movie_id} movie={first} featured onRate={onRate} />
      <Shelf title="More for you" movies={others} onRate={onRate} />
    </> : null);
  }
}
