import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";

function MovieCard({ movie, onRate, featured = false }) {
  const [editing, setEditing] = useState(false);
  const [rating, setRating] = useState("");
  const [failedSources, setFailedSources] = useState([]);
  const poster = [movie.poster, movie.alternate_poster].find(url => url && !failedSources.includes(url));

  function submit(event) {
    event.preventDefault();
    if (!rating) return;
    onRate({ movie_id: movie.movie_id, rating: Number(rating) });
    setEditing(false);
    setRating("");
  }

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
        {movie.can_rate && (
          editing
            ? <form onSubmit={submit}>
                <label htmlFor={`rating-${movie.movie_id}`}>Your rating</label>
                <select id={`rating-${movie.movie_id}`} value={rating} onChange={(event) => setRating(event.target.value)} required>
                  <option value="">Choose 1 to 5</option>
                  {[1, 2, 3, 4, 5].map((value) => <option key={value} value={value}>{value} / 5</option>)}
                </select>
                <div className="rating-actions">
                  <button type="submit">Save rating</button>
                  <button type="button" className="secondary" onClick={() => setEditing(false)}>Cancel</button>
                </div>
              </form>
            : <button type="button" className="rate-button" onClick={() => setEditing(true)}>Rate this movie</button>
        )}
      </div>
    </article>
  );
}

function Shelf({ title, movies, onRate, description }) {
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
