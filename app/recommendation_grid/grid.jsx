import React, { useEffect, useRef, useState } from "react";
import { createRoot } from "react-dom/client";

const STAR_VALUES = [1, 2, 3, 4, 5];

function StarIcon({ filled }) {
  return (
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <polygon
        points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"
        fill={filled ? "currentColor" : "none"}
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function BookmarkIcon({ filled }) {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" aria-hidden="true">
      <path
        d="m19 21-7-4-7 4V5a2 2 0 0 1 2-2h10a2 2 0 0 1 2 2v16z"
        fill={filled ? "currentColor" : "none"}
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function ChevronIcon({ direction }) {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <polyline
        points={direction === "left" ? "15 18 9 12 15 6" : "9 18 15 12 9 6"}
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function CloseIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M18 6 6 18M6 6l12 12"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function TrashIcon() {
  return (
    <svg width="15" height="15" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M3 6h18M8 6V4h8v2m-9 0 1 14h8l1-14"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function ShuffleIcon() {
  return (
    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <path
        d="M21 12a9 9 0 1 1-2.64-6.36L21 8m0-5v5h-5"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function formatIndex(rank) {
  const num = Number(rank);
  if (!Number.isFinite(num) || num < 1) return "#00";
  return `#${String(Math.trunc(num)).padStart(2, "0")}`;
}

function extractStreaming(movie) {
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
  return { streamProviders, rentBuyProviders, watchLink };
}

function stripYearSuffix(title) {
  return String(title || "").replace(/\s*\(\d{4}\)\s*$/, "");
}

function extractYear(movie) {
  if (movie.release_year) return String(movie.release_year);
  const match = String(movie.title || "").match(/\((\d{4})\)\s*$/);
  return match ? match[1] : null;
}

export function StarRating({
  movieId,
  title,
  userRating,
  canRate,
  onRate,
  compact = false,
  trailing = null,
  idleHint = "",
}) {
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

  const captionText = hovered
    ? `${hovered} / 5`
    : currentRating != null
      ? `Your rating · ${currentRating} / 5`
      : idleHint
        ? idleHint
        : compact
          ? ""
          : "Rate this film";

  return (
    <div className="card-rating">
      <div className="card-rating-row">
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
        {trailing}
      </div>
      <span
        className={captionText ? "star-caption" : "star-caption is-empty"}
        aria-hidden={captionText ? undefined : "true"}
      >
        {captionText || "\u00A0"}
      </span>
    </div>
  );
}

export function WatchlistToggle({
  movieId,
  title,
  inWatchlist,
  onToggleWatchlist,
  compact = false,
}) {
  const [optimistic, setOptimistic] = useState(null);

  useEffect(() => {
    setOptimistic(null);
  }, [movieId, inWatchlist]);

  const isSaved = optimistic ?? Boolean(inWatchlist);
  const label = isSaved ? "✓ In Watchlist" : "+ Watchlist";
  const classes = compact
    ? isSaved
      ? "watchlist-button watchlist-icon is-saved"
      : "watchlist-button watchlist-icon"
    : isSaved
      ? "watchlist-button is-saved"
      : "watchlist-button";

  return (
    <button
      type="button"
      className={classes}
      aria-pressed={isSaved ? "true" : "false"}
      aria-label={isSaved ? `Remove ${title} from watchlist` : `Add ${title} to watchlist`}
      title={label}
      onClick={(event) => {
        event.stopPropagation();
        const action = isSaved ? "remove" : "add";
        setOptimistic(!isSaved);
        onToggleWatchlist({ movie_id: movieId, title, action });
      }}
    >
      <BookmarkIcon filled={isSaved} />
      {!compact && <span>{label}</span>}
    </button>
  );
}

function MovieDetailModal({
  movie,
  onClose,
  onRate,
  onToggleWatchlist,
  onDeleteRating,
}) {
  const [failedSources, setFailedSources] = useState([]);

  useEffect(() => {
    setFailedSources([]);
  }, [movie?.movie_id]);

  useEffect(() => {
    if (!movie) return undefined;
    function onKeyDown(event) {
      if (event.key === "Escape") {
        onClose();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [movie, onClose]);

  if (!movie) return null;

  const poster = [movie.poster, movie.alternate_poster].find(
    (url) => url && !failedSources.includes(url),
  );
  const year = extractYear(movie);
  const directors = (movie.directors || []).filter(Boolean).slice(0, 3);
  const cast = (movie.cast || []).filter(Boolean).slice(0, 5);
  const overview = typeof movie.overview === "string" ? movie.overview.trim() : "";
  const { streamProviders, rentBuyProviders, watchLink } = extractStreaming(movie);
  const scoreValue = movie.votes != null ? movie.average : movie.score;
  const hasNumericScore = typeof scoreValue === "number" && Number.isFinite(scoreValue);
  let kickerText = "";
  if (movie.votes != null && hasNumericScore) {
    kickerText = `${formatIndex(movie.rank)} · ${scoreValue.toFixed(2)} / 5.00 audience (${movie.votes.toLocaleString()} votes)`;
  } else if (hasNumericScore) {
    kickerText = `${formatIndex(movie.rank)} · ${scoreValue.toFixed(2)} / 5.00 predicted`;
  } else if (movie.user_rating != null) {
    const predPart =
      typeof movie.predicted_rating === "number" && Number.isFinite(movie.predicted_rating)
        ? ` · predicted ${movie.predicted_rating.toFixed(2)}`
        : "";
    kickerText = `Your rating · ${movie.user_rating} / 5${predPart}`;
  } else if (movie.stamp_label) {
    kickerText = movie.stamp_label;
  } else {
    kickerText = "Catalog film";
  }
  const showWhySection =
    movie.votes == null &&
    (movie.matched_genres?.length > 0 ||
      Boolean(movie.scoring_explanation) ||
      movie.training_rating_count != null);
  const metaParts = [
    year,
    ...(movie.genres || []),
    movie.runtime_minutes ? `${movie.runtime_minutes} min` : null,
    movie.is_new_release ? "New to catalog" : null,
  ].filter(Boolean);

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={`Details for ${movie.title}`}
      onClick={onClose}
    >
      <div
        className="modal-card"
        onClick={(event) => event.stopPropagation()}
      >
        <button
          type="button"
          className="modal-close"
          aria-label="Close movie details"
          onClick={onClose}
        >
          <CloseIcon />
        </button>
        <div className="modal-body">
          <div className="modal-poster">
            {poster ? (
              <img
                src={poster}
                alt=""
                onError={() => setFailedSources((prev) => [...prev, poster])}
              />
            ) : (
              <div className="cover">
                <span>{stripYearSuffix(movie.title)}</span>
              </div>
            )}
          </div>
          <div className="modal-info">
            <span className="feature-kicker">{kickerText}</span>
            <h3>{stripYearSuffix(movie.title)}</h3>
            {metaParts.length > 0 && <p className="hero-meta">{metaParts.join(" · ")}</p>}
            {overview && <p className="modal-overview">{overview}</p>}

            {(directors.length > 0 || cast.length > 0) && (
              <div className="modal-section">
                <div className="modal-section-title">Credits</div>
                {directors.length > 0 && (
                  <div>
                    <strong>{directors.length === 1 ? "Director:" : "Directors:"}</strong>{" "}
                    {directors.join(", ")}
                  </div>
                )}
                {cast.length > 0 && (
                  <div>
                    <strong>Cast:</strong> {cast.join(", ")}
                  </div>
                )}
              </div>
            )}

            {(streamProviders.length > 0 || rentBuyProviders.length > 0 || watchLink) && (
              <div className="modal-section">
                <div className="modal-section-title">Where to watch</div>
                {streamProviders.length > 0 && (
                  <div className="modal-meta-list">
                    <strong>Stream:</strong>
                    {streamProviders.slice(0, 6).map((name) => (
                      <span key={name} className="modal-tag">
                        <span className="service-dot" aria-hidden="true" />
                        {name}
                      </span>
                    ))}
                  </div>
                )}
                {rentBuyProviders.length > 0 && (
                  <div className="modal-meta-list">
                    <strong>Rent or buy:</strong>
                    {rentBuyProviders.slice(0, 5).map((name) => (
                      <span key={name} className="modal-tag">
                        {name}
                      </span>
                    ))}
                  </div>
                )}
                {watchLink && (
                  <div className="modal-meta-list">
                    <a
                      href={watchLink}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="ledger-link"
                    >
                      Watch options on TMDB
                    </a>
                  </div>
                )}
              </div>
            )}

            {showWhySection && (
              <div className="modal-section">
                <div className="modal-section-title">Why this movie?</div>
                {movie.matched_genres?.length > 0 && (
                  <div>
                    <strong>Matched genres:</strong> {movie.matched_genres.join(", ")}
                  </div>
                )}
                {movie.scoring_explanation && <div>{movie.scoring_explanation}</div>}
                {movie.training_rating_count != null && (
                  <div>
                    {movie.training_rating_count.toLocaleString()} ratings in training data.
                  </div>
                )}
              </div>
            )}

            <div className="modal-actions">
              {onToggleWatchlist &&
                movie.can_watchlist !== false &&
                typeof movie.in_watchlist === "boolean" && (
                  <WatchlistToggle
                    movieId={movie.movie_id}
                    title={movie.title}
                    inWatchlist={movie.in_watchlist}
                    onToggleWatchlist={onToggleWatchlist}
                  />
                )}
              <StarRating
                movieId={movie.movie_id}
                title={movie.title}
                userRating={movie.user_rating}
                canRate={movie.can_rate}
                onRate={onRate}
              />
              {movie.can_delete && onDeleteRating && (
                <button
                  type="button"
                  className="btn-secondary btn-danger"
                  onClick={() => {
                    onDeleteRating({ movie_id: movie.movie_id });
                    onClose();
                  }}
                >
                  <TrashIcon />
                  <span>Remove rating</span>
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export function MovieCard({
  movie,
  onRate,
  onToggleWatchlist,
  onDeleteRating,
  onInspect,
  featured = false,
}) {
  const [failedSources, setFailedSources] = useState([]);
  const poster = [movie.poster, movie.alternate_poster].find(
    (url) => url && !failedSources.includes(url),
  );
  const cleanTitle = stripYearSuffix(movie.title);
  const year = extractYear(movie);
  const directors = (movie.directors || []).filter(Boolean).slice(0, 2);
  const overview = typeof movie.overview === "string" ? movie.overview.trim() : "";
  const { streamProviders, rentBuyProviders, watchLink } = extractStreaming(movie);
  const scoreValue = movie.votes != null ? movie.average : movie.score;
  const canWatchlist =
    Boolean(onToggleWatchlist) &&
    movie.can_watchlist !== false &&
    typeof movie.in_watchlist === "boolean";

  if (featured) {
    const heroMeta = [
      year,
      (movie.genres || []).slice(0, 3).join(", ") || null,
      movie.runtime_minutes ? `${movie.runtime_minutes} min` : null,
      directors.length > 0 ? `Dir. ${directors.join(", ")}` : null,
    ].filter(Boolean);
    const streamingText =
      streamProviders.length > 0
        ? streamProviders.slice(0, 3).join(", ")
        : rentBuyProviders.length > 0
          ? `Rent: ${rentBuyProviders.slice(0, 2).join(", ")}`
          : "Not listed";

    return (
      <article className="movie-card feature">
        <div className="movie-art">
          <button
            type="button"
            className="movie-art-trigger"
            aria-label={`Inspect details for ${movie.title}`}
            onClick={() => onInspect?.(movie)}
          >
            {poster ? (
              <img
                src={poster}
                alt=""
                loading="eager"
                onError={() => setFailedSources((previous) => [...previous, poster])}
              />
            ) : (
              <div className="cover" aria-label="Illustrated title cover">
                <span>{cleanTitle}</span>
              </div>
            )}
          </button>
        </div>

        <div className="movie-details">
          <span className="feature-kicker">{formatIndex(movie.rank)} · Featured pick</span>
          <h3>{cleanTitle}</h3>
          {heroMeta.length > 0 && <p className="hero-meta">{heroMeta.join(" · ")}</p>}
          {overview && <p className="movie-overview">{overview}</p>}
          <div className="hero-actions">
            {canWatchlist && (
              <WatchlistToggle
                movieId={movie.movie_id}
                title={movie.title}
                inWatchlist={movie.in_watchlist}
                onToggleWatchlist={onToggleWatchlist}
              />
            )}
            <button
              type="button"
              className="btn-secondary"
              onClick={() => onInspect?.(movie)}
            >
              Why this pick
            </button>
          </div>
        </div>

        <div className="hero-ledger">
          <div className="ledger-row">
            <span className="ledger-label">Predicted score</span>
            <span className="ledger-score">{scoreValue.toFixed(2)}</span>
          </div>
          <div className="ledger-row">
            <span className="ledger-label">Streaming</span>
            <span className="ledger-val">{streamingText}</span>
            {watchLink && (
              <a
                href={watchLink}
                target="_blank"
                rel="noopener noreferrer"
                className="ledger-link"
              >
                Watch options
              </a>
            )}
          </div>
          <div className="ledger-row">
            <span className="ledger-label">Quick rate</span>
            <StarRating
              movieId={movie.movie_id}
              title={movie.title}
              userRating={movie.user_rating}
              canRate={movie.can_rate}
              onRate={onRate}
              compact
            />
          </div>
        </div>
      </article>
    );
  }

  const subParts = [year, (movie.genres || [])[0]].filter(Boolean);
  const primaryStream = streamProviders[0] || null;
  const hasNumericScore = typeof scoreValue === "number" && Number.isFinite(scoreValue);
  const stampText = movie.stamp_label
    ? String(movie.stamp_label)
    : hasNumericScore
      ? `${formatIndex(movie.rank)} · ${scoreValue.toFixed(2)}`
      : formatIndex(movie.rank);
  const stampClass = movie.stamp_accent ? "card-index-stamp is-accent" : "card-index-stamp";
  const canDelete = Boolean(movie.can_delete && onDeleteRating);

  return (
    <article className="movie-card">
      <div className="movie-art">
        <button
          type="button"
          className="movie-art-trigger"
          aria-label={`Inspect details for ${movie.title}`}
          onClick={() => onInspect?.(movie)}
        >
          {poster ? (
            <img
              src={poster}
              alt=""
              loading="lazy"
              onError={() => setFailedSources((previous) => [...previous, poster])}
            />
          ) : (
            <div className="cover" aria-label="Illustrated title cover">
              <span>{cleanTitle}</span>
            </div>
          )}
        </button>
      </div>
      <div className="movie-details">
        <div className="card-index-row">
          <span className={stampClass} title={stampText}>
            {stampText}
          </span>
          {canDelete ? (
            <button
              type="button"
              className="delete-icon"
              aria-label={`Delete rating for ${movie.title}`}
              title="Remove rating"
              onClick={(event) => {
                event.stopPropagation();
                onDeleteRating({ movie_id: movie.movie_id });
              }}
            >
              <TrashIcon />
            </button>
          ) : (
            canWatchlist && (
              <WatchlistToggle
                movieId={movie.movie_id}
                title={movie.title}
                inWatchlist={movie.in_watchlist}
                onToggleWatchlist={onToggleWatchlist}
                compact
              />
            )
          )}
        </div>
        <h3 title={movie.title}>{cleanTitle}</h3>
        <div className="card-subrow">
          <span className="card-subtext" title={subParts.join(" · ") || "Film"}>
            {subParts.join(" · ") || "Film"}
          </span>
          {primaryStream && (
            <span className="card-stream-quiet" title={primaryStream}>
              <span className="service-dot" aria-hidden="true" />
              <span className="card-stream-label">{primaryStream}</span>
            </span>
          )}
        </div>
        <StarRating
          movieId={movie.movie_id}
          title={movie.title}
          userRating={movie.user_rating}
          canRate={movie.can_rate}
          onRate={onRate}
          compact
          idleHint={movie.rating_hint || ""}
          trailing={
            <button
              type="button"
              className="details-link"
              aria-label={`Inspect ${movie.title}`}
              onClick={() => onInspect?.(movie)}
            >
              Inspect
            </button>
          }
        />
      </div>
    </article>
  );
}

export function Shelf({
  title,
  movies,
  onRate,
  onToggleWatchlist,
  onInspect,
  description,
}) {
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
      behavior: matchMedia("(prefers-reduced-motion: reduce)").matches
        ? "instant"
        : "smooth",
    });
  }

  return (
    <section className="shelf" aria-label={title}>
      <header>
        <div className="shelf-heading">
          <h2>{title}</h2>
          {description && <span className="shelf-desc">{description}</span>}
        </div>
        {(edges.back || edges.forward) && (
          <div className="rail-controls">
            <button
              type="button"
              disabled={!edges.back}
              aria-label="Previous movies"
              onClick={() => scroll(-1)}
            >
              <ChevronIcon direction="left" />
            </button>
            <button
              type="button"
              disabled={!edges.forward}
              aria-label="Next movies"
              onClick={() => scroll(1)}
            >
              <ChevronIcon direction="right" />
            </button>
          </div>
        )}
      </header>
      <div
        className="rail"
        style={{ "--columns": Math.min(4, movies.length) }}
        ref={rail}
        tabIndex={0}
        aria-label={title}
      >
        {movies.map((movie) => (
          <MovieCard
            key={movie.movie_id}
            movie={movie}
            onRate={onRate}
            onToggleWatchlist={onToggleWatchlist}
            onInspect={onInspect}
          />
        ))}
      </div>
    </section>
  );
}

export function CardGrid({
  title,
  description,
  movies,
  columns = 5,
  onRate,
  onToggleWatchlist,
  onDeleteRating,
  onInspect,
}) {
  if (!movies.length) return null;
  const colCount = Math.max(2, Math.min(5, Number(columns) || 5));

  return (
    <section className="shelf shelf-grid" aria-label={title || "Movies"}>
      {(title || description) && (
        <header>
          <div className="shelf-heading">
            {title && <h2>{title}</h2>}
            {description && <span className="shelf-desc">{description}</span>}
          </div>
        </header>
      )}
      <div className="poster-grid" style={{ "--grid-columns": colCount }}>
        {movies.map((movie) => (
          <MovieCard
            key={movie.movie_id}
            movie={movie}
            onRate={onRate}
            onToggleWatchlist={onToggleWatchlist}
            onDeleteRating={onDeleteRating}
            onInspect={onInspect}
          />
        ))}
      </div>
    </section>
  );
}

export function QuickRateCard({
  movies,
  totalInBatch,
  onRate,
  onToggleWatchlist,
  onSkip,
  onShuffle,
  onInspect,
}) {
  const [activeIndex, setActiveIndex] = useState(0);
  const [hoveredStar, setHoveredStar] = useState(0);
  const [failedSources, setFailedSources] = useState([]);
  const [dismissedIds, setDismissedIds] = useState([]);

  const visibleMovies = movies.filter((m) => !dismissedIds.includes(m.movie_id));
  const safeIndex = visibleMovies.length > 0 ? activeIndex % visibleMovies.length : 0;
  const movie = visibleMovies[safeIndex] || null;

  useEffect(() => {
    setActiveIndex(0);
    setHoveredStar(0);
    setDismissedIds([]);
  }, [movies.map((m) => m.movie_id).join(",")]);

  useEffect(() => {
    setHoveredStar(0);
    setFailedSources([]);
  }, [movie?.movie_id]);

  if (!movie) {
    return (
      <section className="qr-section" aria-label="Quick rate">
        <div className="qr-empty">
          <p>You've gone through this batch of films.</p>
          {onShuffle && (
            <button
              type="button"
              className="btn-secondary"
              onClick={() => onShuffle({ nonce: Date.now() })}
            >
              <ShuffleIcon />
              <span>Load new batch</span>
            </button>
          )}
        </div>
      </section>
    );
  }

  const poster = [movie.poster, movie.alternate_poster].find(
    (url) => url && !failedSources.includes(url),
  );
  const cleanTitle = stripYearSuffix(movie.title);
  const year = extractYear(movie);
  const directors = (movie.directors || []).filter(Boolean).slice(0, 2);
  const cast = (movie.cast || []).filter(Boolean).slice(0, 3);
  const overview = typeof movie.overview === "string" ? movie.overview.trim() : "";
  const { streamProviders, rentBuyProviders } = extractStreaming(movie);
  const metaParts = [
    year,
    (movie.genres || []).slice(0, 3).join(", ") || null,
    movie.runtime_minutes ? `${movie.runtime_minutes} min` : null,
    directors.length > 0 ? `Dir. ${directors.join(", ")}` : null,
  ].filter(Boolean);
  const matchedLabel =
    movie.matched_genres?.length > 0
      ? ` · Matches ${movie.matched_genres.slice(0, 2).join(", ")}`
      : "";
  const streamText =
    streamProviders.length > 0
      ? `Stream on ${streamProviders.slice(0, 3).join(", ")}`
      : rentBuyProviders.length > 0
        ? `Rent or buy on ${rentBuyProviders.slice(0, 2).join(", ")}`
        : null;

  const totalCount = Math.max(visibleMovies.length, Number(totalInBatch) || visibleMovies.length);
  const displayPos = safeIndex + 1;
  const upcoming = [];
  for (let offset = 1; offset <= Math.min(3, visibleMovies.length - 1); offset += 1) {
    upcoming.push({
      movie: visibleMovies[(safeIndex + offset) % visibleMovies.length],
      idx: (safeIndex + offset) % visibleMovies.length,
    });
  }

  function advanceWithDismiss(movieId) {
    setDismissedIds((prev) => (prev.includes(movieId) ? prev : [...prev, movieId]));
    setHoveredStar(0);
  }

  return (
    <section className="qr-section" aria-label="Quick rate">
      <div className="qr-header">
        <h2>Quick rate</h2>
        <span className="shelf-desc">
          Don't know what to search? Rate films you've seen or skip to the next one
        </span>
      </div>

      <article className="qr-card">
        <div className="movie-art qr-poster">
          <button
            type="button"
            className="movie-art-trigger"
            aria-label={`Inspect details for ${movie.title}`}
            onClick={() => onInspect?.(movie)}
          >
            {poster ? (
              <img
                src={poster}
                alt=""
                loading="eager"
                onError={() => setFailedSources((prev) => [...prev, poster])}
              />
            ) : (
              <div className="cover" aria-label="Illustrated title cover">
                <span>{cleanTitle}</span>
              </div>
            )}
          </button>
        </div>

        <div className="qr-info">
          <span className="feature-kicker">
            Quick rate · {formatIndex(displayPos)} of {totalCount}
            {matchedLabel}
          </span>
          <h3>{cleanTitle}</h3>
          {metaParts.length > 0 && <p className="hero-meta">{metaParts.join(" · ")}</p>}
          {overview && <p className="movie-overview">{overview}</p>}
          {cast.length > 0 && (
            <p className="qr-cast">
              <strong>Cast:</strong> {cast.join(", ")}
            </p>
          )}
          {streamText && (
            <div className="qr-stream">
              <span className="service-dot" aria-hidden="true" />
              <span>{streamText}</span>
            </div>
          )}
        </div>

        <div className="qr-actions">
          <div>
            <div className="ledger-label">Seen it? Click a star to rate &amp; advance</div>
            <div
              className="qr-star-box"
              role="radiogroup"
              aria-label={`Quick rate ${movie.title}`}
              onMouseLeave={() => setHoveredStar(0)}
            >
              <div className="qr-stars-row">
                {STAR_VALUES.map((value) => {
                  const lit = hoveredStar > 0 && value <= hoveredStar;
                  return (
                    <button
                      key={value}
                      type="button"
                      role="radio"
                      aria-checked="false"
                      aria-label={`Rate ${movie.title} ${value} out of 5 stars`}
                      title={`${value} / 5`}
                      className={lit ? "qr-star-btn is-lit" : "qr-star-btn"}
                      onMouseEnter={() => setHoveredStar(value)}
                      onFocus={() => setHoveredStar(value)}
                      onBlur={() => setHoveredStar(0)}
                      onClick={() => {
                        advanceWithDismiss(movie.movie_id);
                        onRate({ movie_id: movie.movie_id, rating: value });
                      }}
                    >
                      <StarIcon filled={lit} />
                    </button>
                  );
                })}
              </div>
              <div className="qr-star-hint mono-figure">
                <span>{hoveredStar > 0 ? `${hoveredStar} / 5` : "Tap 1–5 ★"}</span>
                <strong>{hoveredStar > 0 ? "Saves & next →" : "Instant save"}</strong>
              </div>
            </div>
          </div>

          <div className="qr-btn-stack">
            <button
              type="button"
              className="qr-btn-primary"
              onClick={() => {
                advanceWithDismiss(movie.movie_id);
                onToggleWatchlist({
                  movie_id: movie.movie_id,
                  title: movie.title,
                  action: "add",
                });
              }}
            >
              <BookmarkIcon filled={false} />
              <span>+ Watchlist &amp; next</span>
            </button>
            <button
              type="button"
              className="btn-secondary qr-btn-full"
              onClick={() => {
                advanceWithDismiss(movie.movie_id);
                onSkip?.({ movie_id: movie.movie_id });
              }}
            >
              Haven't seen · Skip →
            </button>
            <button
              type="button"
              className="qr-btn-ghost"
              onClick={() => onInspect?.(movie)}
            >
              Inspect full details
            </button>
          </div>
        </div>
      </article>

      <div className="qr-queue">
        <div className="qr-queue-left">
          <span className="ledger-label">Up next</span>
          <div className="qr-thumbs">
            {upcoming.map(({ movie: nextMovie, idx }) => {
              const thumbPoster = nextMovie.poster || nextMovie.alternate_poster;
              return (
                <button
                  key={nextMovie.movie_id}
                  type="button"
                  className="qr-thumb"
                  onClick={() => setActiveIndex(idx)}
                  title={`Jump to ${nextMovie.title}`}
                >
                  {thumbPoster && <img src={thumbPoster} alt="" loading="lazy" />}
                  <span>{stripYearSuffix(nextMovie.title)}</span>
                </button>
              );
            })}
          </div>
        </div>
        {onShuffle && (
          <button
            type="button"
            className="qr-shuffle-btn"
            onClick={() => onShuffle({ nonce: Date.now() })}
          >
            <ShuffleIcon />
            <span>New batch</span>
          </button>
        )}
      </div>
    </section>
  );
}

function GridApp({ data, onRate, onToggleWatchlist, onDeleteRating, onSkip, onShuffle }) {
  const [selectedId, setSelectedId] = useState(null);
  const movies = data?.movies ?? [];
  const selectedMovie =
    selectedId != null
      ? movies.find((movie) => movie.movie_id === selectedId) || null
      : null;

  useEffect(() => {
    if (selectedId != null && !selectedMovie) {
      setSelectedId(null);
    }
  }, [selectedId, selectedMovie]);

  const handleInspect = (movie) => setSelectedId(movie.movie_id);

  if (data?.layout === "quick_rate") {
    return (
      <>
        <QuickRateCard
          movies={movies}
          totalInBatch={data.total_in_batch}
          onRate={onRate}
          onToggleWatchlist={onToggleWatchlist}
          onSkip={onSkip}
          onShuffle={onShuffle}
          onInspect={handleInspect}
        />
        <MovieDetailModal
          movie={selectedMovie}
          onClose={() => setSelectedId(null)}
          onRate={onRate}
          onToggleWatchlist={onToggleWatchlist}
          onDeleteRating={onDeleteRating}
        />
      </>
    );
  }

  if (data?.layout === "grid") {
    return (
      <>
        <CardGrid
          title={data.title}
          description={data.description}
          movies={movies}
          columns={data.columns ?? 5}
          onRate={onRate}
          onToggleWatchlist={onToggleWatchlist}
          onDeleteRating={onDeleteRating}
          onInspect={handleInspect}
        />
        <MovieDetailModal
          movie={selectedMovie}
          onClose={() => setSelectedId(null)}
          onRate={onRate}
          onToggleWatchlist={onToggleWatchlist}
          onDeleteRating={onDeleteRating}
        />
      </>
    );
  }

  if (data?.community) {
    return (
      <>
        <Shelf
          title="Top rated on MovieLens"
          description={data.description}
          movies={movies}
          onRate={onRate}
          onToggleWatchlist={onToggleWatchlist}
          onInspect={handleInspect}
        />
        <MovieDetailModal
          movie={selectedMovie}
          onClose={() => setSelectedId(null)}
          onRate={onRate}
          onToggleWatchlist={onToggleWatchlist}
          onDeleteRating={onDeleteRating}
        />
      </>
    );
  }

  const [first, ...others] = movies;
  if (!first) return null;

  return (
    <>
      <MovieCard
        key={first.movie_id}
        movie={first}
        featured
        onRate={onRate}
        onToggleWatchlist={onToggleWatchlist}
        onInspect={handleInspect}
      />
      <Shelf
        title="More for you"
        description="Select any poster or Inspect for credits, synopsis, and streaming options"
        movies={others}
        onRate={onRate}
        onToggleWatchlist={onToggleWatchlist}
        onInspect={handleInspect}
      />
      <MovieDetailModal
        movie={selectedMovie}
        onClose={() => setSelectedId(null)}
        onRate={onRate}
        onToggleWatchlist={onToggleWatchlist}
        onDeleteRating={onDeleteRating}
      />
    </>
  );
}

const roots = new WeakMap();

export default function render({ parentElement, data, setTriggerValue }) {
  const element = parentElement.querySelector(".movie-grid");
  let root = roots.get(element);
  if (!root) {
    root = createRoot(element);
    roots.set(element, root);
  }

  const onRate = (rating) => setTriggerValue("rating", rating);
  const onToggleWatchlist = (payload) => setTriggerValue("watchlist", payload);
  const onDeleteRating = (payload) => setTriggerValue("delete_rating", payload);
  const onSkip = (payload) => setTriggerValue("skip", payload);
  const onShuffle = (payload) => setTriggerValue("shuffle", payload);
  root.render(
    <GridApp
      data={data}
      onRate={onRate}
      onToggleWatchlist={onToggleWatchlist}
      onDeleteRating={onDeleteRating}
      onSkip={onSkip}
      onShuffle={onShuffle}
    />,
  );
}
