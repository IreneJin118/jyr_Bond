SELECT
    r.row_id,
    r.review_content,
    m.movie_info,
    m.movie_title,
    m.genres,
    r.label
FROM critic_reviews AS r
JOIN movies AS m USING (movie_id)
WHERE r.enabled
ORDER BY r.row_id;
