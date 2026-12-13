SELECT row_id, review_content, movie_info, movie_title, genres, review_type AS label
FROM movie_reviews
WHERE source_position <= {size}
ORDER BY source_position
